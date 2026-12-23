"""BoxLM diagnosis prediction with an inductive patient-history encoder.

Tan et al., BoxLM: Unifying Structures and Semantics of Medical Concepts for
Diagnosis Prediction in Healthcare, ICML 2025,
https://proceedings.mlr.press/v267/tan25e.html.
The equations are implemented independently. See the documentation for the
intentional differences from the authors' transductive graph implementation.
"""

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .base_model import BaseModel


@dataclass
class BoxLMResources:
    """Fixed concept vocabulary, semantic vectors, and directed ontology edges.

    Build from *training histories only*. The label vocabulary must be the same
    as the dataset's label processor and may be a predefined ontology vocabulary.
    ``embedding_fn`` maps a list of concept names to a 2-D tensor. For paper
    experiments use BioBERT CLS embeddings (see :func:`biobert_embeddings`).
    ``ontologies`` optionally maps ICD version to a PyHealth InnerMap graph;
    observed ICD nodes and their ancestors are included.

    Examples:
        >>> import torch
        >>> resources = BoxLMResources.from_samples(
        ...     [], ["a"], lambda names: torch.ones(len(names), 4)
        ... )
        >>> resources.label_codes
        ['a']
    """

    keys: list[tuple]
    names: list[str]
    vectors: torch.Tensor
    edges: torch.Tensor
    label_codes: list[str]

    def __post_init__(self) -> None:
        if not self.label_codes or len(set(self.label_codes)) != len(self.label_codes):
            raise ValueError("label_codes must be nonempty and unique")
        if len(set(self.keys)) != len(self.keys) or ("unknown",) not in self.keys:
            raise ValueError(
                "concept keys must be unique and include the unknown concept"
            )
        if self.keys[: len(self.label_codes)] != [("ccs", c) for c in self.label_codes]:
            raise ValueError("concept keys must start with the label codes in order")
        if len(self.names) != len(self.keys):
            raise ValueError("concept names and keys must have equal lengths")
        if not isinstance(self.vectors, torch.Tensor) or self.vectors.ndim != 2:
            raise ValueError("concept vectors must be a two-dimensional tensor")
        if self.vectors.shape[0] != len(self.keys) or self.vectors.shape[1] == 0:
            raise ValueError("concept vectors must have one nonempty row per key")
        if (
            not self.vectors.is_floating_point()
            or not torch.isfinite(self.vectors).all()
        ):
            raise ValueError("concept vectors must be finite floating-point values")
        if not isinstance(self.edges, torch.Tensor) or self.edges.dtype != torch.long:
            raise ValueError("edges must be a long tensor")
        if self.edges.ndim != 2 or self.edges.shape[1] != 3:
            raise ValueError("edges must have shape [edges, 3]")
        if self.edges.numel():
            endpoints, relation = self.edges[:, :2], self.edges[:, 2]
            if (endpoints < 0).any() or (endpoints >= len(self.keys)).any():
                raise ValueError("edge endpoints must refer to concept keys")
            if (relation < 0).any() or (relation > 3).any():
                raise ValueError("edge relation must be in 0..3")

    @classmethod
    def from_samples(
        cls,
        samples: Iterable[Mapping[str, Any]],
        label_codes: Sequence[str],
        embedding_fn: Callable[[list[str]], torch.Tensor],
        ccs_names: Mapping[str, str] | None = None,
        ontologies: Mapping[int, Any] | None = None,
    ) -> "BoxLMResources":
        labels = [str(code) for code in label_codes]
        if not labels or len(set(labels)) != len(labels):
            raise ValueError("label_codes must be nonempty and unique")
        ccs_names = ccs_names or {}
        names = {("ccs", c): ccs_names.get(c, c) for c in labels}
        names[("unknown",)] = "unknown medical concept"
        relations: set[tuple[tuple, tuple, int]] = set()
        for sample in samples:
            icds = sample["history_icd"]
            versions = sample["history_icd_versions"]
            ccss = sample["history_ccs"]
            descriptions = sample["history_icd_names"]
            if not (len(icds) == len(versions) == len(ccss) == len(descriptions)):
                raise ValueError("unaligned history visits")
            for codes, vers, groups, texts in zip(icds, versions, ccss, descriptions):
                if not (len(codes) == len(vers) == len(groups) == len(texts)):
                    raise ValueError("unaligned diagnoses within a visit")
                for code, version, group, description in zip(
                    codes, vers, groups, texts
                ):
                    version = int(version)
                    if version not in (9, 10):
                        raise ValueError(f"unsupported ICD version: {version}")
                    icd = ("icd", version, str(code).replace(".", "").upper())
                    ccs = ("ccs", str(group))
                    names.setdefault(icd, str(description))
                    names.setdefault(ccs, ccs_names.get(str(group), str(group)))
                    relations.add((icd, ccs, 2))
                    relations.add((ccs, icd, 3))

        # Restrict the ontology to observed diagnoses and their ancestors.
        for version, graph in (ontologies or {}).items():
            lookup = {str(n).replace(".", "").upper(): n for n in graph.nodes}
            observed = [key for key in names if key[0] == "icd" and key[1] == version]
            pending = [lookup[k[2]] for k in observed if k[2] in lookup]
            visited = set(pending)
            while pending:
                child = pending.pop()
                child_key = ("icd", version, str(child).replace(".", "").upper())
                for parent in graph.predecessors(child):
                    parent_key = ("icd", version, str(parent).replace(".", "").upper())
                    names.setdefault(
                        parent_key, str(graph.nodes[parent].get("name") or parent)
                    )
                    relations.add((parent_key, child_key, 0))
                    relations.add((child_key, parent_key, 1))
                    if parent not in visited:
                        visited.add(parent)
                        pending.append(parent)
        # Unknown diagnoses retain a CCS representation if that category is known.
        keys = [("ccs", c) for c in labels]
        label_keys = set(keys)
        keys += sorted((key for key in names if key not in label_keys), key=str)
        index = {key: i for i, key in enumerate(keys)}
        ordered_names = [names[key] for key in keys]
        vectors = torch.as_tensor(
            embedding_fn(ordered_names), dtype=torch.float32
        ).detach()
        if vectors.ndim != 2 or vectors.shape[0] != len(keys) or vectors.shape[1] == 0:
            raise ValueError(
                "embedding_fn must return [number of concepts, embedding size]"
            )
        if not torch.isfinite(vectors).all():
            raise ValueError("concept embeddings must be finite")
        edge_rows = sorted((index[a], index[b], rel) for a, b, rel in relations)
        edges = torch.tensor(edge_rows, dtype=torch.long).reshape(-1, 3)
        return cls(keys, ordered_names, vectors.cpu(), edges, labels)


def biobert_embeddings(
    names: list[str],
    model_name: str = "dmis-lab/biobert-base-cased-v1.2",
    batch_size: int = 32,
    device: str = "cpu",
) -> torch.Tensor:
    """Encode public concept names with frozen BioBERT CLS embeddings.

    The model is downloaded by Transformers on first use. No patient records
    are sent to the model provider; only the pretrained weights are fetched.

    Examples:
        >>> vectors = biobert_embeddings(["hypertension"])  # doctest: +SKIP
    """
    if not names:
        raise ValueError("names must contain at least one concept")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    encoder = AutoModel.from_pretrained(model_name).to(device).eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(names), batch_size):
            inputs = tokenizer(
                names[start : start + batch_size],
                padding=True,
                truncation=True,
                return_tensors="pt",
            ).to(device)
            chunks.append(encoder(**inputs).last_hidden_state[:, 0].cpu())
    return torch.cat(chunks)


def _intersection_log_volume(
    center_a: torch.Tensor,
    offset_a: torch.Tensor,
    center_b: torch.Tensor,
    offset_b: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    """Gumbel-smoothed intersection, in log space (paper equations 8--10)."""
    lower_a, lower_b = center_a - offset_a, center_b - offset_b
    upper_a, upper_b = center_a + offset_a, center_b + offset_b
    lower = beta * torch.logaddexp(lower_a / beta, lower_b / beta)
    upper = -beta * torch.logaddexp(-upper_a / beta, -upper_b / beta)
    x = (upper - lower) / beta - 2 * 0.5772156649015329
    # log(softplus(x)) approaches x for negative x; using that asymptote
    # preserves gradients when the boxes are far apart.
    log_width = torch.where(x < -20, x, torch.log(F.softplus(x).clamp_min(1e-30)))
    return (log_width + math.log(beta)).sum(dim=-1)


def _softmax_binary_cross_entropy(
    logits: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    """Compute BCE(softmax(logits), target) without saturated probabilities.

    For each class, the log odds of its softmax probability equal its score
    minus the log-sum-exp of all other scores. Prefix and suffix reductions
    avoid a quadratic class-by-class tensor. A single class has the same
    degenerate probability of one as the paper's softmax objective.
    """
    if logits.shape[-1] == 1:
        return F.binary_cross_entropy(torch.ones_like(logits), target)
    neg_inf = torch.full_like(logits[..., :1], -torch.inf)
    left = torch.cat((neg_inf, torch.logcumsumexp(logits[..., :-1], dim=-1)), dim=-1)
    right = torch.cat(
        (torch.logcumsumexp(logits[..., 1:].flip(-1), dim=-1).flip(-1), neg_inf),
        dim=-1,
    )
    other = torch.logaddexp(left, right)
    return F.binary_cross_entropy_with_logits(logits - other, target)


class BoxLM(BaseModel):
    """BoxLM-inspired inductive diagnosis predictor usable as an EviCare guide.

    The paper's concept, visit, patient and Gumbel box equations are used;
    visit boxes are computed from each supplied history rather than learned as
    split-specific node parameters. This permits inference for new patients.
    Ontology and text vectors are supplied through ``resources``. The default
    ``softmax_bce`` objective follows the paper; ``sigmoid_bce`` is an optional
    alternative and is not equivalent. Scores are ranking scores, not calibrated
    independent probabilities under the paper objective.

    Examples:
        >>> guide = BoxLM(dataset, resources)  # doctest: +SKIP
        >>> evicare = EviCare(dataset, guide_model=guide)  # doctest: +SKIP
    """

    def __init__(
        self,
        dataset,
        resources: BoxLMResources,
        embedding_dim: int = 16,
        beta: float = 0.2,
        objective: str = "softmax_bce",
        time_encoding: str = "paper",
    ):
        super().__init__(dataset)
        resources.__post_init__()
        if self.mode != "multilabel" or len(self.label_keys) != 1:
            raise ValueError("BoxLM requires exactly one multilabel target")
        labels = [
            str(c)
            for c, _ in sorted(
                self.label_processor.label_vocab.items(), key=lambda x: x[1]
            )
        ]
        if resources.label_codes != labels or resources.keys[: len(labels)] != [
            ("ccs", c) for c in labels
        ]:
            raise ValueError(
                "resource label order must exactly match the dataset label vocabulary"
            )
        if not math.isfinite(beta) or beta <= 0 or embedding_dim <= 0:
            raise ValueError("beta and embedding_dim must be positive")
        if objective not in ("softmax_bce", "sigmoid_bce"):
            raise ValueError("objective must be softmax_bce or sigmoid_bce")
        if time_encoding not in ("paper", "log1p"):
            raise ValueError("time_encoding must be paper or log1p")
        self.label_key = self.label_keys[0]
        self.label_codes = labels
        self.key_to_index = {key: i for i, key in enumerate(resources.keys)}
        self.beta, self.objective, self.time_encoding = beta, objective, time_encoding
        vectors = (
            resources.vectors.detach().to(dtype=torch.float32, device="cpu").clone()
        )
        if not torch.isfinite(vectors).all():
            raise ValueError("concept vectors must remain finite in float32")
        self.register_buffer("semantic_vectors", vectors)
        self.register_buffer("edges", resources.edges.detach().cpu().clone())
        in_dim = resources.vectors.shape[1]
        self.center_mlp = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.LayerNorm(128),
            nn.Linear(128, embedding_dim),
        )
        self.self_offset = nn.Linear(embedding_dim, embedding_dim)
        self.relations = nn.ModuleList(
            nn.Linear(embedding_dim, embedding_dim, bias=False) for _ in range(4)
        )
        self.concept_attention = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.Tanh(),
            nn.Linear(embedding_dim, 1),
        )
        self.time_attention = nn.Sequential(
            nn.Linear(1, embedding_dim), nn.ReLU(), nn.Linear(embedding_dim, 1)
        )

    def get_extra_state(self) -> dict[str, Any]:
        """Save the concept-to-row mapping alongside the learned tensors."""
        return {
            "keys": [
                key
                for key, _ in sorted(
                    self.key_to_index.items(), key=lambda item: item[1]
                )
            ],
            "labels": self.label_codes,
            "beta": self.beta,
            "objective": self.objective,
            "time_encoding": self.time_encoding,
        }

    def set_extra_state(self, state: dict[str, Any]) -> None:
        """Restore vocabulary identity and reject a different label processor."""
        if state["labels"] != self.label_codes:
            raise ValueError("checkpoint label order does not match the dataset")
        keys = [tuple(key) for key in state["keys"]]
        if len(keys) != self.semantic_vectors.shape[0] or len(set(keys)) != len(keys):
            raise ValueError("invalid checkpoint concept vocabulary")
        if keys[: len(self.label_codes)] != [("ccs", c) for c in self.label_codes]:
            raise ValueError("checkpoint concept and label order disagree")
        if ("unknown",) not in keys:
            raise ValueError("checkpoint is missing the unknown concept")
        self.key_to_index = {key: i for i, key in enumerate(keys)}
        if not math.isfinite(state["beta"]) or state["beta"] <= 0:
            raise ValueError("invalid checkpoint beta")
        if state["objective"] not in ("softmax_bce", "sigmoid_bce"):
            raise ValueError("invalid checkpoint objective")
        time_encoding = state.get("time_encoding", "log1p")
        if time_encoding not in ("paper", "log1p"):
            raise ValueError("invalid checkpoint time encoding")
        self.beta = state["beta"]
        self.objective = state["objective"]
        self.time_encoding = time_encoding

    def concept_boxes(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns centers and nonnegative graph-derived offsets for all concepts."""
        centers = self.center_mlp(self.semantic_vectors)
        offset = self.self_offset(centers)
        for relation, transform in enumerate(self.relations):
            edges = self.edges[self.edges[:, 2] == relation]
            if edges.numel():
                source, target = edges[:, 0], edges[:, 1]
                messages = transform(centers[source])
                summed = torch.zeros_like(centers).index_add(0, target, messages)
                counts = (
                    torch.zeros(centers.shape[0], device=centers.device)
                    .index_add(
                        0, target, torch.ones(len(target), device=centers.device)
                    )
                    .clamp_min(1)
                )
                offset = offset + summed / counts[:, None]
        return centers, F.softplus(offset)

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Score each patient's history without using any other patient's data."""
        histories = kwargs["history_icd"]
        versions = kwargs["history_icd_versions"]
        groups = kwargs["history_ccs"]
        gaps = kwargs["days_ago"]
        if not (len(histories) == len(versions) == len(groups) == len(gaps)):
            raise ValueError("unaligned patient batches")
        centers, offsets = self.concept_boxes()
        patient_centers, patient_offsets = [], []
        for icds, vers, ccss, days in zip(histories, versions, groups, gaps):
            if not (len(icds) == len(vers) == len(ccss) == len(days)) or not days:
                raise ValueError(
                    "history visits and time gaps must be aligned and nonempty"
                )
            visit_centers, visit_offsets = [], []
            for codes, code_versions, code_groups in zip(icds, vers, ccss):
                if not (len(codes) == len(code_versions) == len(code_groups)):
                    raise ValueError(
                        "history ICD, version and CCS values must be aligned"
                    )
                keys = set()
                for code, version, group in zip(codes, code_versions, code_groups):
                    if int(version) not in (9, 10):
                        raise ValueError(f"unsupported ICD version: {version}")
                    keys.add(("icd", int(version), str(code).replace(".", "").upper()))
                    keys.add(("ccs", str(group)))
                indices = sorted(
                    {
                        self.key_to_index.get(k, self.key_to_index[("unknown",)])
                        for k in keys
                    }
                )
                if not indices:
                    raise ValueError(
                        "a history visit must contain at least one diagnosis"
                    )
                selected = centers[indices]
                weights = torch.softmax(
                    self.concept_attention(selected).squeeze(-1), dim=0
                )
                visit_centers.append((selected * weights[:, None]).sum(dim=0))
                visit_offsets.append(offsets[indices].amax(dim=0))
            visit_centers = torch.stack(visit_centers)
            visit_offsets = torch.stack(visit_offsets)
            time = torch.as_tensor(days, dtype=centers.dtype, device=self.device)
            if not torch.isfinite(time).all() or (time < 0).any():
                raise ValueError("time gaps must be finite and nonnegative")
            time_input = time if self.time_encoding == "paper" else torch.log1p(time)
            weights = torch.softmax(
                self.time_attention(time_input[:, None]).squeeze(-1), dim=0
            )
            patient_centers.append((visit_centers * weights[:, None]).sum(dim=0))
            patient_offsets.append(visit_offsets.amax(dim=0))
        patient_centers = torch.stack(patient_centers)
        patient_offsets = torch.stack(patient_offsets)
        n_labels = len(self.label_codes)
        logits = _intersection_log_volume(
            patient_centers[:, None],
            patient_offsets[:, None],
            centers[None, :n_labels],
            offsets[None, :n_labels],
            self.beta,
        )
        probabilities = (
            torch.softmax(logits, dim=-1)
            if self.objective == "softmax_bce"
            else torch.sigmoid(logits)
        )
        result = {"logit": logits, "y_prob": probabilities}
        if self.label_key in kwargs:
            target = kwargs[self.label_key].to(self.device).float()
            if target.shape != logits.shape:
                raise ValueError("target shape must match label scores")
            result["y_true"] = target
            result["loss"] = (
                _softmax_binary_cross_entropy(logits, target)
                if self.objective == "softmax_bce"
                else F.binary_cross_entropy_with_logits(logits, target)
            )
        return result
