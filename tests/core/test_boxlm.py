"""Offline checks for the BoxLM guide and its EviCare integration."""

import copy
import hashlib
import io
import math

import networkx as nx
import pytest
import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import BoxLM, BoxLMResources, EviCare
from pyhealth.models.boxlm import (
    _intersection_log_volume,
    _softmax_binary_cross_entropy,
)


def vectors(names):
    """Stable synthetic vectors: these are not language-model embeddings."""
    return torch.stack(
        [
            torch.randn(
                8,
                generator=torch.Generator().manual_seed(
                    int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")
                ),
            )
            for name in names
        ]
    )


@pytest.fixture
def samples():
    return [
        {
            "patient_id": "p1",
            "visit_id": "v2",
            "conditions": [["a", "b"], ["b"]],
            "ccs_targets": ["a"],
            "history_icd": [["4019", "25000"], ["25000"]],
            "history_icd_versions": [[9, 9], [9]],
            "history_icd_names": [["hypertension", "diabetes"], ["diabetes"]],
            "history_ccs": [["a", "b"], ["b"]],
            "days_ago": [20.0, 2.0],
        },
        {
            "patient_id": "p2",
            "visit_id": "v3",
            "conditions": [["a"]],
            "ccs_targets": ["b"],
            "history_icd": [["4019"]],
            "history_icd_versions": [[10]],
            "history_icd_names": [["different ICD"]],
            "history_ccs": [["a"]],
            "days_ago": [4.0],
        },
    ]


@pytest.fixture
def dataset(samples):
    return create_sample_dataset(
        samples=samples,
        input_schema={"conditions": "nested_sequence"},
        output_schema={"ccs_targets": "multilabel"},
        dataset_name="boxlm_test",
    )


@pytest.fixture
def model(dataset, samples):
    labels = [
        str(k)
        for k, _ in sorted(
            dataset.output_processors["ccs_targets"].label_vocab.items(),
            key=lambda x: x[1],
        )
    ]
    graph = nx.DiGraph()
    graph.add_node("401", name="parent")
    graph.add_node("401.9", name="hypertension")
    graph.add_edge("401", "401.9")
    resources = BoxLMResources.from_samples(
        samples, labels, vectors, ontologies={9: graph}
    )
    torch.manual_seed(7)
    return BoxLM(dataset, resources)


def test_graph_versions_ancestors_and_label_order(model):
    idx = model.key_to_index
    assert ("icd", 9, "4019") in idx
    assert ("icd", 10, "4019") in idx
    assert ("icd", 9, "401") in idx
    assert [idx[("ccs", c)] for c in model.label_codes] == list(
        range(len(model.label_codes))
    )
    assert (idx[("icd", 9, "401")], idx[("icd", 9, "4019")], 0) in [
        tuple(x) for x in model.edges.tolist()
    ]
    centers, offsets = model.concept_boxes()
    assert centers.shape == offsets.shape
    assert (offsets > 0).all()


def test_training_and_guide_integration(model, dataset):
    batch = next(iter(get_dataloader(dataset, batch_size=2, shuffle=False)))
    out = model(**batch)
    assert out["logit"].shape == (2, 2)
    assert torch.isfinite(out["loss"])
    assert torch.allclose(out["y_prob"].sum(1), torch.ones(2))
    out["loss"].backward()
    for parameter in (
        model.center_mlp[0].weight,
        model.concept_attention[0].weight,
        model.time_attention[0].weight,
        model.self_offset.weight,
    ):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    evicare = EviCare(dataset, guide_model=model, k=2)
    evicare.fit_cooccurrence({"p1": ["a", "b"], "p2": ["a"]})
    guide = evicare.predict(dataset)
    llm = lambda system, prompt: "Answer: a, b"
    reranked = evicare.predict(dataset, llm=llm)
    assert len(guide) == len(reranked) == 2
    assert set(reranked[0].ranking) == set(guide[0].ranking)
    assert evicare.evaluate(guide, ks=(1,))["P@1"] >= 0


def test_other_patient_cannot_change_prediction(model, dataset):
    batch = next(iter(get_dataloader(dataset, batch_size=2, shuffle=False)))
    out = model(**batch)["logit"][0]
    modified = copy.deepcopy(batch)
    modified["history_icd"][1] = [["NEW"]]
    modified["history_icd_versions"][1] = [[10]]
    modified["history_ccs"][1] = [["NEW"]]
    modified["days_ago"][1] = [9999.0]
    assert torch.allclose(out, model(**modified)["logit"][0])
    changed_target = copy.deepcopy(batch)
    changed_target["ccs_targets"][0] = 1 - changed_target["ccs_targets"][0]
    assert torch.allclose(out, model(**changed_target)["logit"][0])


def test_numerical_stability_and_gradients():
    centers = torch.tensor([[-100.0, 0.0], [100.0, 0.0]], requires_grad=True)
    offsets = torch.ones_like(centers, requires_grad=True)
    value = _intersection_log_volume(
        centers[0], offsets[0], centers[1], offsets[1], 0.2
    )
    assert torch.isfinite(value)
    value.backward()
    assert torch.isfinite(centers.grad).all()
    assert centers.grad.abs().sum() > 0


def test_softmax_bce_matches_reference_and_handles_extreme_scores():
    logits = torch.tensor([[2.0, -1.0, 0.5], [-1.0, 0.5, 2.0]], requires_grad=True)
    target = torch.tensor([[1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    expected = torch.nn.functional.binary_cross_entropy(logits.softmax(-1), target)
    actual = _softmax_binary_cross_entropy(logits, target)
    assert torch.allclose(actual, expected)
    expected_grad = torch.autograd.grad(expected, logits, retain_graph=True)[0]
    actual_grad = torch.autograd.grad(actual, logits)[0]
    assert torch.allclose(actual_grad, expected_grad, atol=1e-7)

    extreme = torch.tensor([[1000.0, -1000.0]], requires_grad=True)
    loss = _softmax_binary_cross_entropy(extreme, torch.tensor([[0.0, 1.0]]))
    loss.backward()
    assert loss.item() == pytest.approx(2000.0)
    assert torch.allclose(extreme.grad, torch.tensor([[1.0, -1.0]]), atol=1e-4)


@pytest.mark.parametrize("time_encoding", ["paper", "log1p"])
def test_temporal_attention_uses_configured_per_patient_gaps(
    model, dataset, time_encoding
):
    model.time_encoding = time_encoding
    batch = next(iter(get_dataloader(dataset, batch_size=2, shuffle=False)))
    captured = []
    hook = model.time_attention.register_forward_pre_hook(
        lambda module, args: captured.append(args[0].detach().clone())
    )
    try:
        model(**batch)
    finally:
        hook.remove()
    days = torch.tensor([[20.0], [2.0]])
    assert torch.equal(captured[0], days if time_encoding == "paper" else days.log1p())
    assert captured[1].shape == (1, 1)


def test_rejects_invalid_resource_graph(model, dataset):
    resources = BoxLMResources(
        keys=[("ccs", c) for c in model.label_codes] + [("unknown",)],
        names=model.label_codes + ["unknown"],
        vectors=torch.ones(len(model.label_codes) + 1, 4),
        edges=torch.empty((0, 3), dtype=torch.long),
        label_codes=model.label_codes,
    )
    invalid = copy.deepcopy(resources)
    invalid.edges = torch.tensor([[0, len(invalid.keys), 0]])
    with pytest.raises(ValueError, match="edge endpoints"):
        BoxLM(dataset, invalid)
    invalid = copy.deepcopy(resources)
    invalid.edges = torch.tensor([[0, 1, 4]])
    with pytest.raises(ValueError, match="edge relation"):
        BoxLM(dataset, invalid)
    with pytest.raises(ValueError, match="time_encoding"):
        BoxLM(dataset, resources, time_encoding="unsupported")


def test_time_gap_changes_history_weights(model, dataset):
    with torch.no_grad():
        model.time_attention[0].weight.fill_(0.1)
        model.time_attention[0].bias.zero_()
        model.time_attention[2].weight.fill_(0.1)
        model.time_attention[2].bias.zero_()
    batch = next(iter(get_dataloader(dataset, batch_size=2, shuffle=False)))
    changed = copy.deepcopy(batch)
    changed["days_ago"][0] = list(reversed(batch["days_ago"][0]))
    assert not torch.allclose(model(**batch)["logit"][0], model(**changed)["logit"][0])


def test_gumbel_score_matches_paper_equations():
    center_a = torch.tensor([0.1, 0.3], dtype=torch.float64)
    center_b = torch.tensor([-0.1, 0.2], dtype=torch.float64)
    offset_a = torch.tensor([0.5, 0.4], dtype=torch.float64)
    offset_b = torch.tensor([0.2, 0.6], dtype=torch.float64)
    beta = 0.2
    expected = 0.0
    for ca, cb, oa, ob in zip(center_a, center_b, offset_a, offset_b):
        lower = beta * math.log(math.exp((ca - oa) / beta) + math.exp((cb - ob) / beta))
        upper = -beta * math.log(
            math.exp(-(ca + oa) / beta) + math.exp(-(cb + ob) / beta)
        )
        expected += math.log(
            beta * math.log1p(math.exp((upper - lower) / beta - 2 * 0.5772156649015329))
        )
    actual = _intersection_log_volume(center_a, offset_a, center_b, offset_b, beta)
    assert actual.item() == pytest.approx(expected)


def test_gumbel_score_matches_reference_on_fixed_boxes():
    # Expected scores were computed with cal_logit_box from reference commit
    # 0f73a1b; that function needs no graph files or trained weights.
    center_a = torch.tensor([[0.1, 0.3], [1.0, -2.0]], dtype=torch.float64)
    offset_a = torch.tensor([[0.5, 0.4], [0.2, 0.8]], dtype=torch.float64)
    center_b = torch.tensor([[-0.1, 0.2], [0.8, -1.0]], dtype=torch.float64)
    offset_b = torch.tensor([[0.2, 0.6], [0.7, 0.6]], dtype=torch.float64)
    actual = _intersection_log_volume(center_a, offset_a, center_b, offset_b, 0.2)
    assert actual.tolist() == pytest.approx([-2.55788285678089, -3.0005375979385605])


def test_validation_and_state_roundtrip(model, dataset, samples):
    batch = next(iter(get_dataloader(dataset, batch_size=2, shuffle=False)))
    original = model(**batch)["logit"].detach()
    other = copy.deepcopy(model)
    other.key_to_index = {
        key: len(model.key_to_index) - index - 1
        for key, index in model.key_to_index.items()
    }
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    other.load_state_dict(torch.load(buffer, weights_only=True))
    assert torch.equal(original, other(**batch)["logit"].detach())
    with pytest.raises(ValueError, match="label order"):
        resources = BoxLMResources.from_samples(
            samples, list(reversed(model.label_codes)), vectors
        )
        BoxLM(dataset, resources)
    bad = copy.deepcopy(batch)
    bad["days_ago"][0] = [-1, 1]
    with pytest.raises(ValueError, match="time gaps"):
        model(**bad)
    bad = copy.deepcopy(batch)
    bad["history_icd_versions"][0][0][0] = 8
    with pytest.raises(ValueError, match="unsupported ICD version"):
        model(**bad)


def test_sigmoid_objective_is_a_distinct_experiment(model, dataset):
    model.objective = "sigmoid_bce"
    batch = next(iter(get_dataloader(dataset, batch_size=2, shuffle=False)))
    output = model(**batch)
    assert torch.allclose(output["y_prob"], torch.sigmoid(output["logit"]))
    assert torch.allclose(
        output["loss"],
        torch.nn.functional.binary_cross_entropy_with_logits(
            output["logit"], batch["ccs_targets"]
        ),
    )


def test_resources_ignore_targets_and_reject_misaligned_history(samples, model):
    changed = copy.deepcopy(samples)
    changed[0]["ccs_targets"] = ["never-observed"]
    left = BoxLMResources.from_samples(samples, model.label_codes, vectors)
    right = BoxLMResources.from_samples(changed, model.label_codes, vectors)
    assert left.keys == right.keys
    assert torch.equal(left.edges, right.edges)
    changed[0]["history_icd_versions"][0] = []
    with pytest.raises(ValueError, match="unaligned diagnoses"):
        BoxLMResources.from_samples(changed, model.label_codes, vectors)
