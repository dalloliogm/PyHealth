pyhealth.models.BoxLM
=====================

BoxLM (Tan et al., `ICML 2025 <https://proceedings.mlr.press/v267/tan25e.html>`_)
combines semantic concept embeddings and an ontology with box representations
for next-visit diagnosis prediction. ``BoxLMResources.from_samples`` builds a
vocabulary and a directed ICD/CCS graph from the supplied training histories.
Pass PyHealth ICD graphs through ``ontologies`` to include parent-child edges.
Pass BioBERT CLS embeddings with ``biobert_embeddings`` for the paper's
semantic initialization; the optional Transformers model must be available
locally or downloaded separately.

``BoxLM`` accepts an EviCare task dataset and returns one score per CCS label.
It can be passed to ``EviCare(dataset, guide_model=boxlm)``. Fit EviCare's
co-occurrence graph from training patients only. The task supplies versioned
ICD histories, CCS parents and the time from each historical visit to the
predicted visit. Thus this temporal representation assumes the target
admission time is known at prediction time. Use an earlier prediction anchor
and calculate gaps accordingly for other settings.

This implementation follows the paper's concept/visit/patient boxes and
Gumbel-smoothed intersection and its softmax plus binary cross-entropy
objective. Its implementation of that loss is mathematically equivalent to
softmax followed by binary cross-entropy, but avoids saturated probabilities
for extreme scores. Because softmax normalizes the scores, they are not
independent multilabel probabilities. The optional ``sigmoid_bce`` objective
is a different experiment.

Differences from the reference implementation
---------------------------------------------

The independently implemented model is an **inductive adaptation**, not an
exact port. Its time attention uses each patient's raw time gaps as in the
paper; the reference applies an inverse-time transform and normalizes over its
visit-node array. ``time_encoding="log1p"`` selects the earlier prototype's
log-scaled input, which is a separate experiment. The semantic projection now
includes the reference's layer normalization. The prior prototype's saved
weights are not directly compatible with this projection architecture.

To support unseen patients, visit boxes are computed from the input history
instead of using split-specific trainable visit nodes. Ontology offsets use
four relation-specific message transforms with a softplus nonlinearity; the
reference uses two precomputed adjacency matrices and a self transform. The
reference does not provide all preprocessing artifacts needed to reconstruct
its second matrix. Attention and graph aggregation also differ. The stable
Gumbel implementation agrees with the reference on ordinary test boxes, but
keeps gradients for widely separated boxes where the reference's small
additive constant can dominate. Unknown concepts use a shared unknown vector.
These choices have not been validated against the full reference pipeline.

The notebook defaults to synthetic concept vectors and a tiny mapping. It can
optionally use BioBERT embeddings, but neither demo setting is a paper
performance reproduction.

The label vocabulary is supplied by the dataset processor. A dataset built
before splitting can expose held-out label vocabulary; use a fixed, externally
specified ontology or fit processors on training patients for an evaluation.
Fit graph resources from training histories and never include held-out labels
or future visits in those histories. PyHealth's EviCare implementation has
additional documented differences from the paper, so adding this guide alone
does not reproduce EviCare(B).

.. autoclass:: pyhealth.models.BoxLM
   :members:

.. autoclass:: pyhealth.models.BoxLMResources
   :members:

.. autofunction:: pyhealth.models.boxlm.biobert_embeddings
