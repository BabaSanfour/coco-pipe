.. _dim-reduction-evaluation:

=============================
Evaluation and Interpretation
=============================

Evaluation and Method Comparison
================================

The evaluation layer answers two questions:

1. **For one embedding**: how well does it preserve the structure of the
   original data?
2. **Across multiple embeddings**: which reducer should I prefer for this
   dataset?

Both flow through a single pure evaluator
(:func:`~coco_pipe.dim_reduction.evaluation.core.evaluate_embedding`) that
emits tidy long-form records, then consumed either through manager scoring or
through :class:`~coco_pipe.dim_reduction.evaluation.MethodSelector` for
ranking.

---

1. Standard 2D Metric Catalog
-----------------------------

All standard metrics operate on an embedding of shape
``(n_samples, n_components)`` and the corresponding original ``X`` with shape
``(n_samples, n_features)``. The first three are computed from a shared
co-ranking matrix; the last is distance-based.

================================  ==================================================
Metric                            What it measures
================================  ==================================================
``trustworthiness``               Penalizes *intrusions* — points that appear in the
                                  embedding's ``k``-nearest neighbors but were not
                                  in the original's ``k``-NN. ``[0, 1]``, higher is
                                  better.
``continuity``                    Penalizes *extrusions* — points that were in the
                                  original's ``k``-NN but were pushed out of the
                                  embedding's ``k``-NN. ``[0, 1]``, higher is better.
``lcmc``                          Local Continuity Meta-Criterion: overlap of the
                                  original and embedding ``k``-NN sets, normalized.
``mrre_intrusion`` /              Mean Relative Rank Error split into intrusion and
``mrre_extrusion`` /              extrusion components, and combined as
``mrre_total``                    ``mrre_total``. Lower is better.
``shepard_correlation``           Spearman correlation between original and embedded
                                  pairwise distances, computed on a subsample.
================================  ==================================================

The co-ranking-based metrics share a per-sample-size validity domain:
``2 * n_samples - 3 * k - 1 > 0``. The evaluator validates this before
computing and surfaces a clear error if it fails.

.. code-block:: python

   from coco_pipe.dim_reduction import DimReduction, trustworthiness, continuity, lcmc
   from coco_pipe.dim_reduction.evaluation.metrics import compute_coranking_matrix

   reducer = DimReduction("PCA", n_components=2)
   embedding = reducer.fit_transform(X)

   # Direct use of the primitives (rare — usually done via score()):
   Q = compute_coranking_matrix(X, embedding)
   print(trustworthiness(Q, k=10), continuity(Q, k=10), lcmc(Q, k=10))

In practice, prefer the manager:

.. code-block:: python

   reducer.score(embedding, X=X, k_values=[5, 10, 20])
   reducer.metrics_           # scalar summaries
   reducer.metric_records_    # tidy long-form, one row per (metric, k)

---

2. Trajectory Metrics (Native 3D Paths)
---------------------------------------

When ``X_emb.shape == (n_trajectories, n_times, n_dims)``, the evaluator
switches to trajectory metrics. They are covered in detail in
:ref:`dim-reduction-trajectories`.

---

3. Calling the Pure Evaluator Directly
--------------------------------------

Most workflows go through ``DimReduction.score``, but the pure evaluator is
public for advanced use:

.. code-block:: python

   from coco_pipe.dim_reduction.evaluation.core import evaluate_embedding

   payload = evaluate_embedding(
       X_emb=embedding,
       X=X,
       method_name="UMAP",
       metrics=["trustworthiness", "continuity"],
       k_values=[5, 10, 20],
       random_state=42,
   )
   payload["metrics"]       # scalar summaries
   payload["records"]       # tidy long-form, ready for plotting / reports
   payload["diagnostics"]   # arrays (e.g., coranking_matrix, shepard_distances)

Inputs:

================================  ==========================================
``X_emb``                         2D ``(n_samples, n_components)`` for
                                  standard metrics; 3D
                                  ``(n_trajectories, n_times, n_dims)`` for
                                  trajectory metrics.
``X``                             Required for 2D paths; optional for 3D.
``metrics``                       Optional metric subset; defaults to "all
                                  applicable for the shape".
``labels`` / ``groups``           Used by supervised separation metrics and
                                  ``trajectory_separation``.
``sample_weight``                 ``"group"``: each group counts once within
                                  each class in the separation metrics.
``times``                         Optional time coords for trajectory AUC.
``random_state``                  Seed for sampled Shepard distances.
================================  ==========================================

Output: a dict with keys ``embedding``, ``metrics``, ``metadata``,
``diagnostics``, ``records``, ``artifacts``.

---

4. Tidy Records Schema
----------------------

Every record is a flat dictionary with at minimum:

================  =================================================
``method``        Reducer name (filled in by the manager / selector).
``metric``        Metric name (e.g., ``"trustworthiness"``).
``value``         Numeric value.
``scope``         Parameter dimension this row is parameterized by
                  (``"k"``, ``"time"``, ``"window"``, ``"pair"``, …) or
                  ``None`` for global scalars.
``scope_value``   Value of ``scope`` for this row.
================  =================================================

Optional columns survive when present: ``group``, ``condition``, ``pair``,
``subject``, ``session``, ``seed``, ``fold``. These are not required by the
selector but pass through to plots and reports unchanged.

This is the same shape consumed by:

- :func:`coco_pipe.viz.plot_metrics` for visualization,
- :class:`~coco_pipe.dim_reduction.evaluation.MethodSelector` for ranking,
- :meth:`coco_pipe.report.Report.add_comparison` for report sections.

---

5. ``MethodSelector``: Post-Hoc Comparison and Ranking
------------------------------------------------------

:class:`~coco_pipe.dim_reduction.evaluation.MethodSelector` is a thin
collector + ranker over already-scored reducers. It never fits or scores
anything — only what's already cached.

5.1 Construction
~~~~~~~~~~~~~~~~

.. code-block:: python

   from coco_pipe.dim_reduction.evaluation import MethodSelector

   reducers = [DimReduction(m, n_components=2) for m in ["PCA", "UMAP", "Isomap"]]
   for r in reducers:
       emb = r.fit_transform(X)
       r.score(emb, X=X, k_values=[5, 10, 20])

   selector = MethodSelector(reducers).collect()
   # Or: MethodSelector({"pca": pca_reducer, "umap": umap_reducer}).collect()

You can also build from existing records:

.. code-block:: python

   selector = MethodSelector.from_records(metric_records)
   selector = MethodSelector.from_frame(metric_frame)

5.2 Frame Export and Ranking
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   frame = selector.to_frame()         # tidy DataFrame
   ranked = selector.rank_methods(
       selection_metric="trustworthiness",
       selection_k=10,
       tie_breakers=["continuity"],
   )
   best_name = ranked.iloc[0]["method"]

``rank_methods`` ranks by **mean** of the selected metric. For ``k``-scoped
metrics, ``selection_k`` narrows comparison to one neighborhood size; ties
are broken using each successive ``tie_breakers`` metric.

5.3 Failure modes the selector catches
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Reducers without cached ``metric_records_`` (you forgot to call
  ``score()``).
- Asking to rank by a metric that no reducer ever computed.
- Asking for a ``selection_k`` that none of the records cover.

These all raise :class:`ValueError` at ranking time with a specific message.

---

6. Driving Evaluation From ``EvaluationConfig``
-----------------------------------------------

When the same metric stack is used across many experiments, drive everything
from one :class:`~coco_pipe.dim_reduction.config.EvaluationConfig`:

.. code-block:: python

   from coco_pipe.dim_reduction.config import EvaluationConfig

   eval_cfg = EvaluationConfig(
       metrics=["trustworthiness", "continuity", "lcmc"],
       k_range=[5, 10, 20],
       selection_metric="trustworthiness",
       selection_k=10,
       tie_breakers=["continuity"],
       separation_method="centroid",
   )

   for r in reducers:
       emb = r.fit_transform(X)
       r.score(emb, X=X,
               metrics=eval_cfg.metrics,
               k_values=eval_cfg.k_range,
               separation_method=eval_cfg.separation_method)

   ranked = MethodSelector(reducers).collect().rank_methods(
       selection_metric=eval_cfg.selection_metric,
       selection_k=eval_cfg.selection_k,
       tie_breakers=eval_cfg.tie_breakers,
   )

.. _dim-reduction-interpretation:

Feature Interpretation
======================

Interpretation answers: *which input features appear to drive each embedding
axis*? This is independent of preservation scoring (covered in
:ref:`dim-reduction-evaluation`).

Three backends with different cost / reducer-class tradeoffs are available
through :meth:`coco_pipe.dim_reduction.DimReduction.interpret` and the pure
backend :func:`coco_pipe.dim_reduction.analysis.interpret_features`.

---

1. Backends at a Glance
-----------------------

==================  ==========================================  ========================
Backend             What it measures                            Reducer requirements
==================  ==========================================  ========================
``correlation``     Spearman correlation between each input     Any reducer (just needs
                    feature and each embedding axis.            an embedding).
``perturbation``    Mean-squared shift in the embedding when    Any reducer with a
                    each feature is independently shuffled.     fitted ``transform``.
``gradient``        Encoder saliency: ``∂‖z‖ / ∂x`` averaged    Torch-based encoders
                    over samples.                               (``ParametricUMAP``,
                                                                ``TopologicalAE``).
==================  ==========================================  ========================

All three return tidy long-form records suitable for the same plotting and
report paths.

---

2. Correlation (Default)
------------------------

Spearman correlation between every column of ``X`` and every column of
``X_emb``. Returns a nested mapping of dimension → feature → correlation,
sorted by absolute magnitude within each dimension.

.. code-block:: python

   from coco_pipe.dim_reduction.analysis import correlate_features

   per_dim = correlate_features(X, X_emb, feature_names=feature_names)
   # {"Dimension 1": {"feat_07": -0.81, "feat_12": 0.74, ...}, ...}

When the input is constant or the embedding axis is degenerate, the Spearman
coefficient is undefined; ``correlate_features`` reports those as ``0.0`` so
the output stays sortable.

Cost: ``O(n_features * n_components)`` Spearman calls — essentially free.

---

3. Perturbation Importance
--------------------------

Model-agnostic. For each feature, shuffle it ``n_repeats`` times, ask the
reducer to re-embed, and measure mean squared deviation from the reference
embedding. Aggregate across repeats and normalize so importances sum to 1.

.. code-block:: python

   from coco_pipe.dim_reduction.analysis import perturbation_importance

   scores = perturbation_importance(
       reducer.reducer,                # the underlying fitted reducer
       X,
       feature_names=feature_names,
       X_emb=X_emb,
       n_repeats=5,
       random_state=42,
   )
   # {"feat_07": 0.31, "feat_12": 0.18, ...}

Cost: ``n_features * n_repeats`` calls to ``transform``. For methods where
``transform`` is expensive (PHATE, TSNE — though TSNE doesn't even expose
``transform``), this is slow.

Caveats:

- **Requires ``transform``.** Non-parametric methods (``TSNE``, ``MDS``,
  ``PHATE``, ``Isomap``, ``LLE``, ``SpectralEmbedding``) do not implement it.
  Use ``correlation`` or fit a parametric proxy.
- **Correlated features dilute importance.** If two features are perfectly
  correlated, shuffling one barely changes the embedding — both will appear
  unimportant.
- **Stochastic.** Set ``random_state`` for reproducibility.

---

4. Gradient Saliency
--------------------

Encoder-based methods can compute ``∂‖z‖ / ∂x`` analytically. The backend
calls ``wrapper.get_pytorch_module()``, runs ``z = encoder(x)``, backpropagates
``z.sum()``, and averages absolute gradients across the sample axis.

.. code-block:: python

   from coco_pipe.dim_reduction.analysis import gradient_importance

   scores = gradient_importance(
       reducer.reducer,                # the underlying torch-backed reducer
       X,
       feature_names=feature_names,
   )
   # {"feat_07": 0.41, ...} for 1D inputs;
   # {"importance_matrix": ndarray} for higher-rank inputs.

Cost: one forward + one backward pass. The cheapest option *when applicable*.

Requirements:

- The reducer must expose ``get_pytorch_module()`` returning a module with an
  ``encoder`` submodule.
- Currently supported: ``ParametricUMAP``, ``TopologicalAE``.
- ``torch`` must be installed. Use the ``[topology]`` or ``[parametric-umap]``
  extras depending on the reducer.

---

5. Unified Backend: ``interpret_features``
------------------------------------------

For most workflows, use the high-level backend directly through the manager:

.. code-block:: python

   result = reducer.interpret(
       X,
       X_emb=embedding,
       analyses=["correlation", "perturbation"],
       feature_names=feature_names,
       n_repeats=5,
       random_state=42,
   )
   result["analysis"]   # dict keyed by analysis name
   result["records"]    # tidy long-form records

The same backend is also importable as a pure function:

.. code-block:: python

   from coco_pipe.dim_reduction.analysis import interpret_features

   payload = interpret_features(
       X,
       X_emb=embedding,
       model=reducer.reducer,
       analyses=["correlation", "perturbation"],
       feature_names=feature_names,
       method_name="UMAP",
       n_repeats=5,
       random_state=42,
   )

Outputs are cached on ``DimReduction.interpretation_`` and
``DimReduction.interpretation_records_`` so subsequent plotting and reporting
don't need to recompute.

---

6. Visualization
----------------

Tidy records flow straight into :func:`coco_pipe.viz.plot_feature_importance`
(in the dim-reduction module) and :func:`coco_pipe.viz.plot_feature_correlation_heatmap`.

.. code-block:: python

   from coco_pipe.viz import (
       plot_reduction_feature_importance,
       plot_feature_correlation_heatmap,
   )

   plot_reduction_feature_importance(
       reducer.interpretation_records_,
       analysis="perturbation",
       method=reducer.method,
       top_n=20,
   )
   plot_feature_correlation_heatmap(
       reducer.interpretation_["correlation"],
       method=reducer.method,
   )

---

7. Choosing a Backend
---------------------

- **First pass on any reducer**: ``correlation`` — cheap, always available.
- **Parametric reducer with a non-trivial cost per ``transform``**:
  ``perturbation`` — gives a true input → output sensitivity but is
  ``n_features``-times slower.
- **Encoder-based reducer**: ``gradient`` — by far the cheapest accurate
  measure when it applies.

Combine them: ``correlation`` for ranking, ``perturbation`` or ``gradient``
for the final published interpretation.

---

8. Component Matching (``match_components``)
--------------------------------------------

:func:`~coco_pipe.dim_reduction.match_components` (also in
:mod:`coco_pipe.dim_reduction.analysis`) aligns two sets of linear component
loadings one-to-one by maximizing the sum of absolute cosine similarities via
the Hungarian algorithm (:func:`scipy.optimize.linear_sum_assignment`). Because
linear component signs are arbitrary, matching compares absolute cosines and
returns sign-alignment factors (``+1.0`` or ``-1.0``) alongside matched indices
and rank shifts.

.. code-block:: python

   from coco_pipe.dim_reduction import match_components

   matched = match_components(ref_components, cand_components, n_reference=4)
   matched["matched_indices"]   # candidate index for each reference component
   matched["abs_cosines"]       # |cos| in [0, 1]
   matched["signs"]             # +1.0 or -1.0 sign alignment
   matched["rank_shifts"]       # matched_indices - ref_indices

---

9. Component Stability (``component_stability``, ``leave_one_out_stability``, ``split_half_stability``)
-------------------------------------------------------------------------------------------------------

:func:`~coco_pipe.dim_reduction.evaluation.basis.component_stability` (re-exported
from :mod:`coco_pipe.dim_reduction`) applies
:func:`~coco_pipe.dim_reduction.analysis.match_components` to a sequence of
``(reference, candidate)`` loading pairs, such as leave-one-out or split-half
refits. It stacks the per-pair match outputs along axis 0 and summarizes the
absolute cosine similarity of each component by its median, 5th percentile, and
minimum across pairs.

Two refit drivers wrap the resampling loops over a per-group array ``X`` of
shape ``(n_groups, ...)`` and a callable ``fit_fn`` that maps one averaged
group array to a 2-D loading matrix:

- :func:`~coco_pipe.dim_reduction.evaluation.basis.leave_one_out_stability`
  averages all groups except ``i`` in ``float64`` for each ``i``
  (``n_groups >= 3``) and matches each refit against ``reference``.
- :func:`~coco_pipe.dim_reduction.evaluation.basis.split_half_stability` draws
  ``n_splits`` random permutations of the ``n_groups >= 4`` groups, splits each
  at ``n_groups // 2``, averages each half in ``float64``, and refits both
  halves. It matches both halves to ``reference``, aligns both to the reference
  orientation, and compares halves row-wise so index ``i`` always tracks
  reference component ``i`` and ``matched_indices`` / ``rank_shifts`` have
  shape ``(n_splits, k, 2)``.

.. code-block:: python

   from coco_pipe.dim_reduction import (
       component_stability,
       leave_one_out_stability,
       split_half_stability,
   )

   # Direct pair aggregation
   stab = component_stability(pairs, n_reference=4)
   stab["abs_cosines"]          # (n_pairs, 4) |cos| per pair and component
   stab["matched_indices"]      # (n_pairs, 4) matched candidate index
   stab["rank_shifts"]          # (n_pairs, 4) matched_indices - ref_indices
   stab["signs"]                # (n_pairs, 4) +1.0 or -1.0 sign alignment
   stab["median_abs_cos"]       # (4,) median |cos| across pairs
   stab["q05_abs_cos"]          # (4,) 5th percentile of |cos|
   stab["min_abs_cos"]          # (4,) minimum |cos| across pairs

   # Leave-one-group-out and reference-aligned split-half refits
   loo = leave_one_out_stability(group_data, fit_fn, ref_components, n_reference=4)
   sh = split_half_stability(
       group_data, fit_fn, ref_components, n_splits=200,
       n_reference=4, random_state=0,
   )
   sh["matched_indices"]        # (200, 4, 2) half-1 and half-2 matches to ref
   sh["splits"]                 # (200, n_groups) int32 group permutations

---

10. Basis Projection and Explained Variance (``project_basis``, ``projected_explained_variance``)
-------------------------------------------------------------------------------------------------

:func:`~coco_pipe.dim_reduction.evaluation.basis.project_basis` and
:func:`~coco_pipe.dim_reduction.evaluation.basis.projected_explained_variance`
(both re-exported from :mod:`coco_pipe.dim_reduction`) operate on arrays ``X``
of shape ``(..., n_features)``, a loading matrix ``components`` of shape
``(n_components, n_features)``, and a center vector ``mean`` of shape
``(n_features,)``.

- :func:`~coco_pipe.dim_reduction.evaluation.basis.project_basis` computes
  ``(X - mean) @ components.T`` while preserving floating dtype (``float32``
  stays ``float32``; non-floating inputs promote to ``float64``). Any
  trailing-axis row containing ``NaN`` or ``±inf`` yields all ``NaN`` in the
  projected output.
- :func:`~coco_pipe.dim_reduction.evaluation.basis.projected_explained_variance`
  flattens leading axes of ``X``, excludes non-finite rows, and returns the
  fraction of squared deviation around ``mean`` captured by each orthonormal
  basis row (or ``NaN`` when no finite rows remain or total squared deviation
  is zero).

.. code-block:: python

   from coco_pipe.dim_reduction import project_basis, projected_explained_variance

   # X_new: (..., n_features), components: (k, n_features), mean: (n_features,)
   scores = project_basis(X_new, components, mean)         # (..., k)
   ratios = projected_explained_variance(X_new, components, mean)
   total_ratio = ratios.sum()   # total variance fraction captured by the basis

---

11. Statistical Tables (``grouped_p_adjust``, ``permutation_cluster_1samp_table``, ``cluster_p_adjust``)
------------------------------------------------------------------------------------------------------

:func:`~coco_pipe.dim_reduction.evaluation.stats.grouped_p_adjust` and
:func:`~coco_pipe.dim_reduction.evaluation.stats.permutation_cluster_1samp_table`
(both re-exported from :mod:`coco_pipe.dim_reduction` and
:mod:`coco_pipe.dim_reduction.evaluation`) build tidy :class:`pandas.DataFrame`
statistical summaries directly from tables and arrays.

- :func:`~coco_pipe.dim_reduction.evaluation.stats.grouped_p_adjust` applies
  Benjamini-Hochberg false discovery rate control (``method="bh"``,
  :func:`scipy.stats.false_discovery_control`) or Holm's step-down familywise
  error rate control (``method="holm"``) independently within groups
  defined by ``group_cols`` (or across all rows when ``group_cols`` is empty).
  It preserves the input index, leaves non-finite p-values as ``NaN``, and
  optionally writes a boolean rejection column ``reject_col`` at ``alpha``.
- :func:`~coco_pipe.dim_reduction.evaluation.stats.permutation_cluster_1samp_table`
  wraps :func:`mne.stats.permutation_cluster_1samp_test` and
  :func:`mne.stats.spatio_temporal_cluster_1samp_test` for one-sample
  sign-flip cluster tests in three modes: 1D temporal
  ``(n_subjects, n_times)`` with ``times``, 2D spatial
  ``(n_subjects, n_space)`` with ``adjacency`` and ``times=None``, and 3D
  spatiotemporal ``(n_subjects, n_times, n_space)`` with ``times`` and
  ``adjacency`` (a matrix is required whenever there is a spatial axis).
  The temporal mode requires ``adjacency=None``. It drops subjects
  with non-finite values, reports each cluster's extent, peak location, member labels
  (``regions``, spatial modes), mean difference, 95% confidence interval,
  Cohen's ``d_z``, cluster mass, and cluster p-value, and emits a single
  ``cluster_idx=0`` placeholder row when fewer than two finite subjects remain
  or no cluster exceeds the threshold.
- :func:`~coco_pipe.dim_reduction.evaluation.stats.cluster_p_adjust` takes the
  rows of several cluster tests, gives each tested unit (``unit_cols``) one
  p-value, its smallest cluster p-value (1 when the test ran without a cluster,
  ``NaN`` when too few subjects remained), and adjusts these across units
  within ``group_cols`` with :func:`grouped_p_adjust`.
  :func:`~coco_pipe.dim_reduction.evaluation.stats.cluster_passes` marks the
  clusters below ``alpha`` on both p-values.
- :func:`~coco_pipe.dim_reduction.evaluation.stats.attach_cluster_p` joins the
  smallest significant (``cluster_idx > 0``) cluster p-value and adjusted
  p-value from a cluster table onto each matching unit of a map table, leaving
  units outside every cluster as ``NaN``.
- :func:`~coco_pipe.dim_reduction.evaluation.stats.nested_cv_ols_r2` computes
  pooled out-of-fold OLS :math:`R^2` (total sum of squares referenced to each
  training fold's mean) over candidate predictors ``(n_candidates, n_samples,
  n_times, n_features)`` and targets ``(n_samples, n_times, n_targets)``,
  masking non-finite ``(sample, time)`` pairs and selecting one candidate per
  outer fold and target by inner cross-validation over ``selection_mask``.
- :func:`~coco_pipe.dim_reduction.evaluation.stats.permutation_familywise_separation_auc`
  vectorizes ``method="centroid"`` across permutations for pooled and
  ``per_subject=True`` contrasts, supports threaded parallelism via ``n_jobs``,
  and accepts optional per-trial or per-contrast ``blocks`` for block-level
  label permutation inside each stratum.
- :func:`~coco_pipe.dim_reduction.evaluation.stats.leave_one_out_lag` computes
  z-scored leave-one-subject-out cross-correlation lags over a comparison window
  with edge and tie diagnostics.
- :func:`~coco_pipe.dim_reduction.evaluation.stats.ols_slope_summary` summarizes
  simple OLS slope and intercept with Student-t confidence intervals and a
  two-sided test against any reference ``null_slope``.
- :func:`~coco_pipe.dim_reduction.evaluation.stats.permutation_covariate_cluster_table`
  runs a spatial cluster permutation test for between-subject OLS slopes on a
  covariate after removing ``null_slope * x``, sharing each permutation across
  all spatial targets.

.. code-block:: python

   from coco_pipe.dim_reduction import (
       grouped_p_adjust,
       permutation_cluster_1samp_table,
   )

   # Benjamini-Hochberg FDR within independent families
   corrected = grouped_p_adjust(
       stats_df,
       group_cols=("band", "metric"),
       method="bh",
       p_col="p",
       q_col="q_fdr",
       alpha=0.05,
       reject_col="reject",
   )

   # 1D temporal cluster permutation table
   clusters_1d = permutation_cluster_1samp_table(
       diff_curves,             # (n_subjects, n_times)
       times=times_s,
       cluster_forming_p=0.05,
       n_permutations=10_000,
       tail=0,
       random_state=0,
   )

   # 3D spatiotemporal cluster permutation table
   clusters_3d = permutation_cluster_1samp_table(
       diff_maps,               # (n_subjects, n_times, n_regions)
       times=times_s,
       adjacency=region_adj,
       space_labels=region_names,
       n_permutations=10_000,
       random_state=0,
   )
