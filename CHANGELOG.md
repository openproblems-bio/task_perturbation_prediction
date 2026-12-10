# task_perturbation_prediction (unreleased)

## BUG FIXES

* Fix the metric formulas shown in the `mean_rowwise_correlation` descriptions (#81, #82):

  - Pearson and Spearman: divide the covariance by the product of the standard deviations, not the variances.
  - Spearman: label the formula Mean-Spearman instead of Mean-Pearson.
  - Cosine: write the norms with `\lVert`/`\rVert`, because Markdown turned `\|` into a single `|`.

* Fix the typo "bis" in the `mean_rowwise_error` descriptions.


# task_perturbation_prediction 1.1.0

## MAJOR CHANGES

* Update to Viash 0.9 (PR #71):

  - Update component formats
  - Update CI
  - Update helper components
  - Add helper scripts via git submodule


# task_perturbation_prediction 1.0.0

Initial release of the Perturbation Prediction task. Initial components:

* `src/process_dataset`: Compute the DGE data from the raw single-cell counts using Limma.
* `src/control_methods`: Baseline control methods: sample, ground_truth, zeros, mean_across_celltypes, mean_across_compounds, mean_outcome.
* `src/methods`: Perturbation prediction methods: jn_ap_op2, lgc_ensemble, nn_retraining_with_pseudolabels, pyboost, scape, transformer_ensemble.
* `src/metrics`: Evaluation metrics: mean_rowwise_error, mean_rowwise_correlation.


