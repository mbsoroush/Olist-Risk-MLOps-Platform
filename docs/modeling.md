# Modeling approach (Parts 3a and 3b)

Goal: estimate, at checkout, the probability that an order will be delivered later than the
estimated delivery date.

## Data and split

- Input: `features.order_features`, labeled rows only (delivered orders with a delivery date).
- Split by purchase date, never randomly: train before 2018-04-01, validation until 2018-06-01,
  test afterwards. The test split is evaluated **once**, for the champion only.
- The late rate falls over time (about 7.9% train, 5.5% validation, 3.6% test), so prevalence is
  logged next to every metric. PR-AUC depends on prevalence: compare it with the late rate,
  not with other splits.

## Models

| Model | Purpose |
|---|---|
| Logistic regression | Honest baseline: median imputation with missing flags, scaling, one-hot categories |
| LightGBM | Gradient boosting: native missing values, categorical codes, early stopping on validation |

Both are scikit-learn pipelines (preprocessing + estimator), so the registered artifact scores a
raw feature frame with no extra code. The pipeline is logged to MLflow with its input example
and signature.

## Metrics

- **PR-AUC** (main metric, champion selection) and **ROC-AUC** for ranking quality.
- **Brier score** and a **calibration** table and plot: are predicted probabilities honest?
- **Precision, recall, F2 and alert rate** at one operating threshold.
- **Precision, recall and lift in the top 5, 10 and 20% riskiest orders**: what a team with
  limited capacity would see.
- Accuracy alone is meaningless with this imbalance and is not reported.

## Threshold policy

The threshold maximises F2 on the validation split (recall counts more than precision, because
a missed late order costs more than a needless early warning). It is chosen on validation only
and then applied unchanged to the test split. Under drift the alert rate on test can differ from
validation; that is reported, not hidden.

## Error analysis

`error_analysis_<split>_<model>.csv` shows, per segment (seller history, states, category,
distance band, purchase month): size, late rate, mean predicted risk, alert rate, precision and
recall. Use it to find where the model is weak, for example cold-start sellers.

## Reproducibility

Every run records: parameters, git commit, feature version, split sizes and late rates, the
feature column list, the SHA-256 of each raw source file and the feature build log
(`data_lineage.json`). The champion is registered as `olist-late-delivery-risk` with the alias
`champion`; the API will load that alias.

## Running it

```bash
make mlflow-up
make train
```

Then open http://localhost:5001 and compare the runs. Use `olist-risk train --model baseline`
to train a single model.


## Experiments and the rolling backtest (Part 3b)

The first results showed weak signal that fades over time (validation PR-AUC about 2.7 times the
late rate, test about 1.6 times), and LightGBM lost to logistic regression. Part 3b investigates
why and tests fixes, always through the same tracked pipeline.

**Variants** (`olist-risk variants`, `src/olist_risk/training/variants.py`) are named, plain-data
descriptions of a model: algorithm, dropped features, training window, recency weighting and
LightGBM overrides:

| Variant | Question it answers |
|---|---|
| `baseline`, `lightgbm` | The reference models from Part 3a |
| `baseline_no_calendar` | Do hour, weekday and month only teach the past? |
| `baseline_no_history` | Does the seller's recent track record help or drift? |
| `promised_days_only` | What does a trivial rule achieve? (the benchmark to beat) |
| `lightgbm_regularized` | Is LightGBM overfitting one period? |
| `lightgbm_decay` | Should recent orders weigh more? |
| `lightgbm_recent` | Is old data hurting? |

**Rolling backtest.** For each month from 2017-09 to 2018-05: train on every order whose
label was already known before the month began (delivery date reconstructed from the promise and
the delay), evaluate on that month, move forward. This shows performance over time instead of one
split. The metric is *lift* (PR-AUC divided by that month's late rate), which is comparable
across months with different late rates; 1.0 means no skill. The test split (from 2018-06) is
never used in experiments.

**Workflow**

1. `make experiment` (or the notebook `02_experiments.ipynb`) runs the variants; every one is an
   MLflow run tagged `stage=experiment`, with validation metrics, per-month backtest metrics
   (as steps), the backtest table and a plot.
2. Pick the variant with the best mean and worst-month backtest lift.
3. `olist-risk train --model <variant>` trains it for real, evaluates it once on the test
   split and registers it as the champion.

**Notebooks** (`notebooks/`) are read-only views on the package: `01_drift_and_errors.ipynb`
(late rate by month, feature drift with PSI, champion lift by month) and `02_experiments.ipynb`
(compare variants, try your own `Variant`). A test enforces that they contain no training code
and no saved outputs.


## What the first champions taught us (and what changed)

The first champion, chosen by validation PR-AUC on a single window (April to May 2018), scored
a ROC-AUC of 0.47 on the test split (June to August): no better than random. Another candidate
reached 0.66 on the same split. Validation said "good", the future said "no". Two changes
follow from that, both standard MLOps practice:

1. **Champion selection uses the rolling backtest.** The champion is the model with the best
   mean lift over nine monthly folds (`champion_metric = backtest_lift_mean`), not the best
   score on one window. A single window is too noisy a judge when the late rate drifts and
   recency weighting can lock a model onto one unusual period. This rule was set after seeing
   those results, so the test split should now be read as a monitoring signal, not as a clean
   estimate: it has been looked at more than once.
2. **A promotion gate protects the registry.** After the test evaluation the champion alias only
   moves if the model also clears floors on the test split (lift at least 1.2 and ROC-AUC at
   least 0.55, configurable). A model that fails is registered with the alias `candidate` and
   the `champion` alias is not touched, so serving never switches to a model without skill. The
   gate result is logged on the run as `test_gate_passed`.

Run names are now prefixed (`train-<variant>`, `exp-<variant>`); the tag `stage` is `train` or
`experiment`, so the two kinds of runs are easy to filter in MLflow.
