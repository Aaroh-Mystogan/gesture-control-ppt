# Motion model comparison (IPN Hand only, 2026-11-25)

Same protocol for every row: 1.5 s windows, v3 features / raw landmark windows,
5-fold cross-validation grouped by subject (50 subjects, GroupKFold), and
`evaluate_ipn_events.py`: each IPN video replayed frame by frame through
`gating.Gate` with an out-of-fold model (each subject scored by a model that
never saw them). Pose gate OFF (no pose model yet). Opposite-action block ON
except in the first row.

Operating point per row = best mean detection with <= 1 false trigger/min during
non-gesture (D0X) time. "Wrong" = annotated gestures during which a different
action fired. No own recordings were used for anything here.

| Setting | CV macro F1 | thr / confirm | Detected | sw_L | sw_R | z_in | z_out | Wrong | FP/min non-gesture | FP/min other gestures |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.5s RF (baseline, no block) | 0.711 | 0.5 / 0.10 | **75.8%** | 80% | 69% | 78% | 76% | 17.5% | 0.79 | 2.04 |
| + opposite block | 0.711 | 0.5 / 0.10 | **74.8%** | 80% | 68% | 78% | 73% | 16.9% | 0.76 | 2.02 |
| + mirror aug (RF) | 0.712 | 0.3 / 0.25 | **76.1%** | 83% | 70% | 78% | 72% | 19.4% | 0.88 | 2.13 |
| HistGradientBoosting | 0.683 | 0.7 / 0.00 | **80.8%** | 82% | 80% | 80% | 80% | 24.2% | 0.94 | 1.42 |
| LightGBM | 0.694 | 0.6 / 0.00 | **82.0%** | 85% | 81% | 80% | 82% | 24.1% | 0.86 | 1.33 |
| Ensemble RF+MLP+LGBM | 0.716 | 0.6 / 0.00 | **81.4%** | 86% | 81% | 78% | 80% | 20.4% | 0.68 | 1.10 |
| 1D CNN (sequence) | 0.813 | 0.6 / 0.10 | **87.6%** | 91% | 86% | 87% | 87% | 12.8% | 0.76 | 0.76 |

CNN seed check: CV macro F1 0.813 (seed 0), 0.828 (seed 1), 0.822 (final run, seed 0;
GPU training is not bit-exact). MLP + mirror: CV 0.696 (no event run).

## 1D CNN at stricter false-trigger limits (same sweep)

| Max FP/min non-gesture | thr / confirm | Detected | Wrong | FP/min non-gesture | FP/min other gestures |
|---|---|---|---|---|---|
| 1.0 (chosen rule) | 0.6 / 0.10 | 87.6% | 12.8% | 0.76 | 0.76 |
| 0.5 | 0.7 / 0.10 | 87.0% | 10.0% | 0.45 | 0.45 |
| 0.25 | 0.8 / 0.15 | 81.1% | 5.1% | 0.23 | 0.25 |
| 0.1 (proposal target) | 0.9 / 0.15 | 73.5% | 2.5% | 0.09 | 0.11 |

RF at the 0.1 limit: 49.5% detected. IPN non-gesture segments are not natural
speech, so the proposal's headline metric still has to be measured on our recordings.
