# Experiment protocol

Rules every reported number must follow. If a result breaks one, it goes in the card with a
warning and does not go in the thesis tables.

## Splits
- **Group by recording session.** All samples from one capture stay on one side of the split.
- Stratify by class as far as grouping allows (stratified group k-fold or a stratified group holdout).
- Default: train / val / test = 70 / 15 / 15 by *groups*, fixed seed, saved to a split file.
- **Test set is touched once per experiment**, after model and threshold selection on val.
- Leave-one-drone-out (by `unit_id`) is reported wherever a class has ≥ 2 physical units.
- Datasets with no recoverable session info: report as "frame-level split, likely optimistic",
  never side by side with grouped results without that label.

## Seeds and repeats
- Anything we report: **≥ 3 seeds**, report mean ± std. Single-seed runs are for debugging only.
- The seed controls model init, data order and augmentation, **not** the split (split seed is separate
  and fixed per dataset), so seed variance measures training noise only.

## Metrics (always logged)
| Metric | Why |
|---|---|
| Per-class precision / recall / F1, macro-F1 | classes are imbalanced; accuracy hides failures |
| Confusion matrix (counts + row-normalised) | shows *which* rotor types get confused |
| **Stage 1 drone recall** at the chosen threshold, plus the full threshold sweep | the gate's core requirement |
| Stage 1 forward rate (fraction sent to Stage 2) | the compute-saving claim depends on this |
| End-to-end cascade accuracy / macro-F1 | what the system actually delivers |
| Params, FLOPs, latency (batch 1 and batch N), peak memory | edge claim |

Latency: report hardware, precision (FP32/FP16), batch size, warm-up count, and p50/p95 over ≥ 200 runs.

## Baselines vs. contributions
Keep them in separate tables.
- **Baselines (reproductions):** CNN, VMamba, RadMamba flat classifier.
- **Our contributions:** cascade design, shared trunk, bird reject class, rotor-count taxonomy,
  edge deployment. Each contribution needs an ablation that removes it.

## Planned ablations (from the proposal)
1. Shared trunk vs. separate Stage 2 network (risk D1).
2. Cascade vs. flat classifier.
3. Stage 1 with vs. without explicit bird class.
4. RadMamba vs. VMamba vs. CNN at matched parameter budget (mainly Stage 2).
5. With vs. without synthetic pre-training (once simulation exists).

## Cross-dataset caution
Public datasets differ in carrier frequency, bandwidth, waveform and representation. Numbers from
different datasets are not comparable, and none of them predicts IWR6843ISK performance.
