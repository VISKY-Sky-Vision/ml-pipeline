# Design Decision Log

Format: decision / why / status. Add new entries at the top.

## Open decisions (settle during M0)
| # | Question | Options | Leaning |
|---|---|---|---|
| O1 | Experiment tracking | local files only / TensorBoard / Weights & Biases (free academic, shared team dashboard, works from Colab/Kaggle) / MLflow | Local files always (source of truth) + W&B as optional mirror. Needs team agreement since everyone would need accounts. |
| O2 | Config composition | plain YAML + small loader with `base:` inheritance / Hydra | Plain YAML: fewer moving parts, Hydra is overkill until we run large sweeps. |
| O3 | Environment pinning | `requirements.txt` (pip, matches Colab/Kaggle) / conda `environment.yml` | pip `requirements.txt`, pin exact versions once M1 code runs. Jetson gets its own file (JetPack wheels). |
| O4 | Repo visibility | private / public | Private until results are published or the supervisor says otherwise (unpublished research, proposal text in docs/). |
| O5 | Taxonomy edge cases | fixed-wing RC plane → `drone` w/o Stage 2 class, or `other`; blade count vs rotor count in DIAT-µSAT | Decide per dataset card, then record here. |

## D8: Build on official RadMamba code, don't reimplement (Proposed, 2026-09-29)
- **Why:** official code exists ([lab-emi/AIRHAR](https://github.com/lab-emi/AIRHAR), Apache-2.0) and is
  pure PyTorch. Reimplementing risks subtle differences that make our baseline numbers indefensible.
- **Caveats:** needs fixes (batch-1 squeeze, `zeta` dependency, RGB 224×224 assumption). Details in
  research/radmamba-reference-notes.md.

## D1: Two-stage hierarchical cascade with shared trunk (Accepted)
- **Why:** Most urban detections aren't drones. A cheap always-on gate keeps average compute low,
  and the heavier Stage 2 runs only on suspected drones. With a shared trunk the raw signature
  is processed once.
- **Risk to defend:** a shared trunk couples the two stages. Validate that Stage 2 accuracy doesn't
  suffer compared with a separately trained Stage 2 (ablation).

## D2: Stage 1 trained 3-class (drone/bird/other), binary at inference, recall-biased (Accepted)
- **Why:** birds are the most drone-like non-drone target (periodic wing-flap vs rotor modulation).
  An explicit bird class gives a sharper decision boundary. Missing a drone costs more than
  forwarding a doubtful target.

## D3: Stage 2 rotor-count taxonomy + bird reject class (Accepted)
- Classes: single / two / three / four / six rotor + bird/not-a-drone.
- **Why rotor count, not brand:** the radar observes blade count/rotation rate, not the model name.
  The reject class catches birds that leak through the recall-biased gate.
- Classes with no physical unit and no credible simulation may be dropped.

## D4: RadMamba primary; VMamba + CNN baselines (Accepted, open to evidence)
- **Why:** linear-time SSM, Doppler-aligned segmentation, ~thousands of params (edge-friendly).
- Baselines are compared mainly on Stage 2, where fine-grained differences matter most.

## D5: Session-grouped splits (Accepted)
- Consecutive frames are highly correlated, so random splits leak and inflate accuracy.

## D6: Simulation for augmentation/pre-training only (Accepted)
- MATLAB rotor-blade backscatter models matched to IWR6843ISK waveform params.
  Evaluation uses measured data only.

## D7: Deployment target: Jetson Orin Nano (Accepted)
