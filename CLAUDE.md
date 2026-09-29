# Sky Vision FYP: ml-pipeline (radar micro-Doppler classification)

University of Moratuwa, CSE, final-year project. Supervisor: Dr. Adeesha Wijayasiri.
Full title: *GPU-Accelerated Real-Time Small Multi-Drone Detection and Classification Using Radar in Urban Environments.*
GitHub: `VISKY-Sky-Vision/ml-pipeline`.

## What the system does
Single low-cost FMCW mmWave radar (TI IWR6843ISK + DCA1000EVM raw capture), running on an
NVIDIA Jetson Orin Nano, detects several small drones at once, separates each target's signal,
and classifies each one.

Pipeline: raw ADC → range-Doppler + CFAR → target separation (Range-OMP, MUSIC AoA, range/Doppler
gating, angular subspace projection) → per-target micro-Doppler spectrogram → **two-stage classifier**.

## This repo's scope (ML side, owner: Yugan)
The **classification** part: micro-Doppler spectrogram in, decision out. Signal processing
belongs to other team members in a separate repo. Don't restructure their code without asking.

## Locked-in design decisions (rationale in docs/decisions.md)
- **Two-stage hierarchical cascade on a shared feature trunk.** The trunk runs once per target.
  - Stage 1 gate: trained **3-class (drone / bird / other)**, collapsed to binary at inference,
    threshold **biased toward drone recall**. Uncertain targets go on to Stage 2.
  - Stage 2: rotor count: **single / two / three / four / six rotor + bird reject class**.
- **Primary backbone: RadMamba.** **Baselines: VMamba and a plain CNN**, compared mainly on Stage 2.
- Concurrent targets are **batched** through the classifier.
- **Splits grouped by recording session.** Never random frame-level splits. Leave-one-drone-out where possible.
- MATLAB-simulated micro-Doppler: **augmentation/pre-training only**. Evaluate on measured data only.

## Current phase
**Phase 0, environment prep.** Skeleton + docs only. The team is investigating public datasets
(some not yet in docs/datasets/). **Do not write implementation code until the user asks.**

## Repo layout
- `docs/`: architecture.md, workflow.md, experiment-protocol.md, decisions.md, roadmap.md,
  progress.md, datasets/ (one card per dataset), research/ (reference notes), proposal.md
- `configs/`: experiment YAMLs. `src/skyvision_ml/`: package (data, models, training, evaluation, export).
- `experiments/`: REGISTRY.md + cards/. `scripts/`, `notebooks/`, `tests/`, `third_party/`.
- `data/`, `runs/`, `checkpoints/`: local only, git-ignored.

## Conventions
- Python, PyTorch. Every experiment = config file + seed + experiment card. Per-class metrics, not only accuracy.
- Report latency/params/FLOPs next to accuracy: edge deployment is a core claim.
- Update `docs/decisions.md` when a design decision changes, `docs/progress.md` at the end of a working session.
- Novelty: prior Mamba radar work (Zhang, Tao et al., 2026, *Drones*) does only coarse UAV-vs-bird on an A100.
  Our angle is fine-grained rotor type + hierarchical gating + real-time on a ~$249 edge device.
  Check adjacent non-radar work before calling anything novel.

## Reference docs (read when relevant, not every time)
- docs/research/radmamba-reference-notes.md: what the official RadMamba code actually does
- docs/proposal.md: full proposal (long, search it instead of reading it whole)
