# Architecture

How the code will be organised once implementation starts. This is a plan, not a spec:
change it when the datasets or experiments tell us something, and log the change in
[decisions.md](decisions.md).

## 1. Design principles
1. **Every dataset becomes the same thing.** Each public dataset gets its own *preparer* that
   converts it into a common on-disk format plus a **manifest** (one row per sample). Everything
   downstream (splits, loaders, training) only reads manifests. Adding a dataset = writing one preparer.
2. **Labels are mapped explicitly, never implicitly.** Native dataset labels map to our taxonomy
   through a versioned mapping file. Unmapped or ambiguous labels are dropped and reported, not guessed.
3. **Splits are computed once and saved.** Split files are generated from the manifest with a seed,
   grouped by session, then saved and reused. A model never sees a split it wasn't told about.
4. **Backbones are swappable behind one interface.** RadMamba, VMamba and CNN all expose
   "spectrogram in → feature sequence/vector out", so the cascade heads don't care which trunk is used.
5. **Config-driven runs.** A run is fully described by its YAML + seed + git commit. No hard-coded
   hyper-parameters in scripts or notebooks.
6. **Edge cost is a first-class metric.** Params, FLOPs and latency are measured by the same
   tooling for every model, not added at the end.

## 2. Data flow
```
public dataset (raw download)             our IWR6843ISK data (later)       MATLAB synthetic (later)
        │                                           │                               │
        ▼  preparer (1 per dataset)                 ▼                               ▼
data/processed/<dataset>/  +  data/manifests/<dataset>.csv   (common format, native labels kept)
        │
        ▼  label mapping (configs/taxonomy/*.yaml)
manifest rows now carry stage1_label, stage2_label
        │
        ▼  split builder (session-grouped, stratified, seeded)
data/manifests/splits/<dataset>__<split_name>.json
        │
        ▼  Dataset / DataLoader (+ transforms, augmentation on train only)
model (trunk → stage heads) → metrics, confusion matrices, latency
```

## 3. Data contract

### 3.1 Sample format (proposed, confirm once datasets are chosen)
- One **single-channel** time-frequency map per sample: axes **(Doppler, time)**.
  RadMamba's Doppler-aligned segmentation treats each time column as one token, so the Doppler
  axis must be axis 0 (height) and time axis 1 (width). Getting this backwards silently breaks the model.
- Stored as float32 arrays in dB (or linear magnitude, decided per dataset and recorded in the card).
- Many public sets ship **rendered images** (JPG/PNG with colour maps) rather than arrays.
  Colour-mapped RGB is not a physical quantity. Where only images exist, we record that fact and
  decide in the dataset card whether to invert the colour map, use grayscale, or keep RGB.

### 3.2 Manifest columns
| Column | Meaning |
|---|---|
| `sample_id` | Unique, stable id |
| `path` | Relative path under `data/processed/` |
| `dataset` | Source dataset key, e.g. `diat_musat` |
| `native_label` | Label exactly as the dataset gives it |
| `stage1_label` | `drone` / `bird` / `other` / empty if unmapped |
| `stage2_label` | `rotor_1` / `rotor_2` / `rotor_3` / `rotor_4` / `rotor_6` / `bird_reject` / empty |
| `session_id` | Recording/capture the sample came from. **Grouping key for splits** |
| `unit_id` | Physical target (e.g. which quadcopter). For leave-one-drone-out |
| `source` | `measured` / `simulated` |
| `radar` | Carrier/band, e.g. `X-band CW`, `77GHz FMCW`, `IWR6843` |
| `meta` | Free-form JSON: range, aspect angle, RPM, SNR if known |

If a dataset has **no session information**, the preparer must reconstruct a defensible grouping
(e.g. consecutive file indices from one recording) and the dataset card must say how.
If that is impossible, results on that dataset are reported as "frame-level, likely optimistic".

### 3.3 Taxonomy
| Stage 2 class | Stage 1 class | Notes |
|---|---|---|
| `rotor_1` | drone | single rotor (helicopter-style) |
| `rotor_2` | drone | bi-copter |
| `rotor_3` | drone | tri-copter |
| `rotor_4` | drone | quadcopter |
| `rotor_6` | drone | hexacopter |
| `bird_reject` | bird | birds leaking past Stage 1 |
| (not used in Stage 2) | other | vehicles, people, clutter, fixed-wing RC? (open question) |

Open mapping questions (answer in dataset cards, record final answer in decisions.md):
- Fixed-wing RC planes: `drone` in Stage 1 but no Stage 2 class, or `other`?
- DIAT-µSAT "3 short blade / 3 long blade rotor" means one rotor with 3 blades: blade count ≠ rotor count.
- Mixed-target samples (e.g. "mini-helicopter + bionic bird") are multi-target and should be excluded
  from single-target training.

## 4. Package layout (`src/skyvision_ml/`)
| Subpackage | Responsibility |
|---|---|
| `data/` | preparers (1 per dataset), manifest I/O, label mapping, split builder, `Dataset` classes, transforms and augmentation |
| `models/` | `backbones/` (radmamba, vmamba, cnn), `heads/` (stage1, stage2), `cascade.py` (trunk + heads + gating logic) |
| `training/` | training loop, losses (weighted CE, per-stage loss weighting), optimiser/scheduler builders, checkpointing |
| `evaluation/` | per-class metrics, confusion matrices, Stage 1 recall-threshold sweep, cascade end-to-end metrics, cost (params/FLOPs/latency) |
| `export/` | ONNX / TensorRT export and Jetson-side inference checks |
| `utils/` | config loading, seeding, logging, run directory management |

`scripts/` holds thin CLI wrappers around these (`prepare_data`, `make_splits`, `train`,
`evaluate`, `benchmark`, `export`). Notebooks import from the package; they don't redefine logic.

## 5. Model architecture (planned)
- **Trunk:** backbone up to its last encoder block, output = token sequence (B, T, D).
- **Stage 1 head:** pool + small linear head, 3 logits. At inference: `p_drone` vs threshold τ
  picked on validation to hit a target drone recall (e.g. ≥ 0.98). An uncertainty band around τ
  also forwards to Stage 2.
- **Stage 2 head:** deeper branch (extra encoder block(s) + linear), 6 logits incl. `bird_reject`.
- **Training modes to support:** (a) flat single-stage classifier (baseline), (b) joint cascade with
  weighted sum of stage losses, (c) separate trunks per stage (ablation for the shared-trunk risk, D1).
- **Batching:** the cascade accepts N targets per frame; Stage 2 runs only on the forwarded subset.

## 6. Configs
```
configs/
  base/          defaults: data.yaml, train.yaml, eval.yaml
  taxonomy/      label mappings per dataset (versioned)
  models/        radmamba_*.yaml, vmamba_*.yaml, cnn_*.yaml
  experiments/   E###_<slug>.yaml, each composes a base + model + dataset and overrides a few keys
```
Tool choice for config composition (plain YAML + small loader vs. Hydra) is still open, see decisions.md.

## 7. Run outputs (local, git-ignored)
```
runs/<experiment_id>/<timestamp>_seed<k>/
  config.resolved.yaml   exact config used
  git.txt                commit hash + dirty flag
  metrics.jsonl          per-epoch metrics
  eval/                  per-class report, confusion matrices (png + csv), threshold sweep
  cost.json              params, FLOPs, latency (batch 1 and N)
checkpoints/<experiment_id>/...
```
Summary numbers are copied into the experiment card so results survive when `runs/` is cleaned.

## 8. Compute environments
| Where | Used for | Notes |
|---|---|---|
| Windows laptop (no NVIDIA GPU) | editing, unit tests, tiny CPU smoke runs | `mamba-ssm` CUDA kernels won't install here; the official RadMamba code is pure PyTorch so it should still run on CPU |
| Google Colab / Kaggle | training runs | ephemeral: data on Drive/Kaggle datasets, results synced back |
| University GPU (if available) | longer sweeps | TBD |
| Jetson Orin Nano | latency/throughput benchmarks, final deployment | ARM + JetPack; test export early (roadmap M2) |
