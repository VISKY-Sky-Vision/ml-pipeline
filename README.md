# ml-pipeline: Sky Vision classification

ML side of **Sky Vision**, University of Moratuwa CSE final-year project:
*GPU-Accelerated Real-Time Small Multi-Drone Detection and Classification Using Radar in Urban Environments*
(supervisor: Dr. Adeesha Wijayasiri).

This repo takes a **per-target micro-Doppler spectrogram** and returns a decision:
non-drone, or drone type by rotor count. Signal processing (raw ADC → CFAR → target
separation → spectrogram) lives in the team's signal-processing repo, not here.

```
spectrogram (1 per isolated target, batched)
      │
      ▼
 shared trunk (RadMamba) ── runs once per target
      │
      ├─► Stage 1 head: drone / bird / other  → collapsed to binary, recall-biased threshold
      │        non-drone (confident) ──► exit
      │        drone or uncertain    ──┐
      │                                ▼
      └──────────────────────► Stage 2 head: 1 / 2 / 3 / 4 / 6 rotor + bird-reject
```

## Status
**Phase 0: environment prep.** Folder architecture, docs and workflow are set up.
No implementation code yet: the team is still investigating public datasets, and the
data layer depends on what we pick. See [docs/progress.md](docs/progress.md).

## Where things are
| Path | What goes there |
|---|---|
| [docs/](docs/) | Design decisions, architecture, experiment protocol, dataset cards, research notes |
| [configs/](configs/) | One YAML per experiment (plus shared base configs) |
| [src/skyvision_ml/](src/skyvision_ml/) | The Python package: data, models, training, evaluation, export |
| [experiments/](experiments/) | Experiment registry and one card per experiment (the lab notebook) |
| [notebooks/](notebooks/) | Exploration and Colab/Kaggle launchers. Logic belongs in `src/` |
| [scripts/](scripts/) | CLI entry points: prepare data, train, evaluate, benchmark, export |
| [tests/](tests/) | Unit tests, especially for split leakage and label mapping |
| [third_party/](third_party/) | Vendored external code with its licence (e.g. RadMamba) |
| `data/`, `runs/`, `checkpoints/` | Local only, git-ignored. See [data/README.md](data/README.md) |

Start with [docs/architecture.md](docs/architecture.md) and [docs/workflow.md](docs/workflow.md).

## Team
Kavinda L.G.L., Jayawardhana W.S.S., Ekanayaka D.M.Y.N.B., Gunasekara T.I.U. (ML owner), Vithursanaa N.
