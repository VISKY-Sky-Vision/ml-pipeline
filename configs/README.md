# configs

One YAML per experiment. A run is fully described by its config + seed + git commit.

| Folder | Contents |
|---|---|
| `base/` | shared defaults: data, training, evaluation |
| `taxonomy/` | label mapping per dataset (`<dataset_key>.yaml`: native label → stage1/stage2 label) |
| `models/` | backbone + head settings: `radmamba_*.yaml`, `vmamba_*.yaml`, `cnn_*.yaml` |
| `experiments/` | `E###_<slug>.yaml`: composes base + model + dataset, overrides a few keys |

Rules: no absolute paths (use a `data_root` key set per machine), no secrets, and the experiment
config name matches its ID in `experiments/REGISTRY.md`. Composition tool is open decision O2.
