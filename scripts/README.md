# scripts

Thin command-line entry points around `src/skyvision_ml/` (planned):

| Script | Does |
|---|---|
| `prepare_data.py` | run a dataset preparer → processed files + manifest |
| `make_splits.py` | build and save session-grouped split files |
| `train.py` | train from a config + seed |
| `evaluate.py` | evaluate a checkpoint on a split, write reports |
| `benchmark.py` | params / FLOPs / latency |
| `export.py` | ONNX / TensorRT |

Every script takes `--config` and writes into `runs/<experiment_id>/...`.
