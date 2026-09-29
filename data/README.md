# data (local only, git-ignored)

Nothing in here is committed except this README and `manifests/.gitkeep`.
Where each dataset comes from and how to get it is written in its card in `docs/datasets/`.

```
data/
  raw/<dataset_key>/          downloads, untouched, read-only
  processed/<dataset_key>/    common format produced by the dataset's preparer
  manifests/<dataset_key>.csv one row per sample (schema: docs/architecture.md §3.2)
  manifests/splits/           saved, seeded, session-grouped split files
```

On Colab/Kaggle, point `data_root` in the config at the mounted Drive folder or Kaggle dataset
instead of copying data into the repo.
