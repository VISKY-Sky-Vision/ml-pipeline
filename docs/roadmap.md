# Roadmap (ML side, owner: Yugan)

Goal: RadMamba-based two-stage classifier for per-target micro-Doppler spectrograms, running in
real time on a Jetson Orin Nano. Milestones are in order; each ends with something measurable.

| # | Milestone | Done when |
|---|---|---|
| **M0** | **Environment prep** (current) | repo, docs, workflow, templates on GitHub; datasets investigated and cards written; open decisions (O1–O4) settled |
| M1 | Data layer | preparer for the first chosen dataset → manifest → label mapping → session-grouped split file; leakage test passes |
| M2 | CNN flat baseline + deployability probe | small CNN trains end to end, per-class report produced; RadMamba forward pass exported to ONNX (or failure documented) |
| M3 | RadMamba flat classifier | official code adapted (see research/radmamba-reference-notes.md), reproduces sensible numbers on our split, ≥ 3 seeds |
| M4 | Two-stage cascade | shared trunk + Stage 1 (3-class) + Stage 2 (rotor + bird reject); recall-biased τ chosen on val; cascade metrics |
| M5 | Baselines & ablations | VMamba + CNN on Stage 2; the ablations listed in experiment-protocol.md |
| M6 | Edge | params / FLOPs / latency (batch 1 and N) on desktop GPU, then Jetson Orin Nano; FP16 (INT8 if export allows) |
| M7 | Own data | IWR6843ISK data in; sim-augmented pre-training; leave-one-drone-out evaluation |

## M0 checklist
- [x] Repo created, folder architecture, docs, templates
- [ ] Each candidate dataset has a card in `docs/datasets/` (team is investigating, incl. datasets not yet listed)
- [ ] Decide first training dataset(s) and the label mapping for each
- [ ] Settle open decisions O1–O4 in decisions.md (tracking tool, config tool, env pinning, repo visibility)
- [ ] Confirm compute: Colab/Kaggle quotas, any university GPU access
- [ ] Protect `main` on GitHub, add teammates as collaborators

## Known risks (check early, not at the end)
- **Mamba on Jetson.** `mamba-ssm` needs custom CUDA kernels that don't export cleanly to ONNX/TensorRT.
  The official RadMamba code uses a pure-PyTorch scan instead, which helps portability but may be slow;
  measure in M2.
- **Taxonomy coverage.** No known public set covers 1/2/3/4/6 rotors. Map labels explicitly and
  document gaps per dataset.
- **Missing session info** in public sets makes grouped splits hard (see experiment-protocol.md).
- **Domain gap.** Public sets use other bands/waveforms; their numbers won't transfer to IWR6843ISK.
- **Shared-trunk coupling.** Validate with ablation 1 in M5.
