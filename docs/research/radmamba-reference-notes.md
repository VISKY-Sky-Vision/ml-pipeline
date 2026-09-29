# RadMamba: notes on the official code

Read on 2026-09-29, before any adaptation. Purpose: know what we're building on and what to be
skeptical of.

- Paper: Wu et al., *RadMamba: Efficient Human Activity Recognition through Radar-based
  Micro-Doppler-Oriented Mamba State-Space Model*, arXiv [2504.12039](https://arxiv.org/abs/2504.12039),
  later in IEEE ([Xplore](https://ieeexplore.ieee.org/document/11316534/)).
- Code: [github.com/lab-emi/AIRHAR](https://github.com/lab-emi/AIRHAR), **Apache-2.0** (we may vendor
  it with attribution into `third_party/`). Tested by the authors with PyTorch 2.5.1, Ubuntu.

## What it actually is
- **Pure PyTorch.** It does *not* use the `mamba-ssm` CUDA kernels. The selective scan is written
  in plain tensor ops, with a parallel scan (`pscan`) imported from the `zeta` package
  (`zeta.nn.modules.p_scan`) and a sequential fallback loop. Good for CPU dev and Jetson portability;
  unknown speed, and `zeta` is a heavy dependency for one function (plan: replace it with a local scan).
- **Input:** (B, C, H, W) with H = Doppler, W = time. A small CNN stem ("channel confusion") with
  BatchNorm + max-pooling downsamples, then **each time column becomes one token** (patch = full
  Doppler height × 1 time step). That is the "Doppler-aligned segmentation".
- **Encoder:** Vim-style bidirectional blocks (forward + flipped sequence, each through its own SSM,
  gated by SiLU(z)), conv1d token projections, 2-D sin-cos positional embedding, mean-pool + LayerNorm +
  Linear head. The trunk/head boundary we need for the cascade is simply before `output_head`.
- **Tiny settings** in the DIAT config: `d_state = 1`, `dt_rank = 2`, `dim ∈ {8,16,32,64,80}`,
  input 224×224×3, 50 epochs, lr 1e-4, weighted cross-entropy, batch 16. Tiny parameter counts come
  from these choices, so capacity for fine-grained rotor types is a real open question.

## Things to be skeptical about
1. **"DIAT" in their repo is DIAT-µRadHAR (human activities: crawling, boxing, …), not DIAT-µSAT**
   (our drone/bird set). Don't cite their DIAT numbers as drone results.
2. **Their DIAT split is frame-level:** per-class `train_test_split(..., shuffle=False)` 80/20, no
   session grouping. That's a weaker protocol than ours, so expect our numbers to come out lower.
3. **Input is RGB-rendered JPGs**, min-max normalised per image. Colour maps aren't physical; our
   IWR6843ISK spectrograms will be single-channel dB arrays. Plan for `channels=1`.
4. `.squeeze()` after the scan drops the batch dimension when batch size = 1, which is exactly the
   single-target inference case. Needs a fix when adapting.
5. The Jetson latency figures (11.6–21.2 ms, batch 1, Orin Nano) are for HAR models; re-measure ours.

## Decision implications
- Supports D4 (RadMamba primary) on edge-friendliness and code availability, but not yet on
  accuracy for rotor-type discrimination. That's what M3 and M5 test.
- Makes the "Mamba kernels on Jetson" risk smaller for RadMamba specifically; VMamba (SS2D kernels)
  still carries it.
