# models
- `backbones/`: radmamba (adapted from official code, see third_party/), vmamba, cnn. Same interface:
  spectrogram (B, 1, Doppler, time) → token features (B, T, D).
- `heads/`: Stage 1 (drone/bird/other), Stage 2 (rotor_1/2/3/4/6 + bird_reject).
- `cascade`: shared trunk + heads + recall-biased gating; runs Stage 2 only on forwarded targets.
