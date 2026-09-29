# tests

pytest. Priorities, in order:
1. **Split leakage**: no `session_id` (or `unit_id` for leave-one-drone-out) in two splits.
2. **Label mapping**: every native label is mapped or explicitly dropped; counts match the dataset card.
3. **Shapes**: every backbone maps (B, 1, Doppler, time) → the expected features, including batch size 1.
4. **Cascade gating**: Stage 2 runs only on forwarded targets; bird_reject maps back to non-drone.

Tests must run on CPU in a few seconds using tiny synthetic inputs, no real data.
