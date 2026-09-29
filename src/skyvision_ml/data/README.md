# data
Dataset preparers (one per public dataset → common format + manifest), manifest I/O, label mapping
to our taxonomy, session-grouped split builder, `Dataset` classes, transforms and augmentation
(time shift, additive noise at varied SNR, amplitude scaling; train split only).
First milestone (M1). Must ship with a leakage test: no `session_id` appears in two splits.
