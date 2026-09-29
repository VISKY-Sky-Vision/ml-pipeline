# <Dataset name> (`<key>`)

- **Investigated by:** <name>, <date>
- **Status:** investigating / candidate / selected / rejected (reason)
- **Link:** <url>  |  **Paper / citation:** <bibtex key or reference>
- **Licence:** <licence, and whether redistribution is allowed>

## Sensor
| Field | Value |
|---|---|
| Radar type | CW / FMCW / pulsed |
| Carrier / band | |
| Bandwidth, chirp params | |
| PRF / frame rate | |
| Environment | anechoic / outdoor / urban / lab |

## Content
| Field | Value |
|---|---|
| Representation | micro-Doppler spectrogram / RDM / raw ADC / point cloud / other |
| Storage | arrays (.mat/.npy/.h5) or images (.png/.jpg, colour map?) |
| Sample shape | e.g. 224 × 224 × 3; which axis is Doppler, which is time |
| Time window per sample | seconds |
| Number of samples | total, and per class |
| Sessions / recordings | available? how many? how identified? |
| Physical units per class | |
| Single- or multi-target | |

## Label mapping to our taxonomy
| Native label | # samples | stage1_label | stage2_label | Notes |
|---|---|---|---|---|
| | | drone / bird / other / (drop) | rotor_1..6 / bird_reject / (none) | |

## Split plan
How samples are grouped (session / unit / reconstructed from file order), and what we can
honestly claim from this dataset. Say "frame-level only, optimistic" if that's the truth.

## Download & preparation
Exact steps to get the raw files into `data/raw/<key>/` (no credentials in this file).

## Verdict
What this dataset is good for, what it can't tell us, and whether we use it.
