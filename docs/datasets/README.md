# Datasets

One **card** per dataset in this folder (copy [_template.md](_template.md)), named `<key>.md`,
e.g. `diat_musat.md`. The card is the single source of truth for where the data is, how it was
downloaded, how labels map to our taxonomy, and how sessions were reconstructed.
The data itself never goes into git (see [data/README.md](../../data/README.md)).

## Status board
| Key | Dataset | Radar | Content | Intended use | Card | Status |
|---|---|---|---|---|---|---|
| `diat_musat` | DIAT-µSAT | X-band CW | 4,849 micro-Doppler images: RC plane, 3-short-blade rotor, 3-long-blade rotor, quadcopter, bionic bird, mini-heli + bird | First micro-Doppler classifier; Stage 2 proxy; bird class | - | candidate |
| `tsms_drone` | TSMS-Drone | FMCW, CW, RF | Inspire 2, Mavic 2 Pro, Phantom 4 Pro, Matrice T30; 2–30 m; raw + RDMs + Doppler spectra | Raw data → our own spectrograms; signal-processing work | - | candidate |
| `zenodo_77ghz` | Radar Measurements on Drones, Birds and Humans (Zenodo) | 77 GHz FMCW | 6 drone types, birds, humans | Stage 1 (drone / bird / other) | - | candidate |
| `rad_dar` | Real Doppler RAD-DAR | FMCW | ~17k RDMs: drones, cars, people | Stage 1 "other"; RDM baselines (not micro-Doppler) | - | candidate |
| `uas_birds_60ghz` | 60 GHz UAS and Birds | 60 GHz mmWave | drone vs bird | Closest band to IWR6843 (60–64 GHz) | - | candidate |
| `dji_m30_figshare` | DJI Matrice 30 (Figshare) | - | RDMs in .mat + PNG | explored earlier | - | explored |
| _add new ones here_ | | | | | | investigating |

Status values: `investigating` → `candidate` → `selected` / `rejected` (keep rejected rows, with the reason in the card).

## Questions every card must answer
1. Is it **micro-Doppler** (time × Doppler) or something else (RDM, raw ADC, point cloud)?
   Only micro-Doppler (or raw data we can turn into it) feeds the classifier directly.
2. Arrays or rendered images? If images, what colour map / scaling?
3. Is there **session / recording / unit** information? If not, can it be reconstructed?
4. Which native labels map to which taxonomy class? What's dropped and why?
5. Licence and citation.

## Known caveats
- Carrier frequency, bandwidth and representation differ from the IWR6843ISK, so public results
  won't transfer directly. That's why we collect our own data.
- Public sets are mostly single-target. Multi-drone work depends on our own and synthetic data.
- No known public set covers the full 1/2/3/4/6-rotor taxonomy.
