# Reading list (ML side)

Papers already collected in the local FYP folder (`Research and Development/`), grouped by what
they're for. PDFs are not committed (copyright + size). Keep one line on *why it matters to us*.

## Backbones: state-space models
| Paper | Relevance |
|---|---|
| Gu & Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces* | foundation of the SSM backbone |
| Dao & Gu, *Transformers are SSMs* (Mamba-2) | faster SSD layer; possible trunk upgrade |
| Zhu et al., *Vision Mamba* (Vim) | bidirectional blocks that RadMamba's encoder is based on |
| Liu et al., *VMamba: Visual State Space Model* | baseline (SS2D); CUDA-kernel export risk |
| Wu et al., *RadMamba* | primary backbone, see radmamba-reference-notes.md |
| docs/research/mamba-deep-research-report.md | our own survey of Mamba for radar |

## Radar micro-Doppler / UAV classification
| Paper | Relevance |
|---|---|
| *Vision Transformer for Classification of UAV and Helicopters Using Micro-Doppler Spectrograms in Surveillance Radar* | transformer baseline on micro-Doppler |
| *SignalFormer: Hybrid Transformer for Automatic Drone ...* | hybrid architecture comparison |
| *Micro-Doppler Signature-Based Detection, Classification, and Localization of Small UAV With LSTM* | sequence-model baseline |
| *Efficient Protocol to Use FMCW Radar and CNN to Distinguish Micro-Doppler Signatures of Multiple Drones and Birds* | multi-drone + bird, CNN protocol |
| *Detection-Guided Attention for Selective Target Classification Using Radar Micro-Doppler Spectrograms* | attention for target selection |
| Upadhyay et al., *Intelligent System for Real-time Detection and Classification of Aerial Targets using CNN* | DIAT-µSAT-style CW spectrograms |
| *Classification of Radar Targets with Micro-Motion Based on RCS Sequences Encoding and CNN* | alternative feature |
| *Comparative Analysis of RCS-Based UAV Classification Techniques* | RCS features |
| *Review of Recent Trends in Sensing Methodologies and AI Techniques for Non-Cooperative Aerial Target Recognition* | survey |

## Range-Doppler / point cloud (context, not our input)
| Paper | Relevance |
|---|---|
| Roldán et al., *DopplerNet* | RDM classification, RAD-DAR dataset |
| Han et al., *CNN-Based Drone Detection ... Overlaid FMCW Range–Doppler Images* | RDM stacking |
| *Drones and Helicopters Classification Using Point Clouds Features from Radar* | point cloud features |
| *Detection and Classification of Multirotor Drones in Radar Sensor Networks* | multi-sensor |

## HRRP / attention (adjacent)
| Paper | Relevance |
|---|---|
| *Ship HRRP Target Recognition against Decoy Jamming based on CNN-BiLSTM-SE* | SE attention + BiLSTM |
| *An Interpretable Target-Aware Vision Transformer for Polarimetric HRRP Target Recognition* | interpretability ideas |
| *C-R-tree-based air target classification using kinematics* | classical baseline idea |

## To add
- Zhang, Tao et al., 2026, *Drones*: Mamba UAV-vs-bird on A100 (the prior work our novelty claim is measured against).
- Datasets' own papers once cards are written.
