# Mamba State-Space Models for Real-Time Radar Range–Doppler Drone Detection

## Executive summary

Mamba is a family of selective state-space models designed to obtain long-range sequence modeling with **linear complexity in sequence length**, recurrent constant-step inference, and hardware-aware parallel training. Unlike a conventional linear state-space model, Mamba makes the discretization step and input/output projections depend on the current input. This allows the model to selectively retain or suppress information while avoiding the quadratic token-to-token interaction of self-attention. The original Mamba architecture introduced a fused selective-scan algorithm that minimizes high-bandwidth-memory traffic; Mamba-2 subsequently reformulated state-space models through structured state-space duality and reported a two-to-eightfold speed improvement in its core layer relative to Mamba-1. citeturn3view0turn10view2turn3view1

For radar range–Doppler processing, the most appropriate interpretation is not to use a language-model Mamba unchanged, but to treat range–Doppler cells, patches, rows, columns, chirps, or temporal frames as structured sequences. Bidirectional Vision Mamba, VMamba’s four-directional two-dimensional selective scan, axial range/Doppler scans, and hybrid convolution–Mamba architectures are more suitable than a single causal raster scan because radar maps are noncausal spatial fields with strongly anisotropic range and velocity axes. Vim introduced bidirectional patch-sequence processing; VMamba introduced four two-dimensional scan routes; and MambaVision combined Mamba and attention stages to restore some explicitly symmetric spatial interaction. citeturn11search0turn11search1turn11search2turn13view1turn13view2turn13view3

The direct evidence base remains **promising but immature**. The clearest range–Doppler-specific Mamba study found in this survey is the 2025 *RD Mamba* preprint, which combines an SS2D block with dual-axis fusion and triplet attention for radar spectrum object detection. However, its accessible metadata is insufficient for fully independent verification of all dataset, training, and runtime claims. *RadMamba* processes micro-Doppler time–frequency maps rather than conventional two-dimensional range–Doppler detection maps; it reports 6.7–71.4 thousand parameters, 1.0–145.6 million FLOPs, 89.3–99.8% classification accuracy, and 11.6–21.2 ms batch-one latency on a Jetson Orin Nano. *SSMRadNet*, accepted at WACV 2026, works one stage earlier on raw FMCW ADC samples and reports 0.31 million parameters, 1.67 GMAC, 14.2 ms on a mobile RTX 4060, 0.79 free-space mIoU, and 0.83 detection mAP on RADIal. These results demonstrate that selective state-space processing can be efficient on radar data, but they do not yet establish that Mamba universally outperforms well-designed CNNs on drone range–Doppler detection. citeturn20search6turn20search4turn5view5turn2search0turn5view2

A practical first system should therefore be a **small hybrid detector**, not a pure or very deep Mamba network. A recommended design is a convolutional stem followed by four hierarchical stages of bidirectional axial or SS2D Mamba blocks, a lightweight feature pyramid, and anchor-free heatmap and range–velocity regression heads. A short temporal Mamba head over four to eight consecutive frames can model rotor intermittency and motion continuity. A target envelope of roughly **two to eight million parameters and three to twelve GFLOPs per range–Doppler frame** is realistic. Such a model should fit in approximately 4–16 MB of FP16 weights or 2–8 MB of INT8 weights, with deployment activation memory generally below a few hundred megabytes at batch one if fused scans and fixed input sizes are used.

The safest production route is **PyTorch with the official fused CUDA selective-scan implementation, FP16/BF16 autocasting, `torch.compile`, CUDA Graph capture, static shapes, pinned buffers, and asynchronous CUDA streams**. ONNX Runtime is viable only when selective scan is represented by supported operators or a custom operator. TensorRT deployment is likely to require an `IPluginV3` implementation for selective scan—or a radar-specific Mamba block redesigned around supported matrix operations—because TensorRT requires full operator coverage or custom plugins. I/O binding and preallocated device tensors are essential to prevent host/device transfers from dominating batch-one inference. citeturn16view3turn23search2turn23search6turn15search12turn15search6turn23search15

Measured radar results suggest that sub-20-ms neural inference is feasible on an Orin Nano and approximately 10–15 ms is feasible for a raw-ADC SSM detector on an RTX 4060 mobile. For a fixed-shape, map-based model in the proposed size range, a defensible engineering target is approximately **8–20 ms on Jetson Orin Nano, 3–10 ms on Jetson AGX Orin, 2–8 ms on RTX A2000, 1–5 ms on RTX A4000/RTX 4060-class hardware, and 0.6–3 ms on an RTX 4090 or RTX A5000-class GPU**, excluding radar coherent-processing-interval acquisition. These are projections, not published model benchmarks; they must be replaced by p50, p95, and p99 measurements on the actual radar pipeline.

The decisive experiments are matched-compute comparisons against CNN, CNN–GRU, lightweight ViT, YOLO, and CFAR-plus-classifier baselines; range-only versus Doppler-only versus four-directional scans; single-frame versus temporal processing; magnitude-only versus complex-valued channels; cross-radar and cross-site validation; and FP16/INT8 deployment measurements including FFT, transfer, decoding, tracking, and power consumption. The central research question is not merely whether Mamba reaches a high validation accuracy, but whether its selective state dynamics improve **probability of detection at a controlled false-alarm rate, cross-domain robustness, and end-to-end latency** relative to simpler convolutional systems.

## Mamba foundations, mathematics, and architecture variants

The classical continuous-time state-space model maps an input \(x(t)\) through a latent state \(h(t)\):

\[
\frac{d h(t)}{dt}=A h(t)+B x(t),
\qquad
y(t)=C h(t)+D x(t).
\]

For a zero-order-hold discretization with sampling interval \(\Delta\),

\[
\bar A=\exp(\Delta A),
\]

\[
\bar B=(\Delta A)^{-1}
\left[\exp(\Delta A)-I\right]\Delta B,
\]

giving the recurrent discrete-time model

\[
h_t=\bar A h_{t-1}+\bar B x_t,
\qquad
y_t=C h_t+D x_t.
\]

When \(A,B,C,\Delta\) are time invariant, the recurrence can also be expressed as a one-dimensional convolution with a structured kernel. The original Mamba paper starts from this state-space formulation but removes the time-invariance restriction that makes earlier SSMs unable to perform content-dependent selection. citeturn10view0turn3view0

Mamba makes selected parameters input-dependent:

\[
B_t=s_B(x_t),\qquad
C_t=s_C(x_t),
\]

\[
\Delta_t=\operatorname{softplus}
\left(\theta_\Delta+s_\Delta(x_t)\right),
\]

\[
\bar A_t=\exp(\Delta_t A),
\]

\[
\bar B_t=(\Delta_t A)^{-1}
\left[\exp(\Delta_t A)-I\right]\Delta_t B_t.
\]

The resulting selective recurrence is

\[
h_t=\bar A_t h_{t-1}+\bar B_t x_t,
\qquad
y_t=C_t h_t+D x_t.
\]

For a canonical tensor \(X\in\mathbb{R}^{B\times L\times D}\), the original formulation uses a shared structured \(A\in\mathbb{R}^{D\times N}\), input-conditioned \(B,C\), and a per-token/per-channel discretization interval. Conceptually, a large \(\Delta_t\) causes the state to change rapidly and forget prior information, whereas a small \(\Delta_t\) allows longer retention. The recurrence remains linear in \(L\), although the input-dependent parameters prevent use of a fixed global convolution kernel. citeturn10view2turn10view3turn10view4

A simplified Mamba block can be written as

\[
[U,Z]=XW_{\mathrm{in}},
\]

\[
\tilde U=\operatorname{SiLU}
\left(\operatorname{DWConv1D}(U)\right),
\]

\[
S=\operatorname{SelectiveSSM}(\tilde U),
\]

\[
Y=W_{\mathrm{out}}
\left(S\odot \operatorname{SiLU}(Z)\right),
\]

followed by normalization and a residual connection. The depthwise convolution supplies local context, the selective SSM supplies long-range context, and the \(Z\) branch gates the output. The official implementation exposes an input and output shape of \([B,L,D]\) and estimates approximately \(3\,eD^2\) parameters per Mamba-1 or Mamba-2 block, where \(e\) is the expansion ratio. Its reference defaults are \(N=16\), convolution width 4, and expansion 2 for Mamba-1; Mamba-2 commonly uses state sizes 64 or 128 with the same convolution width and expansion. citeturn16view3

The selective recurrence can be parallelized with an associative scan. The hardware-aware implementation fuses parameter generation, discretization, scan, gating, and related operations where possible; it recomputes selected intermediate values during backpropagation instead of materializing an expanded \(B\times L\times D\times N\) tensor in GPU high-bandwidth memory. The original paper reports up to approximately threefold selective-scan speed improvement on an A100 under its tested conditions and emphasizes linear scaling and constant-step recurrent inference. citeturn3view0

Mamba-2 establishes a duality between structured state-space models and semiseparable matrices. For a selective SSM, the sequence transformation can be represented by a lower-triangular matrix \(M\):

\[
y_i=\sum_{j\leq i}M_{ij}x_j,
\]

\[
M_{ij}
=
C_i^\top
\left(
\prod_{k=j+1}^{i}\bar A_k
\right)
\bar B_j,\qquad i\geq j.
\]

This interpretation permits chunked matrix-multiplication algorithms that exploit modern GPUs more effectively while retaining recurrent processing between chunks. Mamba-2’s SSD core was reported to be two to eight times faster than Mamba-1’s core layer in the authors’ experiments. citeturn3view1turn16view4

The official repository also includes a 2026 Mamba-3 implementation with a multi-input/multi-output state-space mode, state size 128, head dimension 64, low-rank MIMO controls, and chunked execution. Mamba-3 is sufficiently recent that it should be treated as an experimental research option rather than the initial radar deployment baseline. citeturn16view3

| Variant | Main mechanism | Native input/output | Relevance to range–Doppler maps |
|---|---|---|---|
| Mamba-1 | Input-dependent \(\Delta,B,C\), gated selective scan | \([B,L,D]\rightarrow[B,L,D]\) | Strong reference baseline; requires an explicit map-to-sequence ordering. citeturn3view0turn16view3 |
| Mamba-2 | Structured state-space duality and efficient chunk algorithms | \([B,L,D]\rightarrow[B,L,D]\) | Preferable where long token sequences or temporal/chirp streams make Mamba-1 kernel overhead significant. citeturn3view1turn16view4 |
| Vim | Bidirectional Mamba over image patch tokens with positional information | Image \([B,C,H,W]\) to class/features | Better than a causal scan for noncausal radar images; available in 7M, 26M, and 98M parameter families. citeturn13view1 |
| VMamba | Two-dimensional selective scan over four traversal directions | Image to hierarchical feature maps | Particularly relevant because it reduces directional bias in range–Doppler maps and supports detection/segmentation backbones. citeturn13view2 |
| MambaVision | Hybrid Mamba and Transformer hierarchy | Image to hierarchical features | Useful accuracy baseline, but its official code and weights carry noncommercial restrictions. citeturn13view3 |
| RadMamba | Doppler-aligned segmentation, convolutional projection, bidirectional SSM | Micro-Doppler image \([B,C,H,W]\) to class logits/features | Demonstrates compact radar-specific Mamba design, although its task is activity recognition rather than range–Doppler object detection. citeturn5view3turn20search4 |
| RD Mamba | Dual-axis fusion, SS2D, and triplet attention | Range–Doppler spectrum to detections | Most directly aligned published preprint found, but accessible evidence and reproducibility artifacts remain limited. citeturn20search6 |
| SSMRadNet | Sample-wise and chirp-wise SSM hierarchy | Raw ADC cube to segmentation/detection | Shows that selective SSMs can replace or precede FFT-domain processing and remain ultra-lightweight. citeturn20search10turn5view0 |

For a two-dimensional map \(X\in\mathbb{R}^{B\times C\times R\times V}\), three tokenization choices are especially relevant. Patch tokenization produces \(L=(R/p_r)(V/p_v)\) tokens. Axial processing applies one sequence model along velocity for each range row and another along range for each velocity column. SS2D flattens the map in several directions and fuses the results. Axial or four-directional processing is normally preferable because a single row-major sequence makes adjacent range rows artificially contiguous at line boundaries while separating some physically adjacent cells.

The inputs need not be limited to one log-magnitude channel. Useful formats include

\[
X=[\,\log(|Z|+\epsilon)\,],
\]

\[
X=[\,\Re Z,\Im Z\,],
\]

\[
X=[\,\log(|Z|+\epsilon),\sin\angle Z,\cos\angle Z\,],
\]

or a temporal tensor

\[
X\in\mathbb{R}^{B\times T\times C\times R\times V}.
\]

Complex-valued information can be represented with real channels because the standard Mamba kernels operate on real-valued tensors. Phase channels require stable inter-chirp and inter-frame calibration; otherwise they can amplify hardware-dependent domain shift.

For detection, a Mamba backbone should not output a single class vector. It should produce hierarchical feature maps or a token grid that is reshaped into spatial dimensions. A dense anchor-free head can output

\[
\hat Y_{\mathrm{obj}}\in[0,1]^{B\times K\times R'\times V'},
\]

\[
\hat Y_{\mathrm{box}}
\in\mathbb{R}^{B\times 4\times R'\times V'},
\]

\[
\hat Y_{\mathrm{cls}}
\in[0,1]^{B\times C_{\mathrm{target}}\times R'\times V'},
\]

where the regression terms encode range center, Doppler center, range extent, and Doppler extent. Optional heads can estimate physical range, radial velocity, drone type, rotor class, or free-space/clutter segmentation.

## Radar evidence, datasets, and comparative literature

The current literature separates into four related but non-equivalent categories: Mamba applied directly to range–Doppler spectra; Mamba applied to micro-Doppler spectrograms; state-space processing of raw radar ADC/chirp sequences; and Mamba applied to radar point clouds or radar semantic maps. This distinction is important because high accuracy on human micro-Doppler classification does not automatically imply high probability of detection for small drones embedded in clutter.

| Study | Status and task | Input and datasets | Reported results and metrics | Main comparisons | Reproducibility |
|---|---|---|---|---|---|
| **RD Mamba** | Research Square preprint, 2025; radar range–Doppler spectrum object detection | R–D spectra; introduces a dynamic spatiotemporal module with dual-axis fusion, SS2D, and triplet attention | The accessible abstract reports improved lightweight detection in noisy, multitarget conditions, but complete benchmark tables could not be independently verified from the accessible record | CNN/detector-style alternatives are discussed in the manuscript metadata | No independently verified official repository was located in this survey. citeturn20search0turn20search6 |
| **RadMamba** | Preprint, revised 2025; radar human-activity classification | DIAT, CI4R, and UoG20 micro-Doppler datasets | 99.8%, 91.2%, and 89.3% accuracy; 21.7k/71.4k/6.7k parameters; 21.2/15.1/11.6 ms on Jetson Orin Nano | ResNet6, Bi-LSTM, CNN-LSTM, CNN-BiGRU, FML-ViT, LW-ViT, ActivityMamba | Official AIRHAR repository, Apache-2.0. citeturn5view3turn5view5turn13view0 |
| **SSMRadNet** | WACV 2026; raw-ADC free-space segmentation and object detection | RADIal and RaDICaL | On RADIal: 0.31M parameters, 1.67 GMAC, 14.2 ms on RTX 4060 mobile, 0.79 mIoU, 0.83 mAP, 0.71 mAR, 0.77 F1. On RaDICaL: 0.566M parameters, 0.108 GMAC, 0.996 Dice, 0.086 Chamfer distance | FFT-RadNet, FourierNet variants, TFFT-RADNet, chirp-wise GRU/attention/SSM models, U-Net | Peer-reviewed paper available; no official training repository was located in the searches performed. citeturn2search0turn5view1turn5view2 |
| **Radar-Mamba** | ACM Multimedia 2025; 4D millimeter-wave point-cloud enhancement | Sparse radar point clouds, Doppler fusion, LiDAR-supervised enhancement | Reported as a lightweight enhancement method; not a range–Doppler detector and therefore only adjacent evidence | Point-cloud enhancement and multimodal baselines | No confirmed official public repository located. citeturn20search14 |
| **Dual-band UAV/bird Mamba** | *Drones*, 2026; UAV versus bird classification | L- and K-band micro-Doppler branches with Mamba backbones and late fusion | 97.5% reported classification accuracy; uses cross-branch consistency/mutual-learning objectives | VGG16, ResNet50, and other classification backbones | No confirmed official code or public dataset located; generalization should be verified independently. citeturn7search3turn9search1turn9search20 |
| **MARSS** | CVPR 2026; radar semantic segmentation | Radar semantic representation rather than drone-specific R–D detection | Supplementary material reports approximately 33 FPS in its evaluated setting | Radar segmentation baselines | Recent adjacent evidence; task, input, and hardware differ from the proposed drone system. citeturn2search5turn2search17 |
| **Han et al. range–Doppler CNN** | *Sensors*, 2024; drone detection/classification | Chronologically overlaid 24-GHz FMCW R–D images; three DJI drone sizes, approximately 2–12 m | Overlaying multiple maps improved detection at longer range relative to single-map processing; evaluated with AlexNet, SqueezeNet, and GoogLeNet | Transfer-learned CNNs and conventional single-map processing | Article is CC BY; the experimental radar dataset was not presented as a broadly reusable benchmark. citeturn17search1turn19search2turn19search5turn19search6 |

RadMamba’s three datasets have materially different regimes. DIAT contains six noncontinuous activities recorded with a 10-GHz continuous-wave radar; CI4R contains eleven activities recorded with a 77-GHz IWR1443 FMCW sensor; and UoG20 contains continuous activity sequences recorded with a 5.8-GHz FMCW radar. The reported preprocessing yields approximately 224-pixel Doppler-time windows, and UoG20 uses participant-separated evaluation. This diversity is helpful for radar representation learning, but the classes are human activities rather than aerial targets. citeturn5view3turn5view4

RadMamba used AdamW and a reduce-on-plateau scheduler. Its reported configurations included learning rates from \(5\times10^{-5}\) to \(5\times10^{-3}\), batch sizes of 16 or 256, and 50–100 epochs depending on the dataset. Results were averaged across ten seeds. Jetson measurements used batch one, warm-up iterations, explicit CUDA synchronization, and 100 timed iterations, which makes them more informative than unsynchronized wall-clock timing. citeturn4view0turn4view1turn5view5

SSMRadNet takes an ADC tensor of approximately channels-by-samples-by-receivers, applies a sample-wise Mamba within chirps, and applies a second SSM over chirp representations. For RADIal, it used an input of approximately \(256\times512\times16\), trained for 200 epochs with batch size eight, Adam at \(10^{-4}\), and \(5\times10^{-6}\) L2 regularization. Its multitask losses included Jaccard loss, focal loss, and Smooth L1. RaDICaL training used 300 epochs and binary cross-entropy for its pixel-level task. citeturn5view0

The SSMRadNet comparison is especially relevant to efficiency. Its 1.67-GMAC model was substantially smaller than FFT-RadNet and FourierNet variants with tens to more than one hundred GMACs. However, an intermediate chirp-wise SSM baseline reported 8.32 ms while the complete SSMRadNet reported 14.2 ms, illustrating that lower parameter count does not guarantee minimum latency: tensor reshaping, multiscale decoding, kernel launches, and output heads can dominate batch-one execution. citeturn5view2

The 2024 overlaid-range–Doppler CNN study is an important non-Mamba baseline because it addresses the same sensing problem. Consecutive R–D images were combined to accumulate weak drone signatures, and transfer-learning backbones included AlexNet, SqueezeNet, and GoogLeNet. Its central limitation for real-time deployment is that overlaying several completed radar maps introduces temporal integration delay and can smear accelerating or maneuvering targets. A temporal Mamba can instead learn weighted accumulation and forgetting, provided it is trained on maneuvers rather than only hovering or near-stationary examples. citeturn17search1turn17search2

| Dataset | Radar representation and scale | Targets/tasks | Availability and suitability |
|---|---|---|---|
| **RDRD — Real Doppler RAD-DAR** | More than 17,000 range–Doppler samples | Drones, vehicles, and people | One of the most directly useful public R–D classification sources. The download is hosted through Kaggle; license and permitted redistribution should be checked in the current dataset record. citeturn22search6turn22search18turn22search26 |
| **TSMS-Drone** | Synchronized FMCW, CW, and RF signals; processed FMCW records include a \(161\times4096\) R–D array | Four commercial drone types and one nondrone target | Strong candidate for radar-specific pretraining and sensor-fusion studies; released through Figshare in 2026. citeturn22search2turn22search30 |
| **Han et al. FMCW data** | 24-GHz R–D images at multiple ranges; chronological overlays | DJI Inspire 2, Phantom 4 Pro, and Mavic 2 Pro | Highly task-relevant but limited range and apparently not released as a standardized public benchmark. citeturn19search5turn19search6 |
| **RADIal** | Raw high-definition automotive radar plus synchronized camera and LiDAR; approximately two hours, 25,000 frames, 8,252 annotated frames used in SSMRadNet | Vehicles, free-space segmentation, object detection | Valuable for raw-ADC pretraining and evaluating efficient radar encoders, but target statistics differ substantially from small drones. citeturn22search0turn5view0 |
| **RaDICaL** | Raw FMCW ADC plus RGB-D and IMU | Indoor objects and free-space-like radar tasks | Distributed under CC BY 4.0; useful for low-level signal encoders and reconstruction experiments rather than direct aerial-target accuracy. citeturn22search1turn22search9turn22search21 |
| **RADDet** | 10,158 range–azimuth–Doppler frames plus raw ADC; instance labels | Dynamic road users | Dataset is CC BY 4.0 and provides a useful detection-label format and pretraining source, although it is automotive and three-dimensional rather than drone-specific R–D. citeturn22search24turn22academia36 |
| **CARRADA** | Synchronized camera/radar with range–angle–Doppler annotations | Automotive semantic segmentation | Useful for testing Mamba’s two-dimensional and three-dimensional scan designs and dense radar segmentation. citeturn22academia38 |
| **DIAT, CI4R, UoG20** | Micro-Doppler time–frequency maps | Human activity recognition | Useful for representation pretraining and reproducing RadMamba, but not adequate as final evidence for drone detection. citeturn5view3turn13view0 |

A defensible drone study should not report only frame-level accuracy. Radar detection should include probability of detection \(P_D\) at fixed probability of false alarm \(P_{FA}\), precision–recall curves, average precision, false alarms per unit time, range and velocity error, and track-level continuity. SSMRadNet appropriately reports mIoU, Dice, mAP, mAR, and F1 according to task; a drone experiment should add radar-operational metrics and confidence calibration. citeturn5view1

## Proposed range–Doppler model, labels, and training regime

A suitable reference architecture is a **hierarchical axial BiMamba detector**. It should retain convolution for the first high-resolution operations because local clutter edges, point-spread functions, sidelobes, and rotor traces are naturally local; use Mamba only after modest downsampling; and preserve multiple scales for very small and extended signatures.

```mermaid
flowchart LR
    A["Range–Doppler tensor<br/>B × C × R × V"] --> B["Convolutional stem<br/>3×3, stride 2"]
    B --> C["Stage A<br/>local conv + axial BiMamba"]
    C --> D["Downsample"]
    D --> E["Stage B<br/>Doppler and range scans"]
    E --> F["Downsample"]
    F --> G["Stage C<br/>SS2D or Mamba-2 blocks"]
    G --> H["Temporal Mamba<br/>optional T-frame state"]
    C --> I["Feature pyramid"]
    E --> I
    G --> I
    H --> I
    I --> J["Objectness heatmap"]
    I --> K["Drone / bird / clutter class"]
    I --> L["Range–Doppler box regression"]
    I --> M["Optional segmentation or uncertainty"]
```

A practical small configuration is:

| Component | Suggested initial setting | Rationale |
|---|---:|---|
| Input | \(T=4\) frames, 2–4 channels, \(256\times256\) bins | Temporal context without the latency of long overlays |
| Stem | Two \(3\times3\) convolutions, stride 2 then 2 | Reduces token count before selective scan |
| Stage dimensions | 64, 96, 160, 256 | Moderate channel width suitable for edge deployment |
| Blocks per stage | 2, 2, 4, 2 | Concentrates capacity at intermediate resolution |
| Mamba type | Bidirectional Mamba-1 initially; Mamba-2 comparison | Mamba-1 has the most mature fused reference kernel; Mamba-2 is an important efficiency ablation |
| State size | 16 or 32 for Mamba-1; 64 for Mamba-2 | Covers the official defaults and a larger radar-memory condition |
| Local convolution | Width 3 or 4, depthwise | Retains local spectral morphology |
| Expansion | 1.5–2 | Official Mamba commonly uses 2; 1.5 can reduce projection cost |
| Scan | Range forward/backward and Doppler forward/backward | Avoids arbitrary single-raster causality |
| Detection head | Center heatmap plus four box offsets | Lightweight and avoids large anchor sets |
| Temporal head | One or two Mamba blocks over \(T=4\)–8 frame features | Learns accumulation/forgetting rather than fixed image overlay |
| Target size | 2–8M parameters, 3–12 GFLOPs | Appropriate initial envelope for batch-one embedded inference |

The preprocessing pipeline should begin with calibrated complex ADC data wherever available. For an FMCW radar, the standard sequence is channel calibration, optional DC and static-clutter suppression, windowing in fast time, range FFT, windowing in slow time, Doppler FFT, `fftshift`, antenna combination or beam selection, physical cropping, log compression, and robust normalization. Keeping both pre-CFAR and post-CFAR versions is advisable: CFAR suppresses background and reduces learning burden, but it can erase weak rotor or body returns and make the network inherit the detector’s failure modes.

A useful log representation is

\[
X_{r,v}
=
\operatorname{clip}
\left[
20\log_{10}
\left(
|Z_{r,v}|+\epsilon
\right),
a,b
\right],
\]

followed by either dataset-level normalization

\[
\tilde X_{r,v}=\frac{X_{r,v}-\mu}{\sigma},
\]

or robust frame normalization

\[
\tilde X_{r,v}
=
\frac{X_{r,v}-\operatorname{median}(X)}
{\operatorname{IQR}(X)+\epsilon}.
\]

Dataset-level normalization preserves absolute-SNR information but is more sensitive to radar gain changes. Per-frame normalization improves gain robustness but can make pure-noise frames resemble target-bearing frames. The preferred design is to normalize the map while supplying estimated noise floor, gain, and range-dependent calibration as auxiliary channels or metadata.

Labels should be stored in physical coordinates, not only pixels. A record should contain at minimum

\[
\{
t,\ \text{sensor\_id},\ f_c,\ B_w,\ \Delta r,\ \Delta v,
\text{class},\ r_c,\ v_c,\ w_r,\ w_v,
\text{track\_id},\ \text{visibility}
\}.
\]

A COCO-like JSON format can be used, but the bounding box should be convertible between bins and SI units. Doppler boxes that cross the unambiguous-velocity boundary require circular handling. For point-like targets, a center-plus-uncertainty ellipse may be more stable than an arbitrary rectangular box. Labels should distinguish drone, bird, vehicle, person, static clutter, ambiguous target, and unlabeled region where possible.

For an anchor-free detector, the recommended composite loss is

\[
\mathcal{L}
=
\lambda_h\mathcal{L}_{\mathrm{focal}}
+
\lambda_r\mathcal{L}_{\mathrm{SmoothL1}}
+
\lambda_i\mathcal{L}_{\mathrm{IoU}}
+
\lambda_c\mathcal{L}_{\mathrm{class}}
+
\lambda_t\mathcal{L}_{\mathrm{temporal}}
+
\lambda_s\mathcal{L}_{\mathrm{seg}}.
\]

The focal term addresses sparse positive cells; Smooth L1 estimates physical center and extent; IoU or generalized IoU regularizes shape; class-balanced cross-entropy separates drones from confusers; a temporal KL, feature-consistency, or supervised contrastive term stabilizes adjacent-frame predictions; and an optional Jaccard-plus-BCE term supervises target-support segmentation. Focal, Jaccard, Smooth L1, and BCE have direct precedent in SSMRadNet’s radar experiments. citeturn5view0

An initial loss weighting can be

\[
\lambda_h=1,\quad
\lambda_r=2,\quad
\lambda_i=1,\quad
\lambda_c=1,\quad
\lambda_t=0.1,\quad
\lambda_s=0.5,
\]

but weights should be tuned using validation \(P_D\) at fixed \(P_{FA}\), not merely aggregate validation loss. Because range and Doppler bins represent different physical scales, regression targets should be normalized by range and velocity resolution before combining their losses.

The recommended training schedule is AdamW, learning rate \(2\times10^{-4}\) to \(5\times10^{-4}\), weight decay 0.01–0.05, 5–10 warm-up epochs, cosine decay, gradient clipping at 1.0, mixed precision, and 100–300 epochs. Batch size should be selected by token and activation memory, commonly 16–128 for map inputs. These settings bracket the radar Mamba literature while avoiding RadMamba’s dataset-specific \(5\times10^{-3}\) setting as a universal default. RadMamba and SSMRadNet both used Adam-family optimization, with SSMRadNet using \(10^{-4}\) and RadMamba using task-dependent values. citeturn4view0turn5view0

Three training phases are recommended. First, use self-supervised masked reconstruction or teacher–student consistency on all unlabeled radar maps. Second, train supervised detection on mixed public and in-house data with dataset-balanced sampling. Third, fine-tune on the deployment radar while freezing or heavily regularizing the early encoder, then calibrate confidence on an untouched deployment-like validation set.

Radar-aware augmentation should include additive white and colored noise, range-dependent attenuation, gain scaling, noise-floor shifts, clutter injection, multipath replicas, sidelobe simulation, missing chirps, channel dropout, Doppler wraparound, small physically consistent range/Doppler shifts, and temporal jitter. A Doppler-axis reflection is valid only if the sign of every velocity label is also inverted. A range-axis reflection is generally not physically valid. CutMix or copy-paste can be useful when targets are inserted with appropriate SNR, point-spread function, range attenuation, and clutter interaction; unconstrained image-space CutMix can create impossible radar signatures.

Splits must be made by recording session, flight, physical site, day, trajectory, radar configuration, and preferably drone model. Randomly assigning adjacent frames to training and test sets produces severe temporal leakage. A rigorous protocol contains four nested evaluations:

| Evaluation | Required split | Purpose |
|---|---|---|
| In-domain | Held-out flights from known site and radar | Measures basic learning capacity |
| Cross-session | Different date, weather, and clutter condition | Measures environmental robustness |
| Cross-target | Held-out drone model or rotor configuration | Measures category generalization |
| Cross-radar | Different center frequency, bandwidth, chirp pattern, or hardware | Measures sensor-domain transfer |

The principal detection metrics should be mAP at several range–Doppler IoU thresholds, \(P_D\) at fixed \(P_{FA}\), false alarms per minute, precision, recall, F1, range RMSE, velocity RMSE, expected calibration error, and time-to-first-detection. For tracked output, report track recall, fragmentation, ID switches, HOTA or IDF1, and latency from the end of a coherent processing interval to the published track.

## Open implementations and reproducibility resources

| Repository | Purpose | License/status | Deployment assessment |
|---|---|---|---|
| [state-spaces/mamba](https://github.com/state-spaces/mamba) | Official Mamba-1, Mamba-2, Mamba-3, selective-scan CUDA code, model examples | Apache-2.0 | Primary implementation for radar research. Linux, PyTorch, and CUDA are the best-supported route; current installation exposes an opt-in CUDA selective-scan build. citeturn16view3 |
| [lab-emi/AIRHAR](https://github.com/lab-emi/AIRHAR) | Official RadMamba and radar HAR pipeline | Apache-2.0 | Most relevant open radar-Mamba codebase; useful for Doppler-aligned tokenization, compact models, data loaders, and Jetson measurement methodology. citeturn13view0 |
| [hustvl/Vim](https://github.com/hustvl/Vim) | Bidirectional Vision Mamba | Apache-2.0 | Good bidirectional baseline; code is image-classification-oriented and requires a detection head and radar-specific channel handling. citeturn13view1 |
| [MzeroMiko/VMamba](https://github.com/MzeroMiko/VMamba) | Visual state-space backbone with SS2D | MIT | Strong basis for two-dimensional R–D processing and multiscale detection. Verify supported CUDA/Triton versions before production packaging. citeturn13view2turn12search5 |
| [NVlabs/MambaVision](https://github.com/NVlabs/MambaVision) | Hybrid hierarchical Mamba–Transformer vision backbone | NVIDIA noncommercial source license; weights under CC BY-NC-SA 4.0 | Useful research baseline but unsuitable for unrestricted commercial deployment without additional permission. citeturn13view3 |
| [YoungHyun197/ptq4vm](https://github.com/YoungHyun197/ptq4vm) | Post-training quantization for Vim and VMamba | Apache-2.0 | Relevant starting point for four-, six-, and eight-bit visual-Mamba quantization; includes custom CUDA measurement code. citeturn16view2 |
| [valeoai/RADIal](https://github.com/valeoai/RADIal) | RADIal dataset loaders, preprocessing, and baselines | Repository terms apply | Useful for raw radar preprocessing, multitask detection, and reproducing SSMRadNet comparisons. citeturn22search0 |
| [moodoki/radical_sdk](https://github.com/moodoki/radical_sdk) | RaDICaL data processing and synchronization | Dataset distributed under CC BY 4.0; SDK described as research quality | Useful for low-level FMCW experiments and sample/chirp sequence modeling. citeturn22search9 |
| [ZhangAoCanada/RADDet](https://github.com/ZhangAoCanada/RADDet) | RAD tensor dataset, labels, and one-stage detector | Dataset CC BY 4.0 | Useful source of range–azimuth–Doppler annotation formats and a strong CNN detector baseline. citeturn22search24turn22academia36 |

The official Mamba repository is the preferred source because alternative “minimal Mamba” implementations often omit fused kernels and can be orders of magnitude less representative of deployment performance. The current repository separates the Python package from the optional CUDA selective-scan extension; benchmarking must record whether the fused extension is actually loaded. It also warns that recurrent SSM dynamics can be numerically sensitive and recommends keeping master parameters in FP32 through PyTorch AMP when instability occurs. citeturn16view3

VMamba’s published repository benchmarks demonstrate that two-dimensional selective-scan backbones can achieve high image throughput on an A100; for example, its listed tiny configuration has approximately 30 million parameters, 4.9 GFLOPs, and 1,686 images/s at batch 128. Those figures should not be interpreted as batch-one embedded latency: large-batch server throughput amortizes kernel-launch and memory overhead far more effectively than a real-time radar stream. citeturn13view2

Vim reports substantial memory savings and higher feature-extraction speed than a DeiT baseline at high image resolution under its tested setup. This supports the hypothesis that state-space backbones are attractive for large radar maps, but exact gains depend on scan kernel, tensor layout, sequence length, batch size, and whether the comparison is matched for accuracy and parameter count. citeturn13view1

## GPU acceleration, quantization, and latency engineering

The proposed map-based model’s approximate weight footprint is straightforward:

\[
M_{\mathrm{weights}}
=
P\cdot b,
\]

where \(P\) is parameter count and \(b\) is bytes per parameter. Thus:

| Parameters | FP32 | FP16/BF16 | INT8 |
|---:|---:|---:|---:|
| 2M | 8 MB | 4 MB | 2 MB |
| 5M | 20 MB | 10 MB | 5 MB |
| 8M | 32 MB | 16 MB | 8 MB |

These values exclude normalization buffers, engine metadata, workspace, activations, CUDA context memory, and preprocessing buffers. Training memory is substantially larger because gradients, optimizer states, master FP32 parameters, and saved activations must be retained.

For a recurrent Mamba layer, the persistent state is small:

\[
M_{\mathrm{state}}
\approx
B\,D\,N\,b
\]

per direction and layer. For \(B=1,D=128,N=16\), FP16 state requires only 4 KB per layer and direction. Full-frame inference consumes more memory because projected activations, multiscale feature maps, scan workspace, decoder features, and preprocessing maps coexist. A well-fused batch-one detector in the proposed range should ordinarily fit within hundreds of megabytes, whereas an unfused implementation that materializes \(B\times L\times D\times N\) intermediates can be much larger. Avoidance of that expanded tensor is one of the central design goals of the official selective-scan algorithm. citeturn3view0

At batch one, arithmetic throughput is not the only bottleneck. Small Mamba models can launch many short kernels for projections, convolution, scans, normalization, reshaping, and heads. PyTorch CUDA Graphs are specifically valuable when CPU launch overhead is high relative to GPU computation; they capture a fixed sequence of GPU operations and replay it with lower host overhead. Static tensor shapes, fixed memory addresses, preallocated outputs, and a stable control path are therefore important. citeturn23search2turn23search21turn23search25

**Recommended PyTorch deployment sequence**

1. Train with PyTorch AMP, retaining FP32 master parameters and checking SSM-state stability.
2. Export an inference-only module with fixed \(R,V,T\) dimensions and no Python-side shape-dependent branches.
3. Install and verify the official CUDA selective-scan extension.
4. Use channels-last layouts only where profiling shows a benefit; avoid repeated permute/contiguous operations around each scan.
5. Apply `torch.compile` and inspect graph breaks.
6. Warm up all CUDA kernels and memory pools.
7. Capture preprocessing, model, and decoding in one CUDA Graph where feasible.
8. Feed a ring of preallocated device buffers from an asynchronous radar/CUDA stream.

`torch.compile` can optimize compilable graph regions, but unsupported Python constructs or custom operations can cause graph breaks. Benchmarking should therefore compare eager fused Mamba, compiled Mamba, and compiled-plus-CUDA-Graph configurations rather than assuming compilation is beneficial. citeturn23search6turn23search14

**ONNX Runtime and TensorRT**

ONNX Runtime’s CUDA execution provider can run supported graph portions on NVIDIA GPUs. Its TensorRT execution provider partitions supported subgraphs into TensorRT engines and can outperform generic GPU execution on compatible networks. Unsupported nodes may fall back to another provider or CPU, which can make a nominally “GPU” pipeline slower than PyTorch. Provider assignment should be inspected with verbose logs. citeturn23search3turn23search7turn23search19turn23search30

ONNX Runtime I/O binding should be used to bind input and output tensors directly to GPU memory. Device tensors with stable addresses also permit CUDA Graph capture and eliminate repeated copies or allocations. citeturn23search15turn23search22

TensorRT requires every operation to be natively supported or supplied as a custom plugin. Selective scan is not a conventional ONNX primitive, so a production TensorRT path will generally require one of the following:

- an `IPluginV3` selective-scan implementation;
- an ONNX custom operator mapped to that plugin;
- an SSD/Mamba-2 formulation decomposed into supported chunked matrix operations;
- or replacing Mamba with an approximately equivalent supported recurrent/convolutional block.

NVIDIA’s current documentation explicitly requires full operator coverage for ONNX conversion and recommends plugins for unsupported layers. New plugin development should use `IPluginV3` rather than deprecated `IPluginV2` interfaces. citeturn15search12turn15search6turn15search8turn15search26

**Quantization**

Naive quantization is riskier for Mamba than for an ordinary CNN. MambaQuant identifies large outliers in gate projections, output projections, and scan-related matrix operations; the parallel scan can amplify heavy-tailed distributions. Its variance-aligned rotation approach reports W8A8 quantization with less than one percentage point of accuracy loss on the tested vision and language Mamba models. This is encouraging but is not direct evidence for low-SNR radar detection, where small activation errors can suppress marginal targets. citeturn23search0turn23search4turn23search27

PTQ4VM supports Vim and VMamba and provides four-, six-, and eight-bit quantization configurations. Its public repository states that a pretrained visual Mamba can be converted in less than approximately 15 minutes under its workflow and includes joint optimization of activation, weight, and smoothing step sizes. Radar deployment will require calibration maps that span the actual noise floors, clutter levels, target ranges, and saturation conditions; calibrating only on clean target-bearing frames will underestimate activation extremes. citeturn16view2

A conservative precision plan is:

| Component | Initial precision | Later optimization |
|---|---|---|
| Convolution and linear weights | FP16 | INT8 per-channel |
| Activations before/after projections | FP16 | INT8 with radar-calibrated scales |
| \(A\), \(\Delta\), discretization, scan accumulation | FP16 or selected FP32 | Keep mixed precision unless exhaustive testing supports INT8 |
| Normalization statistics | FP32 accumulation | FP16 output |
| Detection heads | FP16 | INT8 except final logits/regression if calibration degrades |
| FFT and log compression | FP32 or carefully validated FP16 | Mixed precision based on dynamic range |

Quantization-aware training should follow post-training quantization if the loss in \(P_D\) at the required \(P_{FA}\) exceeds tolerance. Classification accuracy alone is an inadequate acceptance criterion because a one-percent aggregate change can conceal a large loss on distant, low-SNR drones.

**Pruning**

Structured pruning is preferable to arbitrary unstructured sparsity unless the target runtime has kernels that exploit the chosen sparse pattern. Candidate axes include complete Mamba blocks, state dimensions, expansion channels, scan directions, feature-pyramid channels, and decoder layers. Mamba-Shedder reports up to 1.4-fold inference speedup after eliminating redundant SSM or hybrid-model structures with limited task degradation in its evaluated language-model setting. This provides a methodology, not a guaranteed radar result. citeturn23search1turn23search5

Recommended pruning order is:

- remove redundant decoder channels and heads;
- prune expansion channels in Mamba projections;
- reduce blocks at the highest-resolution stage;
- test elimination of one or more scan directions;
- reduce state size \(N\);
- then fine-tune with feature and logit distillation.

Reducing \(N\) alone may not deliver proportional latency gains because large input/output projections often dominate arithmetic and scan kernel launch overhead. Every pruning candidate should therefore be evaluated with an on-device profiler, not only parameter and FLOP counts.

**Measured anchors and projected latency**

| Hardware/model | Input/task | Precision/framework | Neural latency | Status |
|---|---|---|---:|---|
| Jetson Orin Nano, RadMamba | Micro-Doppler classification | PyTorch/CUDA, batch 1 | 11.6–21.2 ms | Published measurement, model/dataset dependent. citeturn5view5 |
| RTX 4060 mobile, SSMRadNet | Raw ADC multitask radar processing | GPU, batch setting reported by paper | 14.2 ms | Published measurement. citeturn5view2 |
| Jetson Orin Nano, proposed 2–8M map model | \(T\leq4\), approximately \(256^2\) R–D maps | Fused PyTorch FP16 | **8–20 ms** | Engineering projection |
| Jetson AGX Orin | Same | Fused PyTorch/TensorRT plugin FP16 | **3–10 ms** | Engineering projection |
| RTX A2000 | Same | Fused PyTorch or optimized ORT | **2–8 ms** | Engineering projection |
| RTX A4000 or RTX 4060-class desktop | Same | Fused PyTorch/TensorRT plugin | **1–5 ms** | Engineering projection |
| RTX A5000 or RTX 4090 | Same | Fused PyTorch/TensorRT plugin | **0.6–3 ms** | Engineering projection |

The projections assume fixed shapes, batch one, warm GPU, input already resident on the device, fused selective scan, no CPU fallback, and a model of approximately 3–12 GFLOPs. They exclude coherent-processing-interval acquisition, radar-driver delay, operating-system scheduling, display, network transmission, and tracker confirmation. FFT, normalization, decoding, and tracking should be budgeted separately—typically as another small but nonzero pipeline stage—and measured on the same CUDA timeline.

Dynamic batching is generally inappropriate when a single radar must publish detections immediately. It can improve throughput for multiple radars, but waiting to form a batch increases latency. A better design uses fixed batch one, double or triple buffering, concurrent preprocessing and inference streams, and micro-batching only when several synchronized sensors naturally provide frames at the same time.

## Streaming integration blueprint

The end-to-end system should be designed as a continuous device-resident pipeline rather than a loop that produces a NumPy map, copies it to PyTorch, performs inference, copies outputs back to the CPU, and then runs decoding.

```mermaid
flowchart LR
    A["FMCW radar ADC/DMA"] --> B["Pinned host ring buffer<br/>or GPUDirect-capable path"]
    B --> C["CUDA stream A<br/>calibration, windowing, cuFFT"]
    C --> D["Device-resident R–D map<br/>log compression and normalization"]
    D --> E["CUDA stream B<br/>Mamba detector"]
    E --> F["Device decode<br/>top-k / NMS / uncertainty"]
    F --> G["Temporal tracker<br/>range, velocity, confidence"]
    G --> H["Alert / recording / sensor cueing"]

    C -. "double buffer" .-> E
    E -. "asynchronous overlap" .-> C
    H --> I["Hard-example store"]
    I --> J["Offline retraining and calibration"]
```

**Signal-processing stage.** Radar frames should retain metadata defining chirp slope, center frequency, sample rate, number of samples, chirps, antennas, unambiguous range and velocity, range resolution, and velocity resolution. Calibration matrices should be versioned with the data. Any change in chirp configuration alters the physical meaning and dimensions of the R–D map and must either select a matching model profile or resample into a common physical grid.

**Buffering stage.** Allocate a ring of pinned host ADC buffers and persistent device buffers. Copy frame \(n+1\) while performing the FFT of frame \(n\) and inference on frame \(n-1\). Avoid synchronizing the entire GPU between stages. Use CUDA events to enforce only the required dependencies.

**Preprocessing stage.** Implement windows and FFTs with batched cuFFT or equivalent device operations. Fuse magnitude, log compression, clipping, and normalization into one or a few CUDA kernels. If several receive channels are combined, test coherent, noncoherent, and learned channel fusion. Preserve a diagnostic path that records selected raw ADC and calibrated complex R–D maps for failure analysis.

**Inference stage.** Use one static engine profile per supported radar configuration. The model should receive the current map, optional previous maps, estimated noise statistics, and perhaps CFAR masks. For a stateful temporal Mamba, reset hidden state when a stream begins, when timestamps jump, when radar configuration changes, or when the antenna steering sector changes. Carrying stale state across unrelated scenes can create persistent false alarms.

**Decoding stage.** Use device-side top-\(k\) selection and class-aware nonmaximum suppression or local-maximum extraction. Convert bins to physical range and radial velocity only after decoding. Confidence should be calibrated by operating condition where possible; a single global threshold often fails when clutter and noise vary by sector.

**Tracking stage.** A Kalman, interacting-multiple-model, probability-hypothesis, or learned tracker should combine position, radial velocity, confidence, and class evidence. The detector should be evaluated both independently and as part of the tracker because temporal confirmation can lower false alarms but increases time-to-detection. A low-latency mode may alert on one high-confidence frame, while a high-integrity mode may require several consistent observations.

**Operational monitoring.** Log p50, p95, and p99 latency separately for acquisition, FFT, inference, decoding, and tracking. Also log GPU memory, temperature, clock rate, power mode, throttling, dropped frames, confidence distributions, false-alarm sectors, and model/firmware versions. Jetson benchmarks must specify power mode and clocks because thermal and power limits can materially change sustained performance.

**Suggested implementation milestones**

| Phase | Deliverable | Exit criterion |
|---|---|---|
| Data and baseline | Reproducible FFT/R–D generator; CFAR, small CNN, ResNet, and SqueezeNet-class baselines | Identical maps from offline and streaming pipelines; leakage-free split |
| Mamba proof of concept | Axial BiMamba classifier and detector | Matches or exceeds CNN \(P_D\) at fixed \(P_{FA}\) under matched parameter/FLOP budget |
| Temporal model | Four-to-eight-frame temporal head | Better low-SNR recall without unacceptable detection delay |
| Embedded prototype | Fused PyTorch FP16 on target GPU | Sustained frame rate with p99 latency below budget and no dropped frames |
| Compression | INT8 projections, structured pruning, distillation | Less than prescribed loss in distant-target \(P_D\); measured latency improvement |
| Production engine | CUDA Graph or TensorRT custom plugin | No CPU fallback; deterministic memory footprint; reproducible engine build |
| Field validation | Multi-site, multi-weather, held-out drone tests | Meets false-alarm, range, time-to-detect, and thermal-sustained requirements |

## Limitations, failure modes, and recommended experiments

The strongest limitation is the **scarcity of directly comparable drone range–Doppler Mamba studies**. RadMamba is a micro-Doppler human-activity classifier, SSMRadNet is a raw-ADC automotive/indoor detector, Radar-Mamba processes point clouds, and the directly relevant RD Mamba work is a preprint with limited accessible reproducibility information. Consequently, claims that Mamba is already established as superior for drone R–D detection would exceed the evidence. citeturn20search4turn5view2turn20search14turn20search6

Mamba’s linear sequence complexity is most valuable when the token sequence is long. For a small \(64\times64\) map after aggressive downsampling, a depthwise-separable CNN may be faster and easier to deploy. Mamba can also be memory- and launch-bound at batch one; its theoretical \(O(L)\) scaling does not guarantee lower latency than an optimized convolution. This is visible in SSMRadNet, where the smallest parameter count did not correspond to the fastest intermediate model. citeturn5view2

Scan ordering creates inductive bias. A row-major causal scan privileges one direction and introduces artificial boundaries. Bidirectional scans double some work; four-directional SS2D increases it further. Axial scans preserve the distinct physical interpretation of range and Doppler but may inadequately model diagonal or curved traces. The scan pattern must therefore be treated as an experimental variable, not a cosmetic implementation detail.

Radar-domain failures include weak RCS at long range, rotor micro-Doppler disappearing at unfavorable aspect angles, zero-Doppler body returns from hovering drones, Doppler ambiguity, range migration, acceleration smearing, multipath ghosts, stationary clutter leakage, strong nearby-target sidelobes, mutual radar interference, rain and foliage motion, birds, fans, vehicles, and partial occlusion. The 2024 overlaid-map study was motivated specifically by signature degradation with range, demonstrating that distant-drone representation is a central difficulty even before model selection. citeturn17search1turn19search5

Temporal accumulation has competing effects. It can increase SNR and expose periodic rotor structure, but it increases latency, mixes target positions during maneuvers, and may prolong false alarms. A recurrent temporal Mamba has a learnable forgetting mechanism, yet it can still retain stale clutter or target evidence. Hidden-state resets, state clipping, scene-change detection, and maximum-memory horizons should be tested.

Low precision can destabilize the selective recurrence. Quantization outliers in gates, projections, and scans are documented in MambaQuant, and the official implementation cautions that recurrent dynamics can require higher parameter precision. A mixed INT8/FP16 implementation may therefore outperform a nominally “full INT8” engine in both detection quality and engineering reliability. citeturn23search4turn16view3

Cross-radar transfer is another major risk. Range/Doppler resolution, center frequency, chirp count, antenna pattern, gain, noise figure, clutter suppression, and preprocessing determine the image statistics. Resizing maps into a common pixel grid without preserving physical coordinates can cause the network to associate a feature width with the wrong physical velocity or range extent.

The following ablation matrix is recommended:

| Experiment | Controlled alternatives | Primary measurements |
|---|---|---|
| Backbone comparison | CFAR, small CNN, ResNet, CNN–GRU, lightweight ViT, Vim, VMamba, proposed axial Mamba | \(P_D\) at fixed \(P_{FA}\), mAP, parameters, measured p95 latency |
| Matched-compute test | Equalize parameters and approximate FLOPs | Determines whether gain is architectural rather than capacity-driven |
| Scan geometry | Causal raster, bidirectional raster, range axial, Doppler axial, two-axis, four-direction SS2D | Accuracy, directional failure patterns, latency |
| Mamba generation | Mamba-1 versus Mamba-2; optionally Mamba-3 | Accuracy, stability, kernel efficiency, export difficulty |
| State capacity | \(N=8,16,32,64,128\) | Low-SNR recall, memory, scan latency |
| Temporal context | 1, 2, 4, 8, 16 frames; stateless versus persistent state | Recall, false-alarm persistence, time-to-detect |
| Input channels | Magnitude, log magnitude, real/imaginary, phase encoding, CFAR mask, noise-floor channel | Cross-session and cross-radar robustness |
| Preprocessing | No clutter removal, mean subtraction, high-pass, CFAR, learned suppression | Weak-target recall versus false alarms |
| Augmentation | Noise, clutter, attenuation, multipath, missing chirps, physical copy-paste | Robustness by SNR and environment |
| Losses | BCE versus focal; L1 versus Smooth L1; IoU; contrastive and temporal consistency | Calibration, distant-target AP, training stability |
| Compression | FP32, FP16, mixed INT8, full INT8; structured pruning levels | \(P_D/P_{FA}\), p99 latency, energy/frame |
| Domain generalization | Leave-one-site, leave-one-drone, leave-one-radar | Operational generalization |
| Detector–tracker interaction | Single-frame threshold, temporal confirmation, Kalman/IMM tracking | False alarms per minute and time-to-alert |

Benchmarking should use at least four target conditions: hovering, radial approach/recession, tangential flight, and aggressive acceleration. Each should be stratified by range, SNR, aspect angle, altitude, and clutter type. Confusers should include birds of several sizes, moving foliage, ground vehicles, people, fans or rotating machinery, and simultaneous multiple targets.

Runtime reporting should include the following four numbers rather than one headline FPS:

\[
T_{\mathrm{model}},
\qquad
T_{\mathrm{GPU\ pipeline}},
\qquad
T_{\mathrm{post\text{-}CPI}},
\qquad
T_{\mathrm{alert}}.
\]

Here, \(T_{\mathrm{model}}\) is only neural execution; \(T_{\mathrm{GPU\ pipeline}}\) includes FFT and decoding; \(T_{\mathrm{post\text{-}CPI}}\) is elapsed time from the last ADC sample to a detection; and \(T_{\mathrm{alert}}\) includes tracker confirmation. This separation prevents an extremely fast network from obscuring a long temporal integration or confirmation delay.

The recommended scientific decision rule is to adopt Mamba only if it demonstrates at least one of three reproducible advantages under matched conditions: higher distant-target \(P_D\) at the same false-alarm rate, superior cross-session or cross-radar generalization, or lower measured end-to-end latency/memory at equivalent detection quality. If none is observed, a compact convolutional or CNN–GRU detector is likely the more maintainable real-time solution.