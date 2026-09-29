## **University of Moratuwa**

Faculty of Engineering



 

Registered Module No: CS4203

 

GPU Accelerated Real-Time Small Multi-Drone Detection

and Classification Using Radar in Urban Environments

 

Project Proposal

 

Date of Submission:

August 27, 2026

 

Team Members:

Kavinda L.G.L. - 220316V

Jayawardhana W.S.S. - 220282K

Ekanayaka D.M.Y.N.B. - 220153R

Gunasekara T.I.U. - 220192J

Vithursanaa N. - 220671D

 

Supervisor:

Dr. Adeesha Wijayasiri

Department of Computer Science and Engineering

Faculty of Engineering

University of Moratuwa, Sri Lanka

## **Contents**

1 Abstract 1

2 INTRODUCTION 1

2.1 Background . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 1

2.1.1 Multi-drone Detection . . . . . . . . . . . . . . . . . . . . . . . . 2

2.1.2 Sensors & Data Acquisition Techniques . . . . . . . . . . . . . . . 2

2.1.3 Radar-based Feature Representations . . . . . . . . . . . . . . . . 3

2.1.4 Drone Classification . . . . . . . . . . . . . . . . . . . . . . . . . 4

2.1.5 Low Resource Environments . . . . . . . . . . . . . . . . . . . . . 4

2.2 Motivation . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 5

2.3 Problem Statement . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 6

3 RESEARCH OBJECTIVES 7

4 LITERATURE REVIEW 8

4.1 Object Detection Technologies for UAV Detection . . . . . . . . . . . . 8

4.2 Feature Representation Used for UAV Classification . . . . . . . . . . . 9

4.3 Radar Signal Processing . . . . . . . . . . . . . . . . . . . . . . . . . . . 11

4.3.1 Common Signal Processing Techniques Used . . . . . . . . . . . . 13

4.3.2 Signal Processing in Feature Representations . . . . . . . . . . . . 14

4.4 Multi-Target / Multi-Drone Detection . . . . . . . . . . . . . . . . . . . 15

4.4.1 Range-Domain Separation . . . . . . . . . . . . . . . . . . . . . . 16

4.4.2 Angle Separation . . . . . . . . . . . . . . . . . . . . . . . . . . . 18

4.4.3 Doppler Separation . . . . . . . . . . . . . . . . . . . . . . . . . . 20

4.5 AI-Based UAV Classification Techniques . . . . . . . . . . . . . . . . . . 20

4.5.1 Classical Machine-Learning Approaches . . . . . . . . . . . . . . . 21

4.5.2 Deep-Learning Approaches . . . . . . . . . . . . . . . . . . . . . . 21

4.5.3 Attention and Transformer Architectures . . . . . . . . . . . . . . 22

4.5.4 State-Space Models and Mamba Architectures . . . . . . . . . . . 23

5 METHODOLOGY 24

5.1 Signal processing . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 25

5.2 Deep learning for classification . . . . . . . . . . . . . . . . . . . . . . . . 27

6 FEASIBILITY 31

6.1 Technical Feasibility . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 31

6.2 Algorithmic feasibility . . . . . . . . . . . . . . . . . . . . . . . . . . . . 32

6.2.1 Feasibility of Range OMP . . . . . . . . . . . . . . . . . . . . . . 32

6.2.2 Feasibility of MUSIC and Angular Projection . . . . . . . . . . . 32

6.3 Hardware feasibility . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 33

6.3.1 Radar Hardware – TI IWR6843ISK . . . . . . . . . . . . . . . . . 33

6.3.2 Raw Data Acquisition – DCA1000EVM . . . . . . . . . . . . . . 34

6.4 Software Feasibility . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 35

6.5 Data Feasibility . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 36

6.6 Economic Feasibility . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 38

7 RESEARCH TIMELINE 40

 

i

8 CONCLUSION 40

 

### ii

List of Figures

1 \[1\]Spectrogram of Drones: \(a\) Single rotor drone with varying speed \(b\)

Bi-copter drone \(c\) Quadcopter drone \(d\) Ambient Noise . . . . . . . . 10

2 \[1\]Continuous Wave \(CW\) . . . . . . . . . . . . . . . . . . . . . . . . . 12

4 \[1\]FMCW Transmitted and Received Signals \(Advanced Solutions Neder-

land - Example: FMCW Radar Model, 2017\) . . . . . . . . . . . . . . . 13

7 \[2\] Range-OMP methods . . . . . . . . . . . . . . . . . . . . . . . . . . 17

8 \[3\] the angular projection method for a classification application . . . . 18

9 Proposed Architecture . . . . . . . . . . . . . . . . . . . . . . . . . . . . 25

10 Model Architecture - Two-Stage Hierarchical Classification . . . . . . . . 31

11 TI IWR6843ISK FMCW radar evaluation module . . . . . . . . . . . . . 33

12 TI DCA1000EVM raw data capture board . . . . . . . . . . . . . . . . . 34

13 Research timeline . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 40

 

### iii

1 Abstract

Reliable, real-time counter-drone sensing is now necessary in urban settings due to the spread of small unmanned aerial vehicles \(UAVs\).. Radar offers robustness to light-ing and weather; however, most existing radar-based classification approaches assume a single target, and when multiple drones operate simultaneously their returns and micro-Doppler signatures overlap, severely degrading performance. Practical systems must also run on low-cost, resource-constrained hardware, which most high-accuracy deep learning approaches do not address. This research proposes a GPU-accelerated, real-time sys-tem for simultaneous detection and classification of multiple small drones using a single low-cost FMCW radar \(TI IWR6843ISK\). The pipeline first determines how each pair of detected targets is separable by range, Doppler, or angle using enhanced-resolution esti-mation \(Range-OMP, MUSIC\), and applies the isolation method suited to each case. Per-target micro-Doppler signatures are then classified by a two-stage hierarchical pipeline built on RadMamba, a parameter-efficient state-space model designed for radar data: a recall-biased first stage separates drones from non-drone targets, and a second stage classifies confirmed drones by rotor configuration. Training combines public datasets, radar-matched collected data, and physics-based synthetic signatures. Targeting real-time inference on an NVIDIA Jetson Orin Nano, this work extends prior state-space-model radar classification previously limited to coarse UAV-versus-bird discrimination on data-center hardware toward fine-grained, multi-target, edge-deployable operation.

 

2 INTRODUCTION

2.1 Background

Recent technological advancements have led to the widespread use of Unmanned Aerial Vehicles \(UAVs\) in civilian, agricultural, transportation, surveillance, disaster manage-ment, communication, commercial, and military applications. Among these, small UAVs, commonly referred to as small drones, have become increasingly popular due to their low cost, compact size, ease of operation, and portability. As UAV capabilities continue to improve and their costs decrease, the use of small drones has increased significantly in both civilian and commercial environments. Although small drones provide many ben-efits, their small size and ability to operate at low altitudes can make them difficult to detect and monitor, particularly in urban areas where important government buildings, military installations, and other high-security locations are situated. They can be mis-used for intelligence gathering, unauthorized surveillance, privacy violations, and other malicious activities. This has created a strong demand for low-cost and portable counter-drone sensing systems capable of detecting and classifying small aerial threats in real time.

In this research, detection refers to identifying moving targets that may correspond to drones, while classification refers to distinguishing between drones based on their number of motors, specifically 2-, 3-, 4-, or 6-rotor drones, and non-drone targets. Although drone detection and classification using individual sensing methods have received considerable research attention, detecting and classifying multiple drones operating simultaneously remains a more challenging problem. The presence of multiple drones can result in over-lapping sensor observations and target signatures, making it more difficult to distinguish individual targets. Therefore, the ability to detect multiple drones simultaneously is the

 

1

main focus of the proposed method.

 

2.1.1 Multi-drone Detection

Current multi-UAV radar detection approaches can broadly be grouped according to how they handle the superimposed returns of multiple targets. Conventional approaches first perform radar signal processing, such as range–Doppler processing, CFAR detection, and multi-target tracking, and then separate individual target echoes using their range, Doppler, or angular information before extracting micro-Doppler signatures. When tar-gets cannot be sufficiently separated by conventional resolution, high-resolution methods such as MUSIC and RELAX, sparse representation/OMP, dictionary learning, and other separation techniques have been investigated to decompose the combined radar returns. In parallel, deep-learning approaches such as CNNs can operate directly on multi-target range–Doppler or micro-Doppler representations, while hybrid approaches combine signal separation or target detection with CNN-based classification. Thus, existing multi-UAV systems range from single-method learning approaches to sequential signal-processing pipelines and hybrid combinations of signal processing and machine learning, depending on the degree of target overlap and the required separation accuracy.

 

2.1.2 Sensors & Data Acquisition Techniques

Drone detection and classification can be performed using several types of sensors, in-cluding acoustic sensors, cameras with video analytics, Light Detection and Ranging

\(LiDAR\), and radio frequency \(RF\)-based sensors \[4\]. RF-based sensors can generally be categorized as either passive or active sensing systems. Passive RF-based systems analyse RF signals emitted during communication between a drone and its remote con-troller, while active RF sensing systems, such as radar, transmit electromagnetic signals and analyse the reflected signals to detect and characterize targets. Each sensing method has its own advantages and limitations. For example, camera-based systems can provide useful visual information but can be affected by lighting and weather conditions, while acoustic systems can be affected by environmental noise. Similarly, passive RF systems depend on the presence of detectable RF transmissions, whereas radar-based systems can provide information about the range and movement of a target without requiring a direct visual view.

To overcome the limitations of individual sensing methods, several studies have investi-gated the integration of two or more sensor types, commonly referred to as sensor fusion. Sensor fusion combines information from different sensors to provide a more complete representation of the surrounding environment and can improve the reliability of UAV detection and classification. This approach can be particularly useful for multi-drone detection, as information from one sensor can help compensate for the limitations of another. However, integrating multiple sensors also introduces additional challenges, including increased system complexity, higher hardware requirements, and the need to accurately synchronize and combine data obtained from different sensors.

Although sensor fusion provides several potential advantages, the proposed method fo-cuses on active RF sensing using radar for drone detection and classification. Radar is selected due to its ability to detect targets without relying on visual conditions, its capa-bility to provide information related to target range and motion, suitability for continuous

 

2

surveillance and the availability of relatively low-cost radar hardware. Focusing on a single sensing modality also reduces the hardware and data-synchronization requirements asso-ciated with multi-sensor systems. The proposed approach therefore investigates whether a low-cost radar-based system can effectively detect and classify multiple small drones while maintaining a practical system complexity.

Modern surveillance systems use pulsed surveillance radar \(PSR\), continuous wave \(CW\) and frequency-modulated continuous wave \(FMCW\) radar for signal acquisition. PSR transmits high-frequency electromagnetic pulses, stops the transmitter and listens for reflected echoes from targets and calculates the distance based on the round-trip time of the pulse. But for small drone detection and classification, these radars aren’t often

used due to the limitations of bandwidth, power and cost \[5\]. CW transmits continuous radio signals where the operating frequency remains constant. \(Upadhyay et al., 2021\) has used CW bistatic radar to extract micro-Doppler characteristics for classification of radars. FMCW transmits continuous radio signals, as the name suggests, which are lin-early modulated across frequencies known as chirps. FMCW has become popular due to the low cost of hardware components and the ability to extract both range and Doppler information. Figure x1 shows the FMCW and CW signal, while Figure x2 shows FMCW transmitted and received signals.

 

2.1.3 Radar-based Feature Representations

Radar-based drone detection and classification can make use of several features extracted from the received radar signals, including Radar Cross Section \(RCS\), Range-Doppler

information, High-Range-Resolution Profiles \(HRRP\), and micro-Doppler signatures \[5\]. RCS represents the reflective strength of a target and is influenced by factors such as the size, shape, material, aspect angle, radar frequency, and antenna polarization of the tar-get. Therefore, RCS characteristics can provide information about the physical properties of a drone, although they can vary significantly with the orientation and movement of the target. Range-Doppler representations provide information about the target’s distance and radial velocity and are commonly used for target detection and localization. HRRP can further describe the distribution of the target’s scattering centres along the radar line

of sight and can therefore provide information related to the target’s physical structure \[4\].

Among these features, micro-Doppler is particularly important for small-drone detection and classification because it captures the small variations in Doppler frequency produced by movements of individual components of the target, especially the rotating propellers. These periodic movements produce characteristic patterns in the time-frequency rep-resentation of the radar return. By analysing the resulting micro-Doppler signature, features such as rotor or blade-related patterns, frequency distribution, bandwidth, pe-riodicity, and other time-frequency characteristics can be extracted. Such features can help distinguish drones from other moving objects, such as birds, and can also provide information for distinguishing between different types of drones. Studies have shown that the micro-Doppler spectrogram can reveal characteristics related to the number and

length of propeller blades, making it particularly useful for drone classification \[5\]. This is especially relevant to small multi-rotor drones because their propeller rotation produces a distinctive signature that is directly related to their mechanical structure and operating

 

3

behaviour. Consequently, while RCS and Range-Doppler information are useful for de-tecting and locating a target, micro-Doppler provides additional information about how the components of the target are moving, making it one of the most important radar features for distinguishing small drones and classifying their different configurations.

 

2.1.4 Drone Classification

Radar-based UAV classification can utilize features such as Radar Cross Section \(RCS\), Range-Doppler information, micro-Doppler signatures and High-Range-Resolution Pro-files \(HRRP\). However, classifying small drones remains challenging due to their low RCS, weak radar signatures, and variations in radar returns caused by changes in orien-tation and maneuvering. Classical Machine Learning \(ML\) techniques such as k-Nearest Neighbors \(kNN\), Support Vector Machines \(SVM\), Decision Trees, and Random Forests have been used with manually extracted statistical and spectral features. While these methods can perform well under controlled conditions, their effectiveness can decrease when radar signatures become noisy, non-stationary, or temporally complex. This has led to the increasing use of Artificial Intelligence \(AI\) and Deep Learning \(DL\) methods, which can learn discriminative patterns from radar data with less dependence on manu-ally engineered features.

Different DL architectures provide different capabilities for processing radar-derived rep-resentations. Convolutional Neural Networks \(CNNs\) can extract spatial features from representations such as Range-Doppler maps and micro-Doppler spectrograms, while Re-current Neural Networks \(RNNs\), including LSTM and GRU networks, can capture temporal patterns within sequential radar data. More recent architectures, including attention-based models, Transformers, and state-space models such as Mamba, provide alternative approaches for modelling long-range dependencies while potentially reduc-ing the computational limitations associated with conventional sequence models. Vision Mamba and RadMamba are emerging architectures that can further exploit spatial and sequential relationships within radar representations and will be discussed in later sec-tions. Recent studies have demonstrated the effectiveness of lightweight deep-learning models for radar-based UAV detection and classification, including approaches that learn discriminative features from Range-Doppler representations while maintaining relatively low computational requirements. These developments are particularly relevant to small-drone detection, where micro-Doppler signatures provide characteristic information from rotating components such as propellers. However, simultaneous detection and classifica-tion of multiple drones remains challenging due to overlapping radar returns and micro-Doppler signatures. Therefore, AI-based analysis of radar-derived features, particularly micro-Doppler information, provides a promising approach for the proposed multi-drone detection and classification system.

 

2.1.5 Low Resource Environments

For practical deployment, the AI model used for drone detection and classification must operate on edge processing devices, where computational power, memory, storage, and energy availability are more limited than in conventional computing systems. There-fore, a highly accurate model may not be suitable if it requires excessive computational resources or power, particularly for portable counter-drone systems. Lightweight ar-

chitectures can reduce the number of parameters, memory requirements, and computa-

 

4

tional operations while maintaining sufficient classification performance, enabling faster and more energy-efficient inference. Recent research demonstrates this trade-off, with lightweight radar-based CNN models achieving competitive classification accuracy while significantly reducing model size and computational requirements for resource-constrained

embedded platforms \[6\]. The need to balance accuracy, computational complexity, and power consumption is therefore an important consideration when selecting or designing

an AI architecture for real-time drone detection and classification \[6\].

 

2.2 Motivation

Despite the progress in radar-based UAV detection and classification, there is still a sig-nificant challenge remaining in the simultaneous detection and classification of multiple small drones. Most existing radar-based classification approaches are developed under the assumption that a single drone is present in the radar field of view, allowing its micro-

Doppler signature and other feature maps to be analysed independently \[5\]. However, when multiple drones are present at the same time, their radar returns can overlap and produce a combined signature, making it difficult to identify the individual targets and determine their respective classes. Existing research has investigated different approaches for separating multiple targets using individual radar dimensions, including range-based separation, Doppler-based separation, and angle-based separation. These approaches have demonstrated the ability to separate or distinguish targets when sufficient informa-

tion is available in the respective dimension \[7\], \[8\], \[3\], \[9\]. However, these separation approaches are generally investigated independently or primarily rely on a particular radar dimension, rather than jointly exploiting range, Doppler, and angular information for the separation and classification of multiple small drones. This limitation becomes particularly important in urban environments, where multiple drones may have similar ranges, velocities, or observation angles and their micro-Doppler signatures can become

superimposed \[9\], \[7\], \[3\], \[8\].

The problem becomes more complex when the drones have similar or overlapping micro-Doppler characteristics, as the signatures produced by their rotating propellers can be superimposed in the received radar signal. This can result in a combined micro-Doppler representation in which the characteristics of individual drones are difficult to isolate and

classify. Previous studies have proposed techniques such as cadence-velocity analysis \[8\]

and dictionary learning \[9\] to address multiple micro-drone recognition, demonstrating that the problem can be approached even when individual signatures overlap. How-ever, these studies also indicate that multi-drone recognition remains considerably more difficult than single-drone classification. Therefore, there is a need for a feature-based separable radar processing approach that can detect the presence of multiple small drones and distinguish their individual classes with an AI-based methodology even when their range, angle, and velocity differences are below the resolution limits of the radar. This forms the main motivation for the proposed work, which aims to investigate whether radar-derived representations, particularly micro-Doppler information, combined with ef-ficient AI architectures, can address these closely spaced multi-drone scenarios.

Furthermore, the classification model must be suitable for practical edge deployment. The proposed system is intended to use low-cost and portable hardware, which limits the available computational power, memory, and energy. Although deep learning models can

 

5

provide strong classification performance, their computational and memory requirements can make real-time deployment on resource-constrained platforms difficult. Recent radar-based UAV research has consequently focused on lightweight architectures that reduce model size and computational requirements while maintaining classification performance.

For example, Zhang et al. \[6\] developed a lightweight CNN for radar-based UAV detection and classification with only 101,419 parameters and 1.24M FLOPs, specifically targeting resource-constrained embedded platforms. The same study identifies runtime and power consumption on embedded hardware as important considerations for practical UAV de-

tection systems \[6\]. Therefore, the proposed work considers not only the accuracy of multi-drone classification but also the computational efficiency and deployment suitabil-ity of the selected AI architecture.

 

2.3 Problem Statement

The increasing use of small drones in urban environments has created a need for reliable systems capable of detecting and classifying multiple aerial targets in real time. Small drones are particularly challenging to detect using radar because of their low Radar Cross Section \(RCS\) and weak radar signatures. The problem becomes more complex when multiple drones are present simultaneously, as their radar returns and micro-Doppler signatures can overlap, making it difficult to distinguish and classify individual targets. Most existing radar-based UAV detection and classification approaches focus primarily on single-target scenarios, while multi-drone scenarios introduce additional challenges in target separation and individual classification. These challenges are further increased in urban environments, where buildings and other structures can produce clutter and mul-tipath effects that interfere with the radar returns from small drones.

In addition to the detection and classification challenges, practical deployment of such systems introduces significant computational and power constraints, particularly when processing is performed on edge devices. Portable counter-drone systems require lo-

cal processing to support real-time operation, while the available computing resources, memory, and power are considerably more limited than those of conventional computing platforms. Although deep learning models can provide effective feature extraction and classification from radar-derived representations such as Range-Doppler maps and micro-Doppler signatures, increasingly complex architectures can impose high computational and memory requirements, making them unsuitable for direct deployment on resource-constrained edge platforms. Therefore, the proposed system must not only achieve accu-rate simultaneous detection and classification of multiple small drones but also maintain low computational complexity, efficient memory usage, and practical power consumption for edge deployment. The proposed research will investigate lightweight architectures for radar-based feature extraction and classification, with particular attention to micro-Doppler information, while GPU acceleration will be explored as a means of enabling the required real-time processing within the available edge-computing resources. This approach aims to achieve a practical balance between classification performance, compu-tational efficiency, and real-time operation for portable counter-drone applications.

 

6

3 RESEARCH OBJECTIVES

The primary research objective is to develop a GPU-accelerated, real-time radar-based system capable of detecting, separating, and classifying multiple small drones simulta-neously in urban environments using a single low-cost FMCW radar \(TI IWR6843ISK\). The following main objectives must be achieved in order to fulfil this overall aim.

1. Develop a separability-driven multi-target radar signal-processing pipeline.

Detect multiple simultaneously present airborne targets and isolate each target’s in-dividual signal by jointly exploiting range, Doppler, and angular information, rather than relying on any single separation dimension.

• Implement range-Doppler processing and CFAR-based detection of multiple

targets from raw FMCW radar data.

• Implement enhanced-resolution estimation: fine range estimation using Range-

OMP and angle-of-arrival estimation using MUSIC.

• Develop the separability-scoring and threshold-driven isolation cascade \(range

gating, Doppler gating, and angular subspace projection\) that selects and ap-plies the appropriate isolation method\(s\) for each target pair.

2. Extract target-specific micro-Doppler signatures from isolated signals.

Generate a clean, per-target micro-Doppler representation that preserves the rotor-modulation structure required for classification, so that each detected target can be classified independently of the others.

3. Develop a lightweight, hierarchical deep-learning classifier for drone and

drone-type recognition. Design and train a two-stage classification pipeline suited to real-time operation on resource-constrained hardware.

• Develop a recall-biased Stage-1 gate distinguishing drones from non-drone tar-

gets, trained with an explicit bird class to establish a reliable decision boundary against the most drone-like non-drone target.

• Develop a Stage-2 classifier distinguishing drone rotor configurations \(single-

, two-, three-, four-, and six-rotor\), sharing computed features with Stage 1 through a common feature trunk.

• Build the required training data by combining public micro-Doppler datasets, a

dedicated dataset collected with the deployed IWR6843ISK radar, and physics-based synthetic signatures generated in MATLAB.

• Benchmark the selected parameter-efficient state-space architecture \(RadMamba\)

against VMamba and CNN baselines in terms of both classification accuracy and computational cost.

4. Achieve real-time operation through GPU acceleration and evaluate edge-

deployment feasibility.

• Implement the computationally intensive stages of the pipeline \(FFT-based

processing, detection, angle estimation, spatial projection, and classification\) with GPU acceleration.

 

7

• Benchmark end-to-end processing rate and latency on desktop-class GPU

hardware as the primary real-time validation environment.

• Deploy and validate the trained classification models on an embedded edge

platform \(NVIDIA Jetson Orin Nano\), and assess the feasibility of migrating the full signal-processing pipeline to the same platform as an extended goal.

5. Systematically evaluate the complete system.

• Evaluate target-isolation quality across the distinct separability regimes: range-

separable, Doppler-separable, angle-separable, combined, and closely-spaced/overlapping scenarios.

• Evaluate classification performance \(accuracy, precision/recall, per-class con-

fusion\) using session-grouped data splits, with instance-based \(leave-one-drone-out\) evaluation where multiple physical units per class are available.

• Evaluate computational performance \(throughput, latency, parameter count,

memory footprint, and power consumption on the embedded platform\) against the real-time operating requirement.

 

4 LITERATURE REVIEW

4.1 Object Detection Technologies for UAV Detection

UAV detection can be achieved using several sensing modalities, including computer vi-sion, acoustic sensing, radio-frequency \(RF\) sensing, radar, and sensor fusion. Each modality exploits different characteristics of a drone and therefore has different advan-tages and limitations in practical surveillance environments. RF/Passive Sensing:

SDR-captured spectrograms classified by CNN are the dominant technique \[10\], but this approach is blind to autonomous, radio-silent drones and degrades in congested

ISM bands \[11\]. Acoustic Sensing: MFCC features with SVM/CNN classifiers domi-

nate \[12\]; usable range is short, typically under 300 m \[13\]. Computer Vision/EO-IR:

the YOLO detector family dominates for its speed-accuracy balance \[14\], but the modal-ity fails without a clear line of sight. Sensor Fusion: vision\+acoustic fusion is the most common pattern, raising accuracy from about 90%/89% individually to about 92.5%

combined \[15\]. Emerging directions-ISAC, physics-informed neural networks, transformer architectures, and adversarial robustness-are extending NCTR beyond single-sensor lim-

its \[16\], \[17\], \[18\]. Radar-Based Detection: Many object detection systems widely used radar systems based on the main five reasons of radar offers genuine all-weather,

day-and-night operation \[4\], Radar does not depend on the target emitting any signal of its own, Radar provides substantially longer effective range than the passive short-range modalities, Radar yields an unusually rich, machine-learning-friendly feature set from a single sensor, This feature richness aligns directly with the mmWave hardware being evaluated for the project. Radar signal processing is more computationally demanding than a simple RF energy detector or acoustic classifier, and FMCW radars in particular remain susceptible to leakage, phase noise, and difficulty resolving very slow or hovering targets against ground clutter. The literature suggests these weaknesses can be mitigated through mmWave-specific waveform design, attention- or transformer-based architectures for micro-Doppler and HRRP classification, and in later project phases, fusion with a lower-cost secondary modality such as RF or acoustic sensing for cross-confirmation. On

8

balance, radar remains the sensing modality best matched to this project’s requirement for long-range, all-weather, feature-rich detection of small non-cooperative drones in an urban setting.

 

4.2 Feature Representation Used for UAV Classification

Radar-based feature representations widely used for UAV classification include Radar Cross Section \(RCS\), Micro-Doppler Signatures \(MDS\), Range-Doppler Maps \(RDMs\), radar point clouds, and High-Resolution Range Profiles \(HRRPs\).

Duque de Quevedo et al. \[19\] demonstrated that UAVs exhibit distinctive radar signatures due to their physical structures and movement, making RCS useful for target recognition. Because RCS changes significantly with viewing angle and environmental conditions, it is rarely used alone.;instead, it is commonly combined with micro-Doppler signatures, RDMs, and HRRPs for more robust UAV classification.

 

Rold´ an et al. \[20\] introduced DopplerNet, which learned discriminative features directly

from range–Doppler data. Zhang et al. \[6\] later proposed the lightweight RangeDoppler-

Net, achieving 98.08% classification accuracy on the RDRD dataset \[20\]. But RDMs provide limited information about propeller micro-Doppler signatures and performance also degrades when target echoes become weak at longer distances. To overcome this lim-

itation, Han et al. \[21\]proposed overlaying multiple time-series FMCW Range–Doppler images into a single composite image before CNN classification.

 

Micro-Doppler spectrogram is a 2-D time-frequency representation that preserves temporal Doppler variations caused by target motion, revealing periodic motion patterns that are used as inputs for ML and DL algorithms. Micro-Doppler signatures contain additional frequency modulations generated by rotating or vibrating parts such as UAV propellers, bird wings, and human limbs, providing highly discriminative information for

separating UAVs from other low-altitude targets. Upadhyay et al. \[1\] developed a real-time aerial target detection and classification system using CW radar and CNNs, where

micro-Doppler spectrograms were used to separate drones from birds. Lib´ al et al. \[22\] ex-tracted a 108-dimensional spectral feature vector from micro-Doppler spectrograms and classified it using an Improved Quantum Genetic Algorithm - optimized Support Vector Machine\(SVM\). This method achieved 99.59% classification accuracy on the DIAT-µSAT

dataset \[23\], \[24\] while requiring lower computational complexity than conventional deep CNN approaches. However, Micro-Doppler spectrogram generation requires relatively long observation periods and STFT processing, resulting in higher computational com-plexity and processing latency than simpler radar representations such as RDMs.

 

9



Figure 1: \[1\]Spectrogram of Drones: \(a\) Single rotor drone with varying speed \(b\) Bi-copter drone \(c\) Quadcopter drone \(d\) Ambient Noise

 

Solaiman et al. \[25\] proposed a millimeter-wave radar-based framework that utilizes se-quential radar point clouds for simultaneous drone tracking and recognition using a CNN. It processed radar point cloud sequences to learn target characteristics and per-form both localization and classification of drone targets. But small drones generate weak reflections due to their low RCS, resulting in sparse point representations. HRRP-based recognition is challenging due to its sensitivity to target aspect angle, radar illumination direction, orientation changes, low UAV RCS, and clutter and multipath effects. There-fore, recent studies have shifted from traditional machine learning methods - SVM and random forests, to CNN-based and neural network-based HRRP feature extraction and

recognition techniques \[4\].

 

10

Table 1: Comparison of Radar Feature Representations for UAV Classification

Feature Extracted In-DimensionTypical AI Suitability Representa-formation Models for Real-tion Time UAV

Classifica-

tion

Range- Target range and 2D CNN, High Doppler Map radial velocity; Lightweight \(RDM\) target energy CNN, Vision

distribution in Transformers range-Doppler

domain

Micro- Rotor/propeller 2D CNN, SVM, Medium–High Doppler rotation, blade \(Time– Transformer Spectrogram motion, wing Frequency\)

motion and tem-

poral frequency patterns

Radar Point 3D target posi- 3D CNN, Point-High Cloud tion, radial veloc- based net-

ity and intensity- works, DNN related informa-tion

Radar Cross Target reflectiv- 1D sig- SVM, LSTM, Medium Section ity and scattering nature CNN \(RCS\) characteristics / time

related to target series structure

High Range Range-dependent 1D CNN, SVM, High Resolu- scattering dis- DNN tion Pro- tribution and file\(HRRP\) target structural

characteristics

 

4.3 Radar Signal Processing

Modern surveillance systems use pulsed surveillance radar \(PSR\), continuous-wave \(CW\), and Frequency-Modulated Continuous Wave \(FMCW\) radar for signal acquisition. PSR transmits high-frequency electromagnetic pulses, stops the transmitter, listens for re-flected echoes from targets, and calculates the distance based on the round-trip time of the pulse. But for small-drone detection and classification, these radars aren’t often used

due to limitations in bandwidth, power, and cost \[5\]. CW transmits continuous radio sig-

nals where the operating frequency remains constant. Upadhyay et al. \[1\], has used CW bistatic radar to extract micro-Doppler characteristics for drone classification. FMCW transmits continuous radio signals, as the name suggests, that are linearly frequency-modulated over time, a process known as chirping. FMCW has become popular due to the low cost of hardware components and the ability to extract both range and Doppler

 

11

information. Figure 1 shows the FMCW signals and Figure 2 shows CW signals, while Figure 3 shows FMCW transmitted and received signals.



 

Figure 2: \[1\]Continuous Wave \(CW\)



 

Figure 3: \[1\]Frequency Modulated Continuous Wave Signals \(FMCW Radar Sensor:

How It Works. FMCW, CW Pulse Radar, n.d.\)

 

12



Figure 4: \[1\]FMCW Transmitted and Received Signals \(Advanced Solutions Nederland- Example: FMCW Radar Model, 2017\)

From the transmitted and received signals of the FMCW radar, it is possible to extract the delay and phase shift, which will be used to obtain distance and velocity information about the targets. I/Q demodulation is the initial processing performed on the received signal. This provides the In-phase and Quadrature-phase components of the complex baseband signal, which is also known as the beat signal and Intermediate Frequency \(IF\) signal. This conversion simplifies the processing/pre-processing circuits, as it allows them to operate at a much lower frequency than the transmitted frequency. Figure 3 shows the FMCW architecture with the implemented I/Q demodulation.



 

Figure 5: \[26\]FMCW Radar Architecture With I/Q Demodulation

 

4.3.1 Common Signal Processing Techniques Used

Moving Target Indicator \(MTI\) is a radar signal processing technique used to suppress returns from stationary objects such as terrain, buildings, and other clutter while pre-serving echoes from moving targets. It exploits the Doppler effect, where moving objects introduce a frequency shift in the reflected radar signal, whereas stationary objects pro-duce little or no Doppler shift. MTI is typically implemented using high-pass Finite

13

Impulse Response \(FIR\) filters, such as two-pulse or N-pulse cancellers, which attenu-ate low-frequency clutter components and retain dynamic target signals. Although MTI effectively indicates the presence of moving objects, it does not directly estimate the num-ber of targets or their Doppler frequencies, making it primarily a preprocessing technique

for radar-based target detection \[5\].

 

Constant False Alarm Rate \(CFAR\) is an adaptive thresholding technique widely used in radar target detection to maintain a constant probability of false alarm under varying interference conditions. Instead of using a fixed detection threshold, CFAR estimates the local interference level, including clutter, noise, and other unwanted returns from refer-ence cells surrounding the Cell Under Test \(CUT\) while excluding adjacent guard cells to prevent target leakage. The detection threshold is then dynamically adjusted based on the estimated interference statistics and the desired false alarm probability. Com-mon CFAR variants, such as Cell Averaging CFAR \(CA-CFAR\) and Order Statistics CFAR \(OS-CFAR\), provide different levels of robustness in homogeneous environments, multiple-target scenarios, and clutter boundaries, making CFAR a fundamental technique

for reliable radar-based UAV detection \[5\].



 

Figure 6: \[5\]Basic Monodimensional Constant False Alarm Rate \(CFAR\) Architecture.

 

4.3.2 Signal Processing in Feature Representations

Solaiman et al. \[25\] explains that the signal processing pipeline within the TI IWR6843ISK mmWave EVM eventually converts the raw Intermediate-Frequency \(IF\) signal, collected as 3D cube data \(time, chirp, and antenna\), into point cloud data. The pipeline includes Range FFT, Doppler FFT, Angle Fourier Transform and finally interference filtering, which includes CFAR and MTI \(which excludes static clutter points\).

 

Range-Doppler maps are generated via a two-stage Fourier transform applied to the sam-pled IF signals from an FMCW radar. A one-dimensional Discrete Fourier Transform \(Range-DFT\) is applied to the samples of each chirp, converting the time-domain IF sig-nal into the frequency domain, where the resulting frequency bins correspond to target range. In practice, window functions such as Hamming, Hanning, or Blackman windows are applied to the time-domain signal before the Range-DFT to reduce sidelobes. To estimate target velocity, multiple chirps are transmitted in a frame, and the phase varia-tions caused by target motion between consecutive chirps are analysed. A second Discrete Fourier Transform \(Doppler-DFT\) is applied across the sequence of chirps, extracting the Doppler frequency associated with the target’s radial velocity. As in the range-extraction

14

technique, the window functions are applied before Doppler-DFT as well. The combined Range-DFT and Doppler-DFT produce a two-dimensional range-Doppler map, in which target reflections appear as clusters located according to their corresponding range and velocity \[0\].

 

In Upadhyay et al. \[1\], micro-Doppler characteristics were extracted by filtering the re-ceived signal after removing the transmitted frequency component, and then amplifying the result. The raw signal is then fed to an ADC, which outputs it to software to gen-erate a Short-Time Fourier Transform \(STFT\), since the micro-doppler characteristics are time-dependent. To ease the classification of motion types, feature extraction is per-formed on the micro-doppler signatures. A common approach for this is Time-Frequency Analysis \(TFA\), which includes the STFT, Continuous Wavelet Transform \(CWT\), and Wigner-Ville Distribution, which use an adaptive window rather than a fixed one, as in the STFT and CWT. It is noted that techniques such as adaptive kernel-based sparse time-frequency distributions have been shown to improve feature resolution for classifi-cation tasks. Some techniques have used inherent signal properties, such as the Discrete Cosine Transform \(DCT\) and Cepstrum coefficient analysis, for feature extraction. DCT is used for dimension reduction while capturing major features of micro-doppler signal and also to discard noise. Cepstrum coefficient analysis emphasizes the periodic repeti-

tive behaviour of a signal, such as the rotational frequency of UAV blades or turbine \[4\].

 

4.4 Multi-Target / Multi-Drone Detection

A major challenge in radar-based small-drone detection is the simultaneous observation of multiple targets. Conventional micro-Doppler-based detection and classification methods generally assume that the received radar signal is dominated by a single target. When multiple micro-drones are present simultaneously, their micro-Doppler signatures become superimposed, making it difficult to identify the individual targets and determine their respective classes. To address this problem, researchers have investigated methods that recognize multiple targets directly from their combined micro-Doppler representations.

 

Zhang et al. \[9\] investigated multiple micro-drone recognition using a dictionary-learning approach. In this method, K-SVD is used to learn a dictionary for each drone class from cadence-velocity diagrams \(CVDs\) obtained from single-drone measurements, while orthogonal matching pursuit \(OMP\) is employed to obtain a sparse representation of the CVD of multiple drones. The components corresponding to different drone classes can then be identified from the sparse representation. The method achieved recognition performance above 93% using measured radar data. However, the approach requires an offline dictionary-learning stage and iterative sparse decomposition during testing. Fur-thermore, its objective is primarily to identify the presence of particular drone types from the combined signature rather than explicitly resolving and localizing individual targets in the radar measurement space. The computational cost of dictionary-learning-based multiple-target recognition can also be relatively high.

 

To address the computational limitations of dictionary-learning-based recognition, Zhang

and Li \[8\] proposed a CVD-based approach for multiple micro-drone recognition. In this

 

15

method, the time-frequency spectrogram is transformed into a cadence-velocity diagram, from which a cadence frequency spectrum is extracted and used with a K-means classi-fier to recognize multiple micro-drones. The approach achieved an average recognition accuracy of 94.2% on measured radar data while reducing computational complexity compared with the dictionary-learning method. This demonstrates that the combined micro-Doppler representation can be effectively exploited for multiple-drone recognition without requiring the same level of computational processing as dictionary learning. How-ever, similar to the dictionary-learning approach, the method primarily performs recog-nition from the combined micro-Doppler characteristics rather than explicitly separating the individual radar echoes of the targets.

 

In particular, targets may be distinguishable in range, angle, or Doppler, while more challenging cases occur when targets overlap in these dimensions. Such separation can provide individual target measurements for subsequent micro-Doppler-based detection and classification, reducing the ambiguity associated with directly processing superim-posed signatures.

 

4.4.1 Range-Domain Separation

Range-domain separation is an important approach for isolating multiple targets observed simultaneously by an FMCW radar before extracting their individual micro-Doppler sig-natures. When multiple aerial targets are present within the radar field of view, their echoes can overlap in the time-frequency domain, causing the resulting micro-Doppler signature to contain contributions from several targets. This overlap makes subsequent target classification more difficult. A straightforward approach to range-domain sepa-ration is to perform an FFT on the fast-time samples of each FMCW chirp to obtain the range profile. Targets located at sufficiently different ranges produce distinguishable peaks in the range profile and can therefore be isolated by selecting the corresponding

range regions. Huang et al \[27\] demonstrated this principle for multiple-person recog-nition using a 77-GHz FMCW radar. Their method first performs range compression using an FFT, followed by frame-by-frame target detection and multi-target tracking. The tracking results are then used to extract the echo associated with each target from the range-compressed data. Since the target response extends across several range bins, the signal within a window of multiple neighbouring range bins is accumulated rather than using only a single bin. This approach demonstrates that range information can be used not only for target localization but also as an initial mechanism for separating overlapping micro-Doppler signatures.

 

To improve the ability to distinguish closely spaced targets, Yoon et al. \[7\]investigated several range-domain processing techniques, including zero-padding, Multiple Signal Clas-sification \(MUSIC\), and RELAX. Zero-padding increases the number of samples in the range representation and can provide a denser set of range samples, making closely lo-cated peaks easier to identify. In their experiments, zero-padding enabled an additional target peak to be detected in a range profile; however, the improvement in classification performance was limited because increasing the number of samples also increased the apparent width of the target response. Therefore, zero-padding can improve the sam-pling density of the range profile, but it does not fundamentally overcome the physical range-resolution limitation imposed by the radar bandwidth.

 

16

Super-resolution approaches have also been investigated for range separation. Yoon et

al. \[7\] applied MUSIC to estimate high-resolution range profiles and RELAX to estimate the locations and amplitudes of individual scatterers. Although MUSIC produced a

higher-resolution range profile than conventional inverse Fourier transformation, a single target response could be divided into multiple peaks, making reliable target separation difficult. RELAX produced an improved range profile compared with MUSIC but was sensitive to the assumed number of scatterers. When the number of scatterers was incor-rectly estimated, excessive peaks were generated and the individual target signals could not be reliably extracted. The authors therefore found that these high-resolution ap-proaches were not sufficiently reliable for their multiple-target classification scenario.

 

A more recent direction is to formulate range estimation as a sparse recovery problem.

Rai et al. \[2\] proposed Range-OMP for multi-target range estimation in MIMO-FMCW radar. Instead of relying on conventional DFT-defined range bins, Range-OMP constructs an over-complete dictionary using a user-defined range grid and models the received fast-time signal as a sparse combination of target responses. The non-zero elements of the sparse representation correspond to the ranges at which targets are present. The method applies the Orthogonal Matching Pursuit algorithm directly to the full fast-time mea-surements and can therefore estimate target ranges on a finer user-defined grid. Unlike conventional OMP applications that use compressed measurements, Range-OMP uses the full fast-time measurements from a single chirp and array channel. The study reported that this approach can provide finer range estimation with lower computational cost than conventional DFT-based processing, although its recovery performance depends on the selected range grid and the similarity between dictionary atoms. The evaluation of Range-OMP further indicates its potential for multi-target radar processing. Compared with classical DFT and MUSIC, Range-OMP achieved lower range-estimation error when a fine-resolution range grid was employed, while maintaining lower computational require-ments than the conventional full-measurement approaches. At high SNR, the OMP-based approach achieved high target hit rates, although its performance degraded at very low SNR and with increasing numbers of targets. This is particularly relevant to real-time multi-drone systems, where the separation method must provide sufficient range discrim-

ination without introducing excessive computational complexity \[28\].



 

Figure 7: \[2\] Range-OMP methods

 

17

4.4.2 Angle Separation



 

Figure 8: \[3\] the angular projection method for a classification application

Radar systems face a resolution limit when trying to distinguish multiple targets that fall within the same angular bin the beamwidth achievable with a given antenna array and carrier wavelength imposes a fixed lower bound on how close two targets can be in angle before conventional processing can no longer tell them apart. Two recent studies directly address this limitation using the MUSIC algorithm.

 

\[29\] developed a MUSIC-based detection and localization method specifically for distin-

guishing closely-spaced UAVs within a swarm, motivated by the observation that conven-tional radar processing moving target indicator \(MTI\), moving target detection \(MTD\), and standard beamforming fails once multiple drones fall within the same range, Doppler, or angle bin. Their simulations directly compared MUSIC against both DFT-based pro-cessing and conventional beamforming: DFT was unable to resolve multiple UAVs at all when they shared a velocity or angle bin, producing only a single spectral peak regard-less of how many targets were actually present, while beamforming could separate targets in different bins but still failed once targets converged into the same bin. MUSIC, by contrast, correctly resolved and localized all three simulated UAVs even when pairs of them shared the same range, velocity bin, or angle bin, and consistently produced lower localization error \(RMSE\) than beamforming across a range of antenna-element counts and SNR levels. Notably, the authors explicitly acknowledge that their MUSIC-based ap-proach could not be directly extended to the range dimension, and identify range-domain super-resolution as an open problem requiring further research.

 

\[3\] extended angle-domain estimation beyond localization alone, proposing an Angu-

lar Subspace Projection-based Separation \(ASPS\) method that uses MUSIC-estimated angles to construct a steering matrix and project the raw multi-target radar data cube

18

\(RDC\) onto each target’s angular subspace, generating a separate, isolated RDC per target directly at the raw signal level prior to any image-level processing such as range-Doppler or range-angle maps. This is significant because it performs separation before tracking or image formation, in contrast to earlier multi-target separation approaches that could only separate targets after computing derived radar images or maintaining target tracks over time, introducing latency unsuitable for real-time use. Their results showed that projected, per-target micro-Doppler signatures could be classified with 97.8% accuracy on a nine-class human activity recognition task using a network trained only on single-target data compared to accuracies of just 5.8–8.3% when the same single-target-trained network was applied directly to un-isolated multi-target signatures. Critically for this project, the authors also quantified how isolation quality degrades as the angular separation between two targets \(∆Θ\) shrinks: at ∆Θ = 15◦, the projection method could not meaningfully separate the two targets’ signatures at all, whereas separation became clean and complete once ∆Θ reached roughly 60–75°, with intermediate separations pro-ducing partial, progressively improving isolation.

 

19

4.4.3 Doppler Separation

 

Table 2: Overview of Multi-Target Detection and Separation Methods in Radar

Method Core Idea Paper

Reference

Range-Based Range compression using FFT. OS-CFAR detects tar- \[27\]

Separation gets frame by frame. Multi-target tracking associates

targets across frames. Tracked ranges are used for echo separation and STFT extraction.

Range- Range profiles are used to separate multiple targets. \[7\] Domain MUSIC and RELAX improve range resolution. ZAM

Separation provides high-resolution time-frequency representations.

CNN protocols classify different multi-target combina-tions.

Detection- Target position is encoded as an additional channel. A \[30\]

Guided CNN uses this information to focus on the selected tar-

Attention get. Multiple targets can remain in the same spectro-

\(DGA\) gram. It avoids explicit target separation or cropping.

CVD \+ CFS Micro-Doppler spectrograms are converted into CVDs. \[8\]

\+ K-means CFS features are extracted from the CVD. Cadence fea-

tures represent components of multiple drones. K-means is used for recognition/classification.

Range- Compressive sensing is used for multi-target localiza- \[2\]

Doppler- tion. DFT or OMP estimates target ranges. 2D com-

Angle Esti- pressive sensing estimates Doppler and angle. Range,

mation Doppler, and angle are jointly obtained.

Angle Based MUSIC used for high-resolution angle estimation to \[3\]

Separation identify the directions of individual targets. Angular

subspace projection separates signals at the radar data-cube level. Different angle subspaces generate multiple data views. Separated views improve the relative SNR of targets.

 

4.5 AI-Based UAV Classification Techniques

Radar-based UAV recognition is typically organized as a two-level task: first distin-guishing drones from other airborne objects such as birds and background clutter, and subsequently categorizing the confirmed drones by type, size, or class using radar-derived

signatures such as the RCS, MDS, and HRRP \[4\]. Reliable classification of small drones is intrinsically difficult: such targets exhibit low RCS, weak and fluctuating returns, and kinematic behaviors that overlaps with that of birds, so that naive fixed-threshold or

purely statistical decision rules tend to generalize poorly \[4\]. Because a drone’s RCS and range–Doppler characteristics vary continuously with its orientation and maneuvering, the resulting signatures behave as non-stationary time series, and even classical machine-learning models such as k-nearest neighbors \(kNN\), support vector machines \(SVM\), and

shallow neural networks struggle to extract stable discriminative features from them \[4\]. This motivates a progression of modelling approaches. The remainder of this section

 

20

reviews that progression in four stages: classical machine-learning methods based on handcrafted features; deep-learning architectures \(convolutional, recurrent, and hybrid\) that learn representations directly from radar data; attention-based and transformer ar-chitectures that model long-range dependencies across the full observation window; and, most recently, state-space models \(SSMs\) such as Mamba, which aim to retain the rep-resentational power of transformers while restoring linear-time efficiency suited to long radar sequences and resource-constrained deployment.

 

4.5.1 Classical Machine-Learning Approaches

Classical machine learning offers a computationally lightweight and interpretable route to radar-based NCTR, mapping handcrafted statistical descriptors — such as RCS central moments, kinematic derivatives, and spectral features of micro-Doppler signatures onto target classes using algorithms such as kNN, SVM, decision trees, and random forests.

 

An early example is the work of Garg and Singh, who used kinematic features \(veloc-ity, acceleration, and derived three-dimensional velocity and acceleration components\) with a classification-and-regression-tree \(CART\) model for air-target classification, re-porting that accuracy improved substantially as the number of kinematic features was

increased \[31\]. More systematically, Ezuma et al. compared statistical-learning, machine-learning, and deep-learning classifiers on RCS measurements of six commercial UAVs col-lected in an anechoic chamber, and found that classical machine-learning models outper-formed the deep-learning baselines: a classification-tree classifier reached 98.66% accuracy at 3 dB SNR while also being the fastest classifier, demonstrating that well-engineered fea-

tures with a lightweight model can be highly effective on clean, controlled RCS data \[32\]. However, as radar signatures become highly non-stationary and temporally complex, clas-sical methods reveal clear limitations. When trained on micro-Doppler spectrograms, an SVM was shown to underperform deep sequence models because it cannot capture the long-range sequential dependencies and time-varying micro-motions that characterize ro-

tor and wing modulations \[33\]. Across the literature, classical machine learning performs well when features are carefully engineered and the data is relatively clean, but degrades as signal complexity, non-stationarity, and sequence length increase — a limitation that motivated the shift toward deep architectures capable of learning spatial and temporal representations directly from radar data.

 

4.5.2 Deep-Learning Approaches

Deep neural networks integrate feature extraction with classification and refine their learned features through iterative training, removing much of the dependence on hand-

crafted descriptors \[4\]. Different architectures suit different signature types: convolu-tional neural networks \(CNNs\) for spatially structured representations, recurrent neural networks \(RNNs\) for sequential and temporal patterns, and hybrid models that combine both.

 

For CNN-based approaches, a representative demonstration on RCS-sequence data is the work of Xu et al., who addressed the limited information content of raw one-dimensional

 

21

RCS sequences by encoding them into two-dimensional images through three alternative representations Gramian Angular Field \(GAF\), Markov Transition Field \(MTF\), and Re-currence Plot \(RP\) and classifying the resulting images with a purpose-built multi-scale CNN. Their results showed that image-encoded RCS sequences, and the recurrence-plot encoding in particular, preserved substantially more discriminative micro-motion infor-mation than the raw time series, and that the proposed multi-scale CNN outperformed

comparable single-scale networks on the resulting classification task \[34\]. This confirms a broader pattern in the literature: transforming a compact but information-sparse one-dimensional radar feature such as RCS into a richer two-dimensional representation is an effective way to exploit the spatial pattern-recognition strength of CNNs for target classification.

 

For sequential radar data, recurrent architectures have proven effective. Sun et al. ap-plied a long short-term memory \(LSTM\) network to micro-Doppler signatures \(using spectral subtraction, empirical mode decomposition, STFT, and PCA-based features\) for the detection, classification, and localisation of small UAVs, and showed that the LSTM outperformed both SVM and CNN baselines by exploiting temporal dependencies that the

other models could not capture \[33\]. Building on both paradigms, hybrid architectures combine convolutional and recurrent components. While hybrid CNN-recurrent designs have most often been demonstrated on UAV-specific HRRP data, the same architectural principle has been validated for radar high-resolution range profiles more broadly: Wu et al. proposed a parallel CNN–bidirectional-LSTM \(BiLSTM\) network with a squeeze-and-excitation attention block for ship HRRP target recognition under decoy jamming, in which a two-channel CNN extracts local spatial features from the range profile while the BiLSTM captures bidirectional temporal dependence across adjacent range cells; the hybrid model achieved substantially higher recognition accuracy and robustness than

CNN-only or LSTM-only baselines, particularly under jamming conditions \[35\].

 

The principal advantage of deep learning in this domain is its ability to learn discrim-inative representations directly from raw data rather than relying on manual feature engineering. Its main drawbacks are reduced interpretability and degraded performance when models trained on clean, high-SNR data are deployed in noisy, real-world conditions. Moreover, the limited receptive fields of CNNs and the difficulty RNNs face in modelling very long sequences motivated the development of attention-based architectures.

 

4.5.3 Attention and Transformer Architectures

Attention mechanisms and transformers address these limitations by modelling global, long-range dependencies across the full radar observation window via self-attention. Gao et al. illustrated this with ITAViT, an interpretable target-aware vision transformer for polarimetric HRRP recognition that introduces a novel attention loss to align the model’s attention with the physical scattering region of the target; the approach achieved strong noise robustness and interpretability and outperformed ResNet-based CNN methods in

noise-afflicted conditions \[36\]. Such results show that transformers can align learned attention with physically meaningful structure and remain robust under challenging op-erating conditions. Their principal limitation is high computational complexity. Self-attention scales quadratically with sequence length, making it unoptimized. Transform-

 

22

ers are substantially heavier than comparable CNN or RNN models which is a serious concern for real-time and embedded radar processing.

 

4.5.4 State-Space Models and Mamba Architectures

The quadratic cost of self-attention has driven interest in state-space models \(SSMs\) as an efficient alternative for sequence modelling. Mamba introduced a selective state-space mechanism whose parameters are made input-dependent, together with a hardware-aware parallel scan, enabling the model to selectively propagate or discard information across a sequence while scaling linearly with sequence length and supporting fast, constant-

memory recurrent inference \[37\]. A subsequent refinement, Mamba-2, reformulated the selective SSM through a structured state-space duality that maps the computation onto hardware-efficient matrix multiplications, further improving training speed while retain-

ing competitive accuracy \[38\]. These properties make SSMs attractive for radar, where observations form long temporal sequences and where deployment on low-cost, embedded hardware places a premium on computational efficiency.

 

The SSM formulation has since been extended to two-dimensional, image-like inputs, which is directly relevant to radar representations such as range–Doppler maps and micro-Doppler spectrograms. Vision Mamba \(Vim\) applies bidirectional selective scanning to image patch sequences and reports higher accuracy and markedly lower memory consump-

tion than comparable vision transformers at high resolution \[39\]. VMamba generalizes the scan to two dimensions through a four-directional cross-scan \(SS2D\) embedded in a hierarchical backbone, preserving the spatial structure of an image while retaining the lin-

ear complexity of SSMs, and achieves strong results on standard vision benchmarks \[40\]. The same family has been applied to spectrogram data in the audio domain: Audio Mamba demonstrated that a self-attention-free SSM can match or exceed transformer-

based audio spectrogram models while scaling more favorably with input length \[41\] a close analogue to radar micro-Doppler spectrogram classification.

 

Most directly relevant to radar, RadMamba is a micro-Doppler-oriented Mamba model designed specifically for radar signatures, using Doppler-aligned segmentation and con-volutional token projections tailored to the structure of micro-Doppler data. It attains accuracy competitive with far larger models at a fraction of their size: it matches a prior best of 99.8% accuracy on a continuous-wave radar activity dataset using only 1/400 of the parameters, remains competitive with leading 92.0% results on an FMCW dataset using roughly 1/10 of the parameters, and, on a continuous-sequence FMCW dataset, surpasses

far heavier models by at least 3% using only 6.7k parameters \[42\]. Although RadMamba targets human-activity recognition rather than drones, it establishes that a radar-specific SSM can achieve high accuracy at parameter counts small enough for real-time embedded deployment. The application of Mamba to drone-versus-bird radar classification has very recently begun to appear. Zhang et al. proposed a dual-branch Mamba encoder that clas-sifies L-band and K-band micro-Doppler spectrograms through patch-based serialization, a Mamba state-space backbone, late fusion, and a joint mutual-learning and contrastive

loss, reporting 97.5% accuracy on a UAV-versus-bird classification task \[43\]. This work confirms the promise of SSMs for this problem, but it also delineates what remains open: it addresses only coarse UAV-versus-bird discrimination rather than fine-grained classi-

 

23

fication of drone type; it relies on a comparatively costly synchronized dual-band radar configuration; and it is evaluated on a high-end data-center GPU rather than on the low-power embedded hardware required for practical, continuously operating deployment.

 

In summary, the evolution from handcrafted classical features, through convolutional, recurrent, and hybrid deep networks, to attention-based transformers and, most recently, linear-time state-space models reflects a consistent effort to balance classification accu-racy against computational cost. State-space models and radar-specific variants such as RadMamba in particular offer a promising route to accurate yet lightweight temporal modelling of radar signatures. However, their use for fine-grained, multi-class drone-type classification, and their deployment for real-time inference on resource-constrained edge hardware, remain largely unexplored, motivating the direction pursued in this work.

 

5 METHODOLOGY

The proposed system performs detection, isolation and classification of multiple airborne targets specifically Drone and Non-drone using a single FMCW radar. The core challenge the system addresses is that when multiple drones are present simultaneously and appear close together, their received radar signals overlap and become difficult to tell apart. Rather than applying one fixed separation technique to every situation, the system first figures out how a given pair of targets is actually separable by range, by doppler \(speed\), by angle, or some combination. And only then applies the isolation methods suited to that specific case.

The pipeline begins with raw ADC signal capture from the radar hardware, followed

by standard signal conditioning. Then range-Doppler processing to detect how many targets are present and roughly where they are. From there, the system estimates each target’s position more precisely along three independent dimensions: range\(how far away it is\), doppler\(how fast it is moving\), and angle of arrival\(what angle it is relative to the radar\). Range and angle of arrival estimations use enhanced, high-resolution techniques that can distinguish targets closer together than the radar’s basic hardware resolution would normally allow.

These three estimates are then compared against the radar’s known resolution lim-

its by calculating the separability scores to decide, for each dimension, whether the two targets are far enough apart to be cleanly separated. Whichever dimensions pass the usable threshold are used, in sequence, to isolate each target’s individual signal from the mixture filtering out the range bins, velocity bins, or angular directions that belong to the other target. If none of the three dimensions are sufficiently separable, the system falls back to a more advanced decomposition technique designed specifically for heavily overlapping signals.

Once each target’s signal has been isolated, the system extracts micro-Doppler signa-

tures corresponding to each target. These extracted micro doppler signatures of individual targets are fed into a two-stage hierarchical deep learning model which distinguishes be-tween drone types\(single rotor, two rotor, three rotor, four rotor and six rotor\) and non drones targets\(birds etc.\)

The completed system architecture is shown in Figure 9.

 

24



Figure 9: Proposed Architecture

 

5.1 Signal processing

• Data Acquisition :Raw radar signals are captured using the IWR6843ISK FMCW

radar together with the DCA1000EVM capture card.The IWR6843ISK transmits

25

and receives frequency-modulated continuous-wave \(FMCW\) chirps and passes the raw intermediate-frequency signal to the DCA1000EVM, which streams the un-processed analog-to-digital converter \(ADC\) data to a host machine for offline or real-time processing.

• Preprocessing :Removes unwanted components from the raw data that would

otherwise distort detection and isolation later on. This includes removing static clutter reflections from stationary background objects that would otherwise appear as false, unmoving ”targets” and applying calibration to correct for small differ-ences between the radar’s receive channels, which is especially important later for angle estimation, since angle estimation relies on comparing signals across channels precisely.

• Range-doppler processing :This step applies a standard 2D FFT across fast-time

and slow time samples per receive channel to generate range doppler maps\(RDM\) and the radar data cubes. FFT on range dimension resolves how far away each reflection is coming from\(range\), and the other FFT on doppler resolves how fast each reflection is moving toward or away from the radar.

• CFAR detection :Cell Averaging Constant False Alarm Rate \(CA-CFAR\) detec-

tion scans the range-Doppler map and flags cells whose energy stands out signif-icantly above the surrounding noise floor, adapting the threshold locally so that detection sensitivity doesn’t vary with background noise level. This produces the list of detected targets for the current frame, each with an initial estimated range and velocity.

• Range-OMP :Range Orthogonal Matching Pursuit \(Range - OMP\) is applied to

the range-compressed radar signal to estimate the ranges of multiple targets with finer range precision. By modelling the received signal as a sparse combination of target responses over a predefined range grid, Range-OMP identifies the range lo-cations corresponding to the dominant targets. The resulting fine range estimates are then mapped to the corresponding range-FFT bins, and a range region cov-ering multiple neighbouring bins is defined around each target to account for the spread of the range-compressed target echo. These target-specific range regions are subsequently used to extract the corresponding radar echoes separately, providing isolated signals for each target.

• Doppler Delta :Because CFAR already reports each detected target’s velocity

bin from the range-Doppler map, the difference in velocity between two targets is available immediately, without needing any further processing. This is the simplest of the three separability estimates to obtain.

• MUSIC :MUSIC \(MUltiple SIgnal Classification\) analyzes how a target’s signal

arrives slightly differently across the radar’s multiple receive channels, and uses this pattern to estimate the angle each target is coming from even for targets closer

together in angle than the array could conventionally resolve. \[29\]This step runs once per frame, and its angle estimates are reused later during angular isolation rather than being recalculated.

• Normalization and Threshold Decision :Because range, velocity, and angle

differences are measured in different units and have different natural resolution

26

limits, each one is expressed relative to how finely the radar could theoretically resolve that dimension. This produces three comparable scores, one per dimension. Any dimension whose score is high enough - meaning the two targets are sufficiently separated in that dimension - is marked as usable for isolating that target pair; if none qualify, the pair is treated as an overlapping case.

• Range Gate :If range domain is found usable by using the fine range estimate

already produced by Range-OMP, a narrow region around each target’s range is defined, and only the data within that region is retained; contributions from other range positions including the second target, if it lies elsewhere are discarded. This produces a version of the signal that reflects only the target of interest in the range dimension.

• Doppler Gate :If doppler domain is found usable, a similar approach to the range

gate can be used, but along the velocity dimension: only the data corresponding to the target’s velocity is retained, filtering out contributions from a second tar-get moving at a different speed. \[PLACEHOLDER: specify exact Doppler gating procedure\]

• Angular Projection : When angle is identified as a usable separation dimension,

the multi-channel radar data is projected onto the angular subspace corresponding to the estimated target angle. The angular subspace is constructed using steer-ing vectors associated with the relevant angular directions, and the received radar data is projected onto this subspace to enhance the contribution of the desired

target while suppressing contributions arriving from other angular directions \[3\]. This approach is particularly suitable for the proposed system because angular subspace projection can operate at the raw radar-data level, allowing the separated target data to subsequently be processed to generate target-specific micro-Doppler

representations \[3\]. This step reuses MUSIC’s earlier angle estimate rather than re-estimating.

• Feature Extraction :Each isolated target’s signal is processed to output micro

doppler signature, generated by analyzing how the target’s reflected frequency changes over time. This captures fine repetitive motion, such as a drone’s rotor rotation or a bird’s wing-flapping, which is often the most distinguishing feature between the two target types.

 

5.2 Deep learning for classification

A two-stage hierarchical deep learning pipeline takes each isolated target’s micro-Doppler signature and outputs a final decision: non-drone, or the type of drone by rotor configu-ration \(single-, two-, three-, four-, or six-rotor\). The micro-Doppler signatures produced by the feature extraction step are classified using a two-stage hierarchical deep learning pipeline. Rather than forcing a single network to answer every question at once, the classification task is split into two simpler decisions arranged in sequence: first, whether the isolated target is a drone at all, and only if it is, what type of drone it is. This mirrors the philosophy used throughout the rest of the system apply the cheap, simple processing everywhere, and reserve the more expensive processing for only the cases that actually need it. When multiple targets have been isolated from the same frame, their micro-Doppler signatures are stacked together and classified in a single batched pass through

27

the network, rather than one after another. Since processing several signatures together costs the GPU barely more than processing one, this keeps the per-frame classification time nearly constant even when several targets are present simultaneously.

• Shared Feature Trunk: Although the pipeline contains two classification stages,

each target’s micro-Doppler signature is processed from scratch only once. A shared feature-extraction trunk first converts the raw signature into a compact intermediate feature representation, and both stages operate on top of this shared representa-tion rather than each independently re-processing the raw input. The first stage’s lightweight decision head reads these features directly; if the target is forwarded on-ward, the second stage continues from the same already-computed features through a deeper classification branch instead of re-ingesting the raw signature. This avoids paying the cost of low-level feature extraction twice for the same target, and it matters most in exactly the situation where speed matters most: when a drone is actually present, both stages run back-to-back, and reusing the trunk’s features keeps that worst-case path short.

• Stage 1 \(Drone vs. Non-Drone Gate\): The first stage processes each iso-

lated target by directly utilizing the shared trunk’s features to determine whether the target is a drone. While the final output is binary \(drone or non-drone\), the network is intentionally trained with three distinct classes: drone, bird, and other \(including vehicles, residual clutter, and similar non-periodic returns\). Birds are specifically included as a separate class because they are the primary non-drone targets that closely resemble drones in the micro-Doppler domain. Both birds and drones generate periodic modulation wing-flapping in birds and rotor rotation in drones within overlapping frequency ranges. Therefore, the loss function incorpo-rates an explicit bird class to establish a clear decision boundary for this challenging case. The remaining non-drone returns are non-periodic and separate easily from both. At inference time, the bird and other outputs are simply collapsed into a single non-drone decision.

The gate’s decision threshold is deliberately biased toward high recall on the drone class: it is preferable to pass a doubtful target onward to the second stage than to silently discard a real drone. Targets classified as non-drone with high confidence exit the pipeline immediately, which keeps the average computational load low, since in a realistic urban environment the majority of detections over time will not be drones. Targets classified as drone or falling into an uncertain band between the two decisions are forwarded to the second stage.

• Stage 2 \(Drone-Type Classification\): The second stage is triggered only for

targets the first stage has flagged. It does not receive the raw micro-Doppler signa-ture again; instead, it continues from the intermediate features the shared trunk has already computed for that target, and classifies the drone into its rotor-configuration type. The targeted class set covers single-, two-, three-, four-, and six-rotor con-figurations, with physical units actively sourced by the team; classes for which a physical unit cannot be obtained are supported through physics-based simulation \(described under Training Data\) and may be narrowed in scope if neither measured nor simulated coverage proves adequate. Rotor count is used as the type taxonomy because it is directly visible to the radar: the number and spacing of the periodic components in the micro-Doppler signature scale with the number of rotors, their

28

blade count, and rotation rate, so the classes correspond to physically distinguish-able signature structures rather than to labels \(such as brand or model\) that the

radar cannot reliably observe \[44\]. This extends prior Mamba-based radar classi-fication, which has addressed only coarse UAV-versus-bird discrimination without

fine-grained drone-type classification \[43\]. In addition to the rotor-type classes, the second stage includes a bird / not-a-drone output class. This acts as a safety net: because the first stage is intentionally recall-biased, some birds will occasionally leak through to the second stage, and without a reject class the network would be forced to mislabel every one of them as some drone type. A second-stage bird decision is collapsed back into the pipeline’s final non-drone output, consistent with how the first stage handles it. No additional data is required for this class it reuses the same bird training labels as the first stage.

• Model Architecture: Both stages are built on RadMamba, a state-space model

\(Mamba\) architecture designed specifically for radar micro-Doppler signatures. State-space models process sequences in linear time \(unlike transformers, whose self-

attention cost grows quadratically with input length\) \[37\], and RadMamba adapts this to radar data through Doppler-aligned segmentation of the spectrogram rather than generic square image patches, preserving the continuity of the Doppler struc-

ture that carries the discriminative information \[42\]. Critically, RadMamba achieves accuracy competitive with far larger models at parameter counts in the thousands

rather than millions \[42\], which is what makes an always-on first stage and real-time operation on low-cost hardware realistic. Alongside it, VMamba \(a general-purpose

vision state-space model\) \[40\] and a conventional CNN are trained as comparison baselines, evaluated primarily on the second stage, where the differences between drone types are subtle and benefit from more expressive spatial modelling. Where pretrained weights exist, the models are adapted through transfer learning the in-put layer is modified to accept single-channel micro-Doppler spectrograms and the output heads are replaced to match the class sets described above. In this design, the shared feature trunk itself is RadMamba-based: its early layers form the shared representation, the first stage attaches a small classification head to it, and the sec-ond stage attaches the deeper drone-type branch. An early implementation task is to validate that the trunk’s shared features retain enough fine detail for the second stage’s rotor-type discrimination; if they prove insufficient, the fallback design is an independent second-stage network that processes the raw signature directly, at the cost of some duplicated computation. Exact model configurations and training hyperparameters are not fixed in advance: training is initialized from the configura-tions reported in the RadMamba reference implementation and refined empirically through validation-set performance once the collected dataset is available, following standard practice for architecture adaptation to a new domain.

• Training Data: Model development begins on existing public micro-Doppler datasets

primarily DIAT-µSAT, which provides measured micro-Doppler signature images

spanning multiple rotor configurations and a bird class \[23\] so that the architec-ture choices can be validated before the project’s own data is available. In par-allel, a dedicated dataset is collected using the same IWR6843ISK radar as the deployed system, covering the target rotor-type classes, birds, and non-drone clut-ter returns; final training uses this dataset so that the classifier learns from data matching the deployment hardware. Public datasets only partially cover the rotor-

 

29

type taxonomy targeted here, which is a primary motivation for the project’s own data collection. Because physical drone availability is expected to be limited to approximately one unit per rotor-type class, the measured data is supplemented with physics-based synthetic micro-Doppler signatures generated in MATLAB, us-

ing rotor-blade backscatter models \[45\] configured to match the deployed radar’s waveform parameters \(carrier frequency, bandwidth, chirp slope, and frame timing\) so that synthetic and measured spectrograms share the same time-frequency reso-lution. Synthetic generation serves two purposes: it introduces variation a single physical unit cannot provide \(differing RPM ranges, blade lengths, aspect angles, and SNR conditions\), and it provides coverage for rotor configurations that cannot be physically sourced. Simulated data is used for augmentation and pre-training only; evaluation is always performed against measured radar data, since simulated signatures cannot fully reproduce real-world effects such as multipath and airframe vibration. Standard signal-level augmentation temporal shifting of the observation window, additive noise at varied SNR levels, and amplitude scaling is addition-ally applied to the measured data, restricted to transformations that preserve the physical validity of the rotor-modulation structure.

• Data Splitting: The dataset is divided into training, validation, and test sets

using a stratified split \(preserving class proportions in each set\) grouped at the recording-session level: all frames originating from the same capture session are kept entirely within one side of the split. This matters because consecutive radar frames from a single recording are highly correlated, and splitting them randomly at the frame level would leak near-duplicate samples between training and test data, inflating the measured accuracy beyond what the system would achieve on genuinely unseen data. To support this, each drone is recorded across multiple separate

sessions under varied conditions \(range, aspect angle, and flight behaviour\), so that held-out sessions represent genuinely different observation conditions. Where a second physical unit of the same rotor-type class can be obtained, instance-based \(leave-one-drone-out\) evaluation is additionally reported training on one physical unit and testing exclusively on the other as a stronger test of generalization to drones never encountered during training; where only a single unit is available for a class, the session-grouped split remains the primary evaluation method and this is acknowledged as a limitation of the current data collection scope.

• Real-Time Consideration: The hierarchical structure directly serves the real-

time requirement: the lightweight first stage runs on every target of every frame, while the heavier second stage runs only when a drone is actually suspected, so the system’s average computational cost stays close to that of the small gate model alone. Combined with batched classification of concurrent targets and RadMamba’s small parameter footprint, this keeps the classification step compatible with con-tinuous operation on GPU-accelerated embedded hardware. The system targets deployment on an NVIDIA Jetson Orin Nano, selected as the most cost-effective embedded platform providing the CUDA support required by the Mamba architec-ture family; detailed hardware specifications and acquisition planning are addressed in the feasibility analysis. Initial inference benchmarking is performed on desktop-class GPU hardware as an interim feasibility check during development, with final real-time validation conducted on the embedded target, using reduced-precision \(FP16/INT8\) inference optimization where model export permits and native GPU

 

30

execution as the fallback path.



 

Figure 10: Model Architecture - Two-Stage Hierarchical Classification

 

6 FEASIBILITY

6.1 Technical Feasibility

The proposed system is technically feasible because the selected FMCW radar and signal-processing architecture can obtain range, velocity, and angular information required for multi-drone detection. The proposed radar sensing hardware is the TI IWR6843ISK FMCW radar sensor, while the DCA1000EVM raw data capture card is used to acquire raw ADC data for offline processing and algorithm development.

The captured raw ADC data will first undergo preprocessing operations such as cali-

bration, clutter removal, and noise reduction. Range and Doppler information will then be extracted using two-dimensional FFT processing, generating a Range–Doppler Map \(RDM\). The CA-CFAR detection algorithm will identify potential targets within the radar scene.

For each detected target, the system will estimate the range, Doppler, and angle-

of-arrival information. Range refinement is performed using Range-OMP, while angular information will be estimated using MUSIC and Doppler-domain processing. The esti-mated target parameters will be normalized according to the radar resolutions.

The proposed pipeline, which is shown in Figure 9, evaluates whether the detected

targets can be separated in one or more measurement domains. Targets that are distin-guishable in Range, Angle, or Doppler can be isolated using domain-specific gates.

After individual target signals are isolated, target-specific micro-Doppler spectro-

grams are generated and used as inputs to a classification model. The first stage uses a lightweight RadMamba-based model, chosen for its efficiency on every processed tar-get. For the second stage, RadMamba is compared against two baseline architectures:

31

VMamba, a state-space model \(SSM\) designed for two-dimensional visual data, and a conventional convolutional neural network \(CNN\), to evaluate which architecture best captures the finer distinctions between drone types.

 

6.2 Algorithmic feasibility

6.2.1 Feasibility of Range OMP

The IWR6843ISK raw ADC samples will be captured through the DCA1000EVM and processed to obtain the fast-time FMCW intermediate-frequency \(IF\) signal. This IF signal will serve as the input to the Range-OMP algorithm for fine range estimation. The feasibility of incorporating Range-OMP into the proposed multi-UAV detection system is supported by previous research on sparse recovery-based FMCW radar processing. Rai et al. \[\] demonstrated multi-target range estimation using Range-OMP, successfully recovering three targets at 48.8 m, 50.0 m, and 51.2 m, including a target that was not detected by conventional DFT processing in the reported 20 dB SNR example. The study also evaluated five simultaneous targets over a 20–120 m range, demonstrating the applicability of Range-OMP to multi-target scenarios. Furthermore, Range-OMP used a 0.12 m range-grid spacing, compared with a 0.6 m DFT range resolution, demonstrating its capability for fine range estimation. The computational complexity of Range-OMP is determined by the number of targets K, the number of DFT points N, and the size of the range grid GR, resulting in a complexity of O\(KNGR\).

 

6.2.2 Feasibility of MUSIC and Angular Projection

Implementing MUSIC-based angle-of-arrival estimation followed by steering-matrix pro-jection is feasible on the proposed IWR6843ISK and DCA1000EVM hardware, as both techniques require access to raw, multi-channel ADC data which the DCA1000EVM pro-vides directly via its virtual antenna array. A validated precedent for this exact hardware pairing exists: a recent study applying MUSIC-based estimation used the IWR6843ISK sampled through the DCA1000EVM, configuring two horizontal transmit antennas \(TX1, TX3\) with all four receive antennas via TDM-MIMO to form an 8-element virtual uni-

form linear array \(ULA\) with /2 spacing in azimuth \[46\]. The angular projection stage is directly adapted from a validated method already used for multi-target radar separa-

tion \[3\].

 

32

6.3 Hardware feasibility

6.3.1 Radar Hardware – TI IWR6843ISK



 

Figure 11: TI IWR6843ISK FMCW radar evaluation module

The TI IWR6843ISK shown in Figure 11 is selected as the primary sensing hardware for the proposed multi-drone detection system. It is a 60 to 64 GHz FMCW \(Frequency Modulated Continuous Wave\) radar evaluation module capable of providing range, ve-locity \(Doppler\), and angle-of-arrival information after signal processing, which are the key parameters required for detecting and distinguishing multiple drones.

The radar includes 3 transmit \(TX\) antennas and 4 receive \(RX\) antennas,

enabling MIMO radar operation and angular estimation. It provides approximately ◦ 120

azimuth field of view and 30◦ elevation field of view, allowing the system to mon-itor a relatively wide surveillance area.

The radar configuration is flexible, with parameters such as chirp slope, idle time,

ADC start time, ADC samples, frame periodicity, and number of chirps being configurable. This allows the radar parameters to be optimized according to the required detection range, range resolution, velocity resolution, and observation scenario. In par-ticular, configuring multiple chirps within a frame enables Doppler processing, while the multiple antenna channels support angle estimation and spatial separation of multiple targets.

Therefore, the TI IWR6843ISK provides the required sensing capabilities

and configurable radar parameters for implementing and experimentally eval-uating the proposed multi-drone detection system, demonstrating that the se-lected radar hardware is technically suitable for the project.

 

33

6.3.2 Raw Data Acquisition – DCA1000EVM



 

Figure 12: TI DCA1000EVM raw data capture board

The TI DCA1000EVM shown in Figure 12 is used as the data capture hardware for acquiring raw ADC data from the TI IWR6843ISK radar. While the radar evaluation board can provide processed point-cloud data, range, Doppler and range-Doppler repre-sentations, the proposed system requires access to raw radar signals to implement and evaluate custom signal processing algorithms for multi-drone detection.

The DCA1000EVM interfaces with the IWR6843ISK radar and captures high-speed

raw ADC data through the radar’s data interface. The captured data can then be trans-ferred to a host computer via Ethernet for offline processing and analysis.

Access to raw ADC data provides greater flexibility for implementing the proposed

signal processing pipeline. This enables the application of custom algorithms such as:

• Static clutter removal

• Range FFT

• Doppler FFT

• Angle-of-Arrival \(AoA\) estimation

• Range-Doppler processing

• Micro-Doppler processing

• Range-Angle processing

• Multi-target detection and separation algorithms

The DCA1000EVM supports high-speed data streaming, allowing sufficient radar data

to be captured for experimental analysis. The recorded raw data can be processed using MATLAB or Python, enabling repeated testing and modification of algorithms without

 

34

requiring new radar measurements for every algorithmic change.

Therefore, the combination of the IWR6843ISK and DCA1000EVM provides

a complete radar data acquisition platform, where the TI IWR6843ISK generates FMCW signals and the DCA1000EVM enables access to raw ADC samples required for developing and evaluating custom multi-drone detection algorithms. Similar hard-ware configurations using the TI IWR6843ISK radar and DCA1000EVM capture board have been successfully employed in experimental mmWave radar research for acquiring raw radar data and transferring it to a host computer for subsequent signal

processing and analysis \[47\].

 

6.4 Software Feasibility

The proposed multi-drone detection system can be implemented using established soft-ware tools for radar signal processing, data analysis, and algorithm development. The

selected software tools, their roles and feasibilityare summarized in Table 3.

 

Table 3: Software tools and feasibility

Software / Purpose Feasibility

Tool

MATLAB Radar signal processing, FFT, Highly feasible – widely

range-Doppler processing, visual- used for radar and signal-

ization, and algorithm develop- processing applications ment

Google Colab Cloud-based Python develop- Highly feasible – provides

ment, machine learning experi- a ready-to-use Python envi-

ments, data analysis, preliminary ronment without requiring

validation, and model training high-end local hardware

Kaggle Computational resources for pre- Highly feasible – provides

liminary algorithm development notebook-based develop-and validation ment and computational

resources

Python Numerical computation, filtering, Highly feasible – open-

\(NumPy, SciPy\) FFT, signal processing, feature source and provides the re-

extraction, and detection algo- quired scientific computing

rithm implementation libraries

mmWave Studio TI radar configuration, radar Highly feasible – specifically

parameter control, and raw designed for TI mmWave ADC data capture through the radar evaluation and data DCA1000EVM capture

mmWave SDK Radar firmware, device configura- Highly feasible – provides

tion, and implementation of radar software support for TI processing functions mmWave radar platforms

The selected software tools provide the necessary capabilities for radar configuration,

raw data acquisition, signal processing, machine learning, visualization, and algorithm development. Therefore, the required software environment is available and technically suitable for implementing and evaluating the proposed multi-drone detection system.

35

6.5 Data Feasibility

The proposed project requires radar data for drone detection, multi-target separation, and classification. Data feasibility was investigated through a review of publicly available radar datasets containing drone, bird, human, and other target signatures. The identified datasets demonstrate that sufficient publicly available data exist for algorithm develop-ment, preliminary validation, comparison, and supplementary training.

The most relevant identified dataset is the Time-Synchronized Multi-Sensor

Drone Dataset \(TSMS-Drone\), which contains measurements from four drone types: DJI Inspire 2, Mavic 2 Pro, Phantom 4 Pro, and Matrice T30. Data was acquired using FMCW radar, CW radar, and RF receivers over distances from 2 m to 30 m. The dataset provides both raw signals and processed representations, including Range–Doppler maps, Doppler spectra, and power spectral densities. This makes it particularly useful for in-

vestigating drone detection and radar signal-processing methods \[TSMS-Drone dataset\].

Additional datasets provide complementary data for drone classification and interfer-

ence analysis. The Radar Measurements on Drones, Birds and Humans dataset contains 77 GHz FMCW radar measurements of six drone types, birds, and humans

\[Zenodo radar measurements dataset\]. The Real Doppler RAD-DAR Database pro-vides approximately 17,000 radar samples of drones, cars, and people in Range–Doppler

representation \[RAD-DAR database\]. The 60 GHz UAS and Birds dataset provides

millimetre-wave measurements for bird and drone discrimination \[48\].

For micro-Doppler classification research, the DIAT-µSAT dataset provides 4,849

micro-Doppler signature images for different small aerial targets, including radio-controlled planes, three-short-blade rotors, three-long-blade rotors, quadcopters, bionic birds, and mini-helicopter \+ bionic bird. The diversity of RPM, aspect angles, elevation angles, and target orientations makes this dataset useful for evaluating the robustness of micro-

Doppler-based classification algorithms \[49\].

Public datasets will be used for preliminary algorithm development, comparative eval-

uation, and investigation of drone signatures. However, because the identified datasets use different radar frequencies, bandwidths, sensor configurations, target scenarios, and data representations, they cannot fully replace measurements from the proposed radar hardware.

Consequently, a project-specific dataset will be collected using the TI IWR6843ISK

radar sensor and DCA1000EVM. Controlled experiments will initially involve single drones and then progressively introduce multiple drones with different range, Doppler, and angular separations. This approach will allow the development of a dataset that is directly compatible with the proposed multi-drone detection and separation pipeline.

 

Phase 1 – Single Drone

The initial data collection phase will characterize the radar signatures of a single drone under different operating conditions:

• Different ranges

 

36

• Different angles

• Different Doppler conditions: hovering, approaching, and receding

• Different target orientations

Phase 2 – Multiple Drones

The second phase will focus on controlled multi-drone scenarios designed to evaluate the ability of the proposed system to separate targets under different conditions:

• Range-separable: Similar Doppler \+ similar angle \+ different range

• Doppler-separable: Similar range \+ similar angle \+ different Doppler

• Angle-separable: Similar range \+ similar Doppler \+ different angle

• Mixed scenarios: Different range \+ different Doppler \+ different angle

Synthetic FMCW radar data will be generated to supplement real measurements and

test controlled multi-drone scenarios. Drone targets will be simulated with configurable range, radial velocity, angle, signal amplitude, and noise/SNR. The generated signals will be structured to approximate IWR6843ISK raw ADC data, allowing the same processing pipeline to be applied to both synthetic and real data.

Known target parameters will provide ground truth for evaluating multi-drone detec-

tion and separation algorithms, particularly for challenging range-, Doppler-, and angle-overlapping scenarios. Synthetic scenarios will be used to support controlled algorithm development and to validate separation performance under known and repeatable condi-tions. However, final evaluation of the detection and separation pipeline will be performed using real measurements from the proposed radar, since synthetic signatures cannot fully reproduce real-world effects such as clutter, multipath, and hardware non-idealities.

Therefore, the proposed system is considered data-feasible through a hybrid data ac-

quisition strategy consisting of publicly available datasets, project-specific experimental measurements, and synthetically generated multi-drone radar data. Public datasets sup-port preliminary familiarization with micro-Doppler signal characteristics and provide comparative references. Since existing public radar datasets primarily consist of single-target measurements rather than raw multi-target ADC data, multi-drone detection and separation algorithms will be developed and validated primarily using project-specific measurements and synthetically generated multi-target scenarios.

Synthetic data enables controlled generation of diverse multi-drone scenarios with

known ground truth, while measurements collected using the TI IWR6843ISK and DCA1000EVM provide hardware-specific real-world validation. Together, these com-plementary data sources provide sufficient data for the development, testing, and evalu-ation of the proposed multi-drone detection, separation, and classification system.

 

37

6.6 Economic Feasibility

The proposed project is economically feasible because the major radar hardware required for data acquisition is already available through the university and can be obtained through borrowing arrangements. The university has purchased the TI IWR6843ISK, which will be used as the primary radar sensor for the project. The TI DCA1000EVM will be used to capture raw ADC data from the radar sensor. Rather than purchasing a separate DCA1000EVM, the team plans to borrow the device.

The DCA1000EVM is specifically designed to capture LVDS data from compatible TI

AWR/IWR radar evaluation modules and stream the data to a computer through a 1-Gbps Ethernet connection, making it suitable for collecting the raw radar measurements required for Range–Doppler and micro-Doppler processing. Therefore, the project does not require a significant initial investment in radar hardware.

The project will also make use of publicly available radar datasets during the ini-

tial stages of algorithm development. This reduces the need for extensive experimental data collection before the detection and classification algorithms are operational. Once the algorithms have been developed and tested using public datasets, the project-specific radar setup will be used to collect measurements under controlled single- and multi-drone scenarios.

The major equipment requirements can be summarized as follows:

 

38

Table 4: Major resources and estimated project costs

Resource Requirement Acquisition Method Estimated

Project Cost

TI IWR6843ISK Primary radar sensor Already purchased by No additional

for multi-drone detec- the university project expendi-tion ture

TI Raw ADC data capture Planned to borrow No purchase cost DCA1000EVM from the radar expected

Computer / Radar data capture, Existing univer- No major addi-

Workstation signal processing, algo- sity/student resources tional cost \(GPU\) rithm development and

analysis

Radar and Data-Radar configuration, TI development tools Minimal or no li-

Processing Soft- data capture, signal and open-source soft- censing cost ex-

ware processing and analysis ware pected

Drones for Exper- Target platforms for University/project ac- Depends on avail-

iments multi-drone data col- cess or existing drones ability

lection and testing

Experimental Stands, cables, power Existing laboratory re- Low

Setup supplies and other ba- sources / low-cost pur-

sic accessories chases

Public Datasets Preliminary algorithm Publicly available No acquisition

development, testing datasets cost and validation

 

Overall, the project has low additional hardware and software costs because the pri-

mary radar sensor, computing resources, and several laboratory facilities are already available. The planned use of borrowed equipment and publicly available datasets further reduces the required project expenditure. Therefore, the proposed multi-drone detection system is economically feasible within the available university resources.

 

39

7 RESEARCH TIMELINE



 

Figure 13: Research timeline

 

8 CONCLUSION

This proposal presents a radar-based system for real-time detection and classification of multiple small drones, addressing two limitations of existing work: the single-target as-sumption of most radar classification research, and the gap between high-accuracy deep learning models and resource-constrained deployment. The proposed contributions are threefold: an adaptive isolation strategy that selects the appropriate separation method for each target pair based on measured range, Doppler, and angular separability; the extension of state-space-model radar classification so far limited to coarse UAV-versus-bird discrimination to fine-grained drone-type classification by rotor configuration; and genuinely real-time operation on low-cost embedded hardware, enabled by GPU acceler-ation and a shared-feature hierarchical design that concentrates computation only where needed. Key limitations are acknowledged: targets unresolvable in all three radar dimen-sions remain fundamentally difficult, classification performance depends on the diversity of obtainable training data, and full pipeline migration to embedded hardware is an ex-tended goal pending feasibility validation. Future work will pursue broader multi-unit dataset collection and progressive migration of the complete pipeline to the edge plat-form. If successful, this research will demonstrate that accurate multi-drone detection and fine-grained classification is achievable with a single low-cost radar and embedded processing a practical step toward deployable counter-drone sensing for urban security.

 

References

\[1\] M. Upadhyay, S. K. Murthy, and A. B. Raj, “Intelligent system for real time detection

and classification of aerial targets using cnn,” in 2021 5th International Conference

on Intelligent Computing and Control Systems \(ICICCS\). IEEE, 2021, pp. 1676–

1681. \[Online\]. Available: https://doi.org/10.1109/ICICCS51141.2021.9432136

40

\[2\] C. Rai, H. Singh, and A. Chattopadhyay, “Multi-target range, doppler

and angle estimation in mimo-fmcw radar with limited measurements,”

IEEE Transactions on Signal Processing, 2025. \[Online\]. Available: https:

//ieeexplore.ieee.org/abstract/document/11163723

\[3\] E. Kurto˘ glu, S. Biswas, A. C. Gurbuz, and S. Z. Gurbuz, “Boosting

multi-target recognition performance with multi-input multi-output radar-based

angular subspace projection and multi-view deep neural network,” IET Radar,

Sonar & Navigation, vol. 17, no. 7, pp. 1115–1128, 2023. \[Online\]. Available:

https://ietresearch.onlinelibrary.wiley.com/doi/full/10.1049/rsn2.12405

\[4\] A. Rawat, A. Sharma, A. K. Awasthi, A. Sharma, S. S. Tiang, and W. H.

Lim, “Review of recent trends in sensing methodologies and ai techniques for

non-cooperative aerial target recognition,” International Journal of Mathematical,

Engineering and Management Sciences, vol. 11, pp. 566–611, 2026. \[Online\].

Available: https://doi.org/10.33889/IJMEMS.2026.11.2.024

\[5\] A. Coluccia, G. Parisi, and A. Fascista, “Detection and classification of multirotor

drones in radar sensor networks: A review,” Sensors, vol. 20, no. 15, p. 4172, 2020.

\[Online\]. Available: https://doi.org/10.3390/s201541722

\[6\] L. Zhang, G. Tu, Y. Xu, and X. Zhou, “A lightweight cnn-based method for micro-

doppler feature-based uav detection and classification,” Electronics, vol. 14, no. 24,

p. 4831, 2025. \[Online\]. Available: https://doi.org/10.3390/electronics14244831

\[7\] S. Yoon, S. Kim, J. Jung, S. Cha, Y. Baek, B. Koo, I. Choi, and S. Park, “Efficient

protocol to use fmcw radar and cnn to distinguish micro-doppler signatures of

multiple drones and birds,” IEEE Access, vol. 10, pp. 26 033–26 044, 2022. \[Online\].

Available: https://ieeexplore.ieee.org/abstract/document/9724239

\[8\] W. Zhang and G. Li, “Detection of multiple micro-drones via cadence velocity

diagram analysis,” Electronics Letters, vol. 54, no. 7, pp. 441–443, 2018. \[Online\].

Available: https://ietresearch.onlinelibrary.wiley.com/doi/full/10.1049/el.2017.4317

\[9\] W. Zhang, G. Li, and C. Baker, “Radar recognition of multiple micro-drones

based on their micro-doppler signatures via dictionary learning,” IET Radar,

Sonar & Navigation, vol. 14, no. 9, pp. 1310–1318, 2020. \[Online\]. Available:

https://ietresearch.onlinelibrary.wiley.com/doi/full/10.1049/iet-rsn.2019.0225

\[10\] H. Zhang, T. Li, Y. Li, J. Li, O. A. Dobre, and Z. Wen, “Rf-based drone

classification under complex electromagnetic environments using deep learning,”

IEEE Sensors Journal, vol. 23, no. 6, pp. 6099–6108, 2023. \[Online\]. Available:

https://ieeexplore.ieee.org/abstract/document/10042232/

\[11\] M. Ezuma, F. Erden, C. K. Anjinappa, O. Ozdemir, and I. Guvenc, “Detection

and classification of uavs using rf fingerprints in the presence of wi-fi and bluetooth

interference,” IEEE Open Journal of the Communications Society, vol. 1, pp. 60–76,

2019. \[Online\]. Available: https://ieeexplore.ieee.org/abstract/document/8913640

\[12\] M. Z. Anwar, Z. Kaleem, and A. Jamalipour, “Machine learning inspired

sound-based amateur drone detection for public safety applications,” IEEE

 

41

Transactions on Vehicular Technology, vol. 68, no. 3, pp. 2526–2534, 2019. \[Online\].

Available: https://ieeexplore.ieee.org/abstract/document/8616877

\[13\] C. Kang, Q. Huang, F. Sun, X. Liang, and L. Xu, “From classical approaches to

recent advancements: A holistic review of acoustic detection for unmanned aerial

vehicles,” AIP Advances, vol. 15, no. 12, p. 120701, 2025. \[Online\]. Available:

https://doi.org/10.1063/5.0304975

\[14\] J. Terven, D.-M. C´ ordova-Esparza, and J.-A. Romero-Gonz´ alez, “A comprehensive

review of yolo architectures in computer vision: From yolov1 to yolov8 and

yolo-nas,” Machine learning and knowledge extraction, vol. 5, no. 4, pp. 1680–1716,

2023. \[Online\]. Available: https://doi.org/10.3390/make5040083

\[15\] J. Kim, D. Lee, Y. Kim, H. Shin, Y. Heo, Y. Wang, and E. T. Matson, “Deep learning

based malicious drone detection using acoustic and image data,” in 2022 Sixth

IEEE international conference on robotic computing \(IRC\). IEEE, 2022, pp. 91–92.

\[Online\]. Available: https://ieeexplore.ieee.org/abstract/document/10023862/

\[16\] F. Liu, Y. Cui, C. Masouros, J. Xu, T. X. Han, Y. C. Eldar, and

S. Buzzi, “Integrated sensing and communications: Toward dual-functional

wireless networks for 6g and beyond,” IEEE journal on selected areas in

communications, vol. 40, no. 6, pp. 1728–1767, 2022. \[Online\]. Available:

https://ieeexplore.ieee.org/abstract/document/9737357

\[17\] G. E. Karniadakis, I. G. Kevrekidis, L. Lu, P. Perdikaris, S. Wang, and L. Yang,

“Physics-informed machine learning,” Nature Reviews Physics, vol. 3, no. 6, pp.

422–440, 2021. \[Online\]. Available: https://doi.org/10.1038/s42254-021-00314-5

\[18\] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez,

L. Kaiser, and I. Polosukhin, “Attention is all you need,” Advances in

neural information processing systems, vol. 30, 2017. \[Online\]. Available:

https://arxiv.org/pdf/1706.03762

\[19\] ´ A. D. de Quevedo, F. I. Urzaiz, J. G. Menoyo, and A. A. L´ opez, “Drone

detection and radar-cross-section measurements by rad-dar,” IET Radar, Sonar

& Navigation, vol. 13, no. 9, pp. 1437–1447, 2019. \[Online\]. Available:

https://ietresearch.onlinelibrary.wiley.com/doi/full/10.1049/iet-rsn.2018.5646

\[20\] I. Roldan, ´ C. R. del Blanco, A. Duque de Quevedo, F. Iba˜ nez Urzaiz,

J. Gismero Menoyo, A. Asensio L´ opez, D. Berj´ on, F. Jaureguizar, and

N. Garc´ıa, “Dopplernet: A convolutional neural network for recognising

targets in real scenarios using a persistent range–doppler radar,” IET Radar,

Sonar & Navigation, vol. 14, no. 4, pp. 593–600, 2020. \[Online\]. Available:

https://ietresearch.onlinelibrary.wiley.com/doi/full/10.1049/iet-rsn.2019.0307

\[21\] S.-K. Han, J.-H. Lee, and Y.-H. Jung, “Convolutional neural network-based drone

detection and classification using overlaid frequency-modulated continuous-wave

\(fmcw\) range–doppler images,” Sensors, vol. 24, no. 17, p. 5805, 2024. \[Online\].

Available: https://doi.org/10.3390/s24175805

 

42

\[22\] U. Libal, A. Wielgus, D. Podg´ orski, and K. Abratkiewicz, “Micro-doppler-based

uavs classification using improved quantum genetic svm,” in 2025 33rd European

Signal Processing Conference \(EUSIPCO\). IEEE, 2025, pp. 2347–2351. \[Online\].

Available: https://ieeexplore.ieee.org/abstract/document/11226353

\[23\] H. C. Kumawat, M. Chakraborty, A. A. B. Raj, and S. V. Dhavale, “Diat-µsat:

Small aerial targets’ micro-doppler signatures and their classification using cnn,”

IEEE Geoscience and Remote Sensing Letters, vol. 19, pp. 1–5, 2021. \[Online\].

Available: https://ieeexplore.ieee.org/abstract/document/9509570

\[24\] H. C. Kumawat, M. Chakraborty, and A. A. B. Raj, “Diat-radsatnet—a novel

lightweight dcnn architecture for micro-doppler-based small unmanned aerial vehicle

\(suav\) targets’ detection and classification,” IEEE Transactions on Instrumentation

and Measurement, vol. 71, pp. 1–11, 2022.

\[25\] S. Solaiman, E. Alsuwat, and R. Alharthi, “Simultaneous tracking and recognizing

drone targets with millimeter-wave radar and convolutional neural network,”

Applied System Innovation, vol. 6, no. 4, p. 68, 2023. \[Online\]. Available:

https://doi.org/10.3390/asi6040068

\[26\] M. Rameez, M. I. Pettersson, and M. Dahl, “Interference compression and

mitigation for automotive fmcw radar systems,” IEEE sensors journal, vol. 22,

no. 20, pp. 19 739–19 749, 2022. \[Online\]. Available: https://ieeexplore.ieee.org/

abstract/document/9889075

\[27\] X. Huang, J. Ding, D. Liang, and L. Wen, “Multi-person recognition using separated

micro-doppler signatures,” IEEE Sensors Journal, vol. 20, no. 12, pp. 6605–6611,

2020. \[Online\]. Available: https://ieeexplore.ieee.org/abstract/document/9017950

\[28\] C. Rai, S. J. Alex, and A. Chattopadhyay, “Multi-target micro-motion parameter

estimation using mimo-fmcw radar with limited measurements,” arXiv preprint

arXiv:2608.05216, 2026. \[Online\]. Available: https://doi.org/10.48550/arXiv.2608.

05216

\[29\] N. Li, X. Zhang, W. Feng, F. Lv, and B. Dai, “A music-based method for

detection and localization of uav swarm,” in Journal of Physics: Conference

Series, vol. 2999, no. 1. IOP Publishing, 2025, p. 012048. \[Online\]. Available:

https://iopscience.iop.org/article/10.1088/1742-6596/2999/1/012048/meta

\[30\] D. Gusland, S. Rolfsjord, and J. Ahlberg, “Detection-guided attention for

selective target classification using radar micro-doppler spectrograms,” IEEE

Sensors Journal, vol. 25, no. 8, pp. 14 370–14 378, 2025. \[Online\]. Available:

https://ieeexplore.ieee.org/abstract/document/10913973

\[31\] M. Garg and U. Singh, “C&r tree based air target classification using kinematics,”

International Journal of Computer Communication and Technology \(IJCCT\), vol. 3,

no. 1, 2012. \[Online\]. Available: https://doi.org/10.47893/IJCCT.2014.1224

\[32\] M. Ezuma, C. Anjinappa, V. Semkin, and I. Guvenc, “Comparative analysis of

radar cross section based uav classification techniques. arxiv 2021,” arXiv preprint

arXiv:2112.09774, 2021.

 

43

\[33\] Y. Sun, S. Abeywickrama, L. Jayasinghe, C. Yuen, J. Chen, and M. Zhang,

“Micro-doppler signature-based detection, classification, and localization of small

uav with long short-term memory neural network,” IEEE Transactions on

Geoscience and Remote Sensing, vol. 59, no. 8, pp. 6285–6300, 2021. \[Online\].

Available: https://doi.org/10.1109/TGRS.2020.3028654

\[34\] X. Xu, C. Feng, and L. Han, “Classification of radar targets with micro-

motion based on rcs sequences encoding and convolutional neural network,”

Remote Sensing, vol. 14, no. 22, p. 5863, 2022. \[Online\]. Available: https:

//doi.org/10.3390/rs14225863

\[35\] L. Wu, S. Hu, J. Xu, and Z. Liu, “Ship hrrp target recognition against decoy

jamming based on cnn-bilstm-se model,” IET Radar, Sonar & Navigation, vol. 18,

no. 2, pp. 361–378, 2024. \[Online\]. Available: https://doi.org/10.1049/rsn2.12507

\[36\] F. Gao, P. Lang, C. Yeh, and J. Yang, “An interpretable target-aware vision

transformer for polarimetric hrrp target recognition with a novel attention

loss,” Remote Sensing, vol. 16, no. 17, p. 3135, 2024. \[Online\]. Available:

https://doi.org/10.3390/rs16173135

\[37\] A. Gu and T. Dao, “Mamba: Linear-time sequence modeling with selective state

spaces,” in Proceedings of the 1st Conference on Language Modeling \(COLM\), 2024.

\[Online\]. Available: https://doi.org/10.48550/arXiv.2312.00752

\[38\] T. Dao and A. Gu, “Transformers are ssms: Generalized models and efficient

algorithms through structured state space duality,” in Proceedings of the 41st

International Conference on Machine Learning \(ICML\), 2024. \[Online\]. Available:

https://doi.org/10.48550/arXiv.2405.21060

\[39\] L. Zhu, B. Liao, Q. Zhang, X. Wang, W. Liu, and X. Wang, “Vision mamba:

Efficient visual representation learning with bidirectional state space model,” in

Proceedings of the 41st International Conference on Machine Learning \(ICML\),

2024. \[Online\]. Available: https://doi.org/10.48550/arXiv.2401.09417

\[40\] Y. Liu, Y. Tian, Y. Zhao, H. Yu, L. Xie, Y. Wang, Q. Ye, J. Jiao, and

Y. Liu, “Vmamba: Visual state space model,” in Advances in Neural Information

Processing Systems \(NeurIPS\), vol. 37, 2024, pp. 103 031–103 063. \[Online\].

Available: https://doi.org/10.48550/arXiv.2401.10166

\[41\] M. H. Erol, A. Senocak, J. Feng, and J. S. Chung, “Audio mamba:

Bidirectional state space model for audio representation learning,” IEEE

Signal Processing Letters, vol. 31, pp. 2975–2979, 2024. \[Online\]. Available:

https://doi.org/10.48550/arXiv.2406.03344

\[42\] Y. Wu, F. Fioranelli, and C. Gao, “Radmamba: Efficient human activity

recognition through a radar-based micro-doppler-oriented mamba state-space

model,” IEEE Transactions on Radar Systems, 2025. \[Online\]. Available:

https://doi.org/10.48550/arXiv.2504.12039

\[43\] T. Zhang and X. Song, “A classification algorithm of uav and bird target based on

l/k dual-band micro-doppler and mamba,” Drones, vol. 10, no. 4, p. 265, 2026.

\[Online\]. Available: https://doi.org/10.3390/drones10040265

44

\[44\] P. Klaer, A. Huang, P. S´ evigny, S. Rajan, S. Pant, P. Patnaik, and B. Balaji,

“An investigation of rotary drone herm line spectrum under manoeuvering

conditions,” Sensors, vol. 20, no. 20, p. 5940, 2020. \[Online\]. Available:

https://doi.org/10.3390/s20205940

\[45\] MathWorks, “backscatterhelicopterrotor,” Phased Array System Toolbox doc-

umentation. \[Online\]. Available: https://www.mathworks.com/help/phased/ref/

backscatterhelicopterrotor.html

\[46\] C.-H. Hsieh, T.-L. Tsai, and P.-H. Tseng, “Harmonic music method for

mmwave radar-based vital sign estimation,” in 2024 33rd Wireless and Optical

Communications Conference \(WOCC\), 2024, pp. 123–127. \[Online\]. Available:

https://ieeexplore.ieee.org/abstract/document/10786088

\[47\] Y. Xu, X. Wang, J. J. Kupiainen, J. S¨ ae, J. Boutellier, J. Nurmi, and B. Tan,

“Tracking the occluded indoor target with scattered millimeter wave signal,” IEEE

Sensors Journal, vol. 24, no. 22, pp. 38 102–38 112, 2024. \[Online\]. Available:

https://ieeexplore.ieee.org/document/10644001

\[48\] S. Kang, H. Forsten, V. Semkin, and S. Rangan, “Millimeter wave 60

ghz radar measurements: Uas and birds,” 2024. \[Online\]. Available: https:

//dx.doi.org/10.21227/c8r5-6h79

\[49\] H. C. Kumawat, M. Chakraborty, A. A. B. Raj, and S. V. Dhavale,

“Diat-µsat: micro-doppler signature dataset of small unmanned aerial ve-

hicle \(suav\),” 2022. \[Online\]. Available: https://ieee-dataport.org/documents/

diat-msat-micro-doppler-signature-dataset-small-unmanned-aerial-vehicle-suav

 

45



