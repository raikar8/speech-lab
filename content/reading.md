Primary sources per week. Read at least one per week and write the five-line note (what changed · why it works · evidence · cost · one question).

## W1
- [Communication in the Presence of Noise](https://doi.org/10.1109/JRPROC.1949.232969) — C. E. Shannon, Proceedings of the IRE 1949. The sampling theorem and channel capacity, from the source.
- [An Algorithm for the Machine Calculation of Complex Fourier Series](https://doi.org/10.1090/S0025-5718-1965-0178586-1) — Cooley & Tukey, Mathematics of Computation 1965. The FFT.
- [Speech and Language Processing, 3rd ed. (draft)](https://web.stanford.edu/~jurafsky/slp3/) — Jurafsky & Martin, Stanford 2026 draft (book). Free; the ASR and TTS chapters are a gentle companion for weeks 8–20.

## W2
- [On the Use of Windows for Harmonic Analysis with the Discrete Fourier Transform](https://doi.org/10.1109/PROC.1978.10837) — F. J. Harris, Proceedings of the IEEE 1978. Every window's leakage trade-off.
- [A Unified Approach to Short-Time Fourier Analysis and Synthesis](https://doi.org/10.1109/PROC.1977.10770) — Allen & Rabiner, Proceedings of the IEEE 1977. Analysis–modification–synthesis with overlap-add.
- [A Scale for the Measurement of the Psychological Magnitude Pitch](https://doi.org/10.1121/1.1915893) — Stevens, Volkmann & Newman, JASA 1937. Where the mel scale comes from.
- [Comparison of Parametric Representations for Monosyllabic Word Recognition in Continuously Spoken Sentences](https://doi.org/10.1109/TASSP.1980.1163420) — Davis & Mermelstein, IEEE TASSP 1980. The MFCC paper.

## W3
- [Multirate Digital Filters, Filter Banks, Polyphase Networks, and Applications: A Tutorial](https://doi.org/10.1109/5.52200) — P. P. Vaidyanathan, Proceedings of the IEEE 1990. Decimation, interpolation, polyphase and perfect-reconstruction filterbanks.
- [Analysis/Synthesis Filter Bank Design Based on Time Domain Aliasing Cancellation](https://doi.org/10.1109/TASSP.1986.1164954) — Princen & Bradley, IEEE TASSP 1986. The MDCT/TDAC idea behind every transform codec.
- [Adaptive Noise Cancelling: Principles and Applications](https://doi.org/10.1109/PROC.1975.10036) — Widrow et al., Proceedings of the IEEE 1975. LMS adaptive filtering applied to noise and echo.
- [Audio EQ Cookbook](https://www.w3.org/TR/audio-eq-cookbook/) — R. Bristow-Johnson, W3C Note 2021. Closed-form biquad coefficients for every parametric EQ.
- [Fifty Years of Acoustic Feedback Control: State of the Art and Future Challenges](https://doi.org/10.1109/JPROC.2010.2090998) — van Waterschoot & Moonen, Proceedings of the IEEE 2011. Adaptive filters in closed acoustic loops (hearing aids, PA, ICC).

## W4
- [Linear Prediction: A Tutorial Review](https://doi.org/10.1109/PROC.1975.9792) — J. Makhoul, Proceedings of the IEEE 1975. LPC, Levinson–Durbin and spectral envelopes.
- [Image Method for Efficiently Simulating Small-Room Acoustics](https://doi.org/10.1121/1.382599) — Allen & Berkley, JASA 1979. The RIR simulator behind most data augmentation.
- [New Method of Measuring Reverberation Time](https://doi.org/10.1121/1.1909343) — M. R. Schroeder, JASA 1965. The backward-integration decay curve.
- [YIN, a Fundamental Frequency Estimator for Speech and Music](https://doi.org/10.1121/1.1458024) — de Cheveigné & Kawahara, JASA 2002. Robust pitch estimation.

## W5
- [Control Methods Used in a Study of the Vowels](https://doi.org/10.1121/1.1906875) — Peterson & Barney, JASA 1952. The classic F1–F2 vowel data.
- [Acoustic Characteristics of American English Vowels](https://doi.org/10.1121/1.411872) — Hillenbrand et al., JASA 1995. Updated vowel formants with formant movement.
- [A Cross-Language Study of Voicing in Initial Stops: Acoustical Measurements](https://doi.org/10.1080/00437956.1964.11659830) — Lisker & Abramson, Word 1964. Voice-onset time across 11 languages.
- [The IPA Chart](https://www.internationalphoneticassociation.org/content/ipa-chart) — International Phonetic Association, 2020 (reference). The symbols, with audio.
- [Praat: doing phonetics by computer](https://www.fon.hum.uva.nl/praat/) — Boersma & Weenink, 1992–2026 (code). The standard tool for spectrogram reading, pitch and formant tracking.
- [pYIN: A Fundamental Frequency Estimator Using Probabilistic Threshold Distributions](https://doi.org/10.1109/ICASSP.2014.6853678) — Mauch & Dixon, ICASSP 2014. Robust f0 tracking with Viterbi smoothing.

## W6
- [A Statistical Model-Based Voice Activity Detection](https://doi.org/10.1109/97.736233) — Sohn, Kim & Sung, IEEE Signal Processing Letters 1999. Likelihood-ratio VAD with HMM hangover.
- [Efficient Voice Activity Detection Algorithms Using Long-Term Speech Information](https://doi.org/10.1016/j.specom.2003.10.002) — Ramírez et al., Speech Communication 2004. Long-term spectral divergence.
- [G.729 Annex B: silence compression scheme](https://www.itu.int/rec/T-REC-G.729) — ITU-T, 1996. The telephony VAD/DTX/CNG standard.
- [py-webrtcvad](https://github.com/wiseman/py-webrtcvad) — J. Wiseman, 2016–2017 (code). Python bindings of the WebRTC GMM VAD most pipelines still use.

## W7
- [Silero VAD](https://github.com/snakers4/silero-vad) — Silero Team, 2021–2026 (code). The de-facto open neural VAD; read the iterator logic.
- [MarbleNet: Deep 1D Time-Channel Separable Convolutional Neural Network for Voice Activity Detection](https://arxiv.org/abs/2010.13886) — Jia et al., ICASSP 2021. An ~88 k-parameter VAD.
- [Personal VAD: Speaker-Conditioned Voice Activity Detection](https://arxiv.org/abs/1908.04284) — Ding et al., Odyssey 2020. Ignore everyone but the user.
- [Voice Activity Projection: Self-supervised Learning of Turn-taking Events](https://arxiv.org/abs/2205.09812) — Ekstedt & Skantze, Interspeech 2022. Predicting turns instead of waiting for silence.
- [Universals and Cultural Variation in Turn-Taking in Conversation](https://doi.org/10.1073/pnas.0903616106) — Stivers et al., PNAS 2009. The ~200 ms human turn gap across ten languages.
- [Small-Footprint Keyword Spotting Using Deep Neural Networks](https://doi.org/10.1109/ICASSP.2014.6854370) — Chen, Parada & Heigold, ICASSP 2014. The start of on-device KWS.

## W8
- [A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition](https://doi.org/10.1109/5.18626) — L. Rabiner, Proceedings of the IEEE 1989. The canonical HMM reference.
- [Dynamic Programming Algorithm Optimization for Spoken Word Recognition](https://doi.org/10.1109/TASSP.1978.1163055) — Sakoe & Chiba, IEEE TASSP 1978. DTW.
- [Speech Recognition with Weighted Finite-State Transducers](https://cs.nyu.edu/~mohri/pub/hbka.pdf) — Mohri, Pereira & Riley, Springer Handbook of Speech Processing 2008. HCLG explained by its authors.
- [The Kaldi Speech Recognition Toolkit](https://www.danielpovey.com/files/2011_asru_kaldi.pdf) — Povey et al., ASRU 2011. The toolkit of the HMM era.

## W9
- [Deep Neural Networks for Acoustic Modeling in Speech Recognition](https://doi.org/10.1109/MSP.2012.2205597) — Hinton et al., IEEE Signal Processing Magazine 2012. Four labs' shared results that switched the field.
- [Connectionist Temporal Classification](https://www.cs.toronto.edu/~graves/icml_2006.pdf) — Graves, Fernández, Gomez & Schmidhuber, ICML 2006. CTC.
- [Deep Speech 2: End-to-End Speech Recognition in English and Mandarin](https://arxiv.org/abs/1512.02595) — Amodei et al., ICML 2016. End-to-end CTC at scale.
- [Listen, Attend and Spell](https://arxiv.org/abs/1508.01211) — Chan, Jaitly, Le & Vinyals, ICASSP 2016. Attention encoder–decoder ASR.
- [Sequence Transduction with Recurrent Neural Networks](https://arxiv.org/abs/1211.3711) — A. Graves, 2012. The RNN Transducer.
- [Streaming End-to-end Speech Recognition For Mobile Devices](https://arxiv.org/abs/1811.06621) — He et al., ICASSP 2019. RNN-T on a phone.
- [Efficient Sequence Transduction by Jointly Predicting Tokens and Durations](https://arxiv.org/abs/2304.06795) — Xu et al., ICML 2023. TDT.

## W10
- [Conformer: Convolution-augmented Transformer for Speech Recognition](https://arxiv.org/abs/2005.08100) — Gulati et al., Interspeech 2020. The standard speech encoder.
- [SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition](https://arxiv.org/abs/1904.08779) — Park et al., Interspeech 2019. Masking that every recipe uses.
- [Fast Conformer with Linearly Scalable Attention for Efficient Speech Recognition](https://arxiv.org/abs/2305.05084) — Rekesh et al., ASRU 2023. 8× subsampling and long-form audio.
- [Zipformer: A Faster and Better Encoder for Automatic Speech Recognition](https://arxiv.org/abs/2310.11230) — Yao et al., ICLR 2024. Multi-rate encoder behind many sherpa-onnx models.
- [Emformer: Efficient Memory Transformer Based Acoustic Model for Low Latency Streaming Speech Recognition](https://arxiv.org/abs/2010.10759) — Shi et al., ICASSP 2021. Streaming attention with memory.

## W11
- [wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations](https://arxiv.org/abs/2006.11477) — Baevski et al., NeurIPS 2020. Contrastive SSL for speech.
- [HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units](https://arxiv.org/abs/2106.07447) — Hsu et al., IEEE/ACM TASLP 2021. Masked unit prediction.
- [WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing](https://arxiv.org/abs/2110.13900) — Chen et al., IEEE JSTSP 2022. SSL beyond ASR.
- [Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356) — Radford et al., ICML 2023. Whisper.
- [Careless Whisper: Speech-to-Text Hallucination Harms](https://arxiv.org/abs/2402.08021) — Koenecke et al., ACM FAccT 2024. Why hallucinations matter.
- [Open ASR Leaderboard: Towards Reproducible and Transparent Multilingual and Long-Form Speech Recognition Evaluation](https://arxiv.org/abs/2510.06961) — Srivastav et al., 2025 (v4 2026). Trends: Conformer encoders + Transformer/LLM decoders most accurate, CTC/TDT fastest.
- [Qwen3-ASR Technical Report](https://arxiv.org/abs/2601.21337) — Qwen Team, 2026. LLM-based ASR for 52 languages and dialects, plus an LLM-based NAR forced aligner (11 languages).
- [Scaling Speech Technology to 1,000+ Languages](https://arxiv.org/abs/2305.13516) — Pratap et al., JMLR 2024. MMS.

## W12
- [X-Vectors: Robust DNN Embeddings for Speaker Recognition](https://doi.org/10.1109/ICASSP.2018.8461375) — Snyder et al., ICASSP 2018. Neural speaker embeddings.
- [ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation in TDNN Based Speaker Verification](https://arxiv.org/abs/2005.07143) — Desplanques et al., Interspeech 2020. The standard embedding network.
- [End-to-End Neural Speaker Diarization with Self-Attention](https://arxiv.org/abs/1909.06247) — Fujita et al., ASRU 2019. EEND.
- [Powerset Multi-class Cross Entropy Loss for Neural Speaker Diarization](https://arxiv.org/abs/2310.13025) — Plaquet & Bredin, Interspeech 2023. The pyannote 3.x segmentation loss.

## W13
- [Suppression of Acoustic Noise in Speech Using Spectral Subtraction](https://doi.org/10.1109/TASSP.1979.1163209) — S. Boll, IEEE TASSP 1979. Spectral subtraction.
- [Speech Enhancement Using a Minimum Mean-Square Error Short-Time Spectral Amplitude Estimator](https://doi.org/10.1109/TASSP.1984.1164453) — Ephraim & Malah, IEEE TASSP 1984. MMSE-STSA and decision-directed SNR.
- [Noise Power Spectral Density Estimation Based on Optimal Smoothing and Minimum Statistics](https://doi.org/10.1109/89.928915) — R. Martin, IEEE TSAP 2001. Noise tracking during speech.
- [SDR – Half-baked or Well Done?](https://arxiv.org/abs/1811.02508) — Le Roux et al., ICASSP 2019. SI-SDR.
- [An Algorithm for Intelligibility Prediction of Time–Frequency Weighted Noisy Speech](https://doi.org/10.1109/TASL.2011.2114881) — Taal et al., IEEE TASLP 2011. STOI.
- [DNSMOS: A Non-Intrusive Perceptual Objective Speech Quality Metric to Evaluate Noise Suppressors](https://arxiv.org/abs/2010.15258) — Reddy, Gopal & Cutler, ICASSP 2021. Reference-free MOS prediction.

## W14
- [High-Resolution Frequency-Wavenumber Spectrum Analysis](https://doi.org/10.1109/PROC.1969.7278) — J. Capon, Proceedings of the IEEE 1969. MVDR.
- [The Generalized Correlation Method for Estimation of Time Delay](https://doi.org/10.1109/TASSP.1976.1162830) — Knapp & Carter, IEEE TASSP 1976. GCC-PHAT.
- [Speech Dereverberation Based on Variance-Normalized Delayed Linear Prediction](https://doi.org/10.1109/TASL.2010.2052251) — Nakatani et al., IEEE TASLP 2010. WPE.
- [Neural Network Based Spectral Mask Estimation for Acoustic Beamforming](https://ris.uni-paderborn.de/record/11812) — Heymann, Drude & Haeb-Umbach, ICASSP 2016. Mask-based MVDR/GEV.
- [ICASSP 2021 Acoustic Echo Cancellation Challenge](https://arxiv.org/abs/2009.04972) — Sridhar et al., ICASSP 2021. Datasets and metrics for real-world AEC.

## W15
- [Supervised Speech Separation Based on Deep Learning: An Overview](https://arxiv.org/abs/1708.07524) — Wang & Chen, IEEE/ACM TASLP 2018. The map of DNN enhancement.
- [A Hybrid DSP/Deep Learning Approach to Real-Time Full-Band Speech Enhancement](https://arxiv.org/abs/1709.08243) — J.-M. Valin, MMSP 2018. RNNoise.
- [Phase-aware Speech Enhancement with Deep Complex U-Net](https://arxiv.org/abs/1903.03107) — Choi et al., ICLR 2019. DCUNet.
- [DCCRN: Deep Complex Convolution Recurrent Network for Phase-Aware Speech Enhancement](https://arxiv.org/abs/2008.00264) — Hu et al., Interspeech 2020. DNS 2020 real-time winner.
- [DeepFilterNet: Perceptually Motivated Real-Time Speech Enhancement](https://arxiv.org/abs/2305.08227) — Schröter et al., Interspeech 2023. ERB gains + deep filtering, real time.
- [The INTERSPEECH 2020 Deep Noise Suppression Challenge](https://arxiv.org/abs/2005.13981) — Reddy et al., Interspeech 2020. Data, metrics and real-time track.

## W16
- [Permutation Invariant Training of Deep Models for Speaker-Independent Multi-talker Speech Separation](https://arxiv.org/abs/1607.00325) — Yu et al., ICASSP 2017. PIT.
- [Conv-TasNet: Surpassing Ideal Time-Frequency Magnitude Masking for Speech Separation](https://arxiv.org/abs/1809.07454) — Luo & Mesgarani, IEEE/ACM TASLP 2019. Time-domain separation.
- [TF-GridNet: Integrating Full- and Sub-Band Modeling for Speech Separation](https://arxiv.org/abs/2211.12433) — Wang et al., IEEE/ACM TASLP 2023. State-of-the-art separation.
- [Speech Enhancement and Dereverberation with Diffusion-based Generative Models](https://arxiv.org/abs/2208.05830) — Richter et al., IEEE/ACM TASLP 2023. SGMSE+.
- [StoRM: A Diffusion-based Stochastic Regeneration Model for Speech Enhancement and Dereverberation](https://arxiv.org/abs/2212.11851) — Lemercier et al., IEEE/ACM TASLP 2023. Predictive + generative.
- [ICASSP 2026 URGENT Speech Enhancement Challenge](https://arxiv.org/abs/2601.13531) — Li et al., 2026. Universal SE, results and quality-assessment track.

## W17
- [The NAL-NL2 Prescription Procedure](https://doi.org/10.4081/audiores.2011.e24) — Keidser et al., Audiology Research 2011. How target gains for WDRC hearing aids are derived.
- [Tolerable Delay for Speech Production and Perception: Effects of Hearing Ability and Experience with Hearing Aids](https://doi.org/10.1080/14992027.2017.1367848) — Goehring et al., International Journal of Audiology 2018. Delay limits, building on Stone & Moore's series.
- [Fifty Years of Acoustic Feedback Control: State of the Art and Future Challenges](https://doi.org/10.1109/JPROC.2010.2090998) — van Waterschoot & Moonen, Proceedings of the IEEE 2011. Feedback cancellation, decorrelation and PEM.
- [The Hearing-Aid Speech Perception Index (HASPI) Version 2](https://doi.org/10.1016/j.specom.2020.05.001) — Kates & Arehart, Speech Communication 2021. Intelligibility prediction that takes the audiogram.
- [World Report on Hearing](https://www.who.int/publications/i/item/9789240020481) — World Health Organization, 2021 (report). Prevalence, causes and care of hearing loss.
- [Spheric Speech Clarity (Phonak Insight)](https://phonak.com/content/dam/phonak/fr/evidence-library/technical-paper/PH_Insight_SphericSpeechClarity_210x297_EN_028-2684-02_V1.00.pdf) — Hasemann & Krylova, Phonak 2024 (white paper). A DNN denoiser on a dedicated hearing-aid chip (vendor claims).

## W18
- [ITU-T P.863: Perceptual Objective Listening Quality Prediction (POLQA)](https://www.itu.int/rec/T-REC-P.863) — ITU-T, 2011–2018 (standard). The current full-reference listening-quality model.
- [ITU-T P.1110: Wideband Hands-Free Communication in Motor Vehicles](https://www.itu.int/rec/T-REC-P.1110) — ITU-T SG12, 2025 (standard). In-car wideband requirements and test methods (see also P.1100, P.1120, P.1130, P.1140, P.1150).
- [ITU-T P.56: Objective Measurement of Active Speech Level](https://www.itu.int/rec/T-REC-P.56) — ITU-T, 2011 (standard). How test-signal levels are normalised.
- [An Open Source Implementation of ITU-T Recommendation P.808 with Validation](https://arxiv.org/abs/2005.08138) — Naderi & Cutler, Interspeech 2020. Crowdsourced ACR tests done right.
- [DNSMOS P.835: A Non-Intrusive Perceptual Objective Speech Quality Metric to Evaluate Noise Suppressors](https://arxiv.org/abs/2110.01763) — Reddy, Gopal & Cutler, ICASSP 2022. SIG/BAK/OVRL prediction.
- [ITU-R BS.1534-3: Method for the Subjective Assessment of Intermediate Quality Level of Audio Systems (MUSHRA)](https://www.itu.int/rec/R-REC-BS.1534) — ITU-R, 2015 (standard). Hidden reference, anchors and post-screening.
- [Bootstrap Estimates for Confidence Intervals in ASR Performance Evaluation](https://doi.org/10.1109/ICASSP.2004.1326009) — Bisani & Ney, ICASSP 2004. Confidence intervals and paired tests for WER.
- [Navigating PESQ: Up-to-Date Versions and Open Implementations](https://arxiv.org/abs/2505.19760) — 2025. Why PESQ numbers differ between implementations, and its status after withdrawal.

## W19
- [Code-Excited Linear Prediction (CELP): High-Quality Speech at Very Low Bit Rates](https://doi.org/10.1109/ICASSP.1985.1168147) — Schroeder & Atal, ICASSP 1985. Analysis-by-synthesis with codebooks.
- [Overview of the EVS Codec Architecture](https://doi.org/10.1109/ICASSP.2015.7179063) — Dietz et al., ICASSP 2015. The switched ACELP/MDCT codec of VoLTE.
- [Definition of the Opus Audio Codec (RFC 6716)](https://www.rfc-editor.org/rfc/rfc6716) — Valin, Vos & Terriberry, IETF 2012. SILK + CELT, the WebRTC codec.
- [Opus 1.5 release demo](https://opus-codec.org/demo/opus-1.5/) — Xiph.Org, 2024 (blog). Deep PLC, DRED and LACE/NoLACE inside a compatible codec.
- [DRED: Deep REDundancy Coding of Speech Using a Rate-Distortion-Optimized Variational Autoencoder](https://arxiv.org/abs/2212.04453) — Valin et al., IEEE JSTSP 2024. Up to a second of learned redundancy per packet.
- [LPCNet: Improving Neural Speech Synthesis Through Linear Prediction](https://arxiv.org/abs/1810.11846) — Valin & Skoglund, ICASSP 2019. Neural synthesis cheap enough for phones; the basis of low-rate neural codecs.
- [INTERSPEECH 2022 Audio Deep Packet Loss Concealment Challenge](https://arxiv.org/abs/2204.05222) — Diener et al., Interspeech 2022. Real loss traces, PLCMOS and P.808 evaluation of neural PLC.

## W20
- [WaveNet: A Generative Model for Raw Audio](https://arxiv.org/abs/1609.03499) — van den Oord et al., 2016. Sample-level neural audio generation.
- [Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions](https://arxiv.org/abs/1712.05884) — Shen et al., ICASSP 2018. Tacotron 2.
- [FastSpeech 2: Fast and High-Quality End-to-End Text to Speech](https://arxiv.org/abs/2006.04558) — Ren et al., ICLR 2021. Durations, pitch, energy.
- [HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis](https://arxiv.org/abs/2010.05646) — Kong, Kim & Bae, NeurIPS 2020. The default vocoder.
- [Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech](https://arxiv.org/abs/2106.06103) — Kim, Kong & Son, ICML 2021. VITS.
- [Neural Codec Language Models are Zero-Shot Text to Speech Synthesizers](https://arxiv.org/abs/2301.02111) — Wang et al., 2023. VALL-E.
- [F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching](https://arxiv.org/abs/2410.06885) — Chen et al., 2024. Flow-matching TTS without a duration model.

## W21
- [Neural Discrete Representation Learning](https://arxiv.org/abs/1711.00937) — van den Oord, Vinyals & Kavukcuoglu, NeurIPS 2017. VQ-VAE.
- [SoundStream: An End-to-End Neural Audio Codec](https://arxiv.org/abs/2107.03312) — Zeghidour et al., IEEE/ACM TASLP 2022 (vol. 30). RVQ neural codec.
- [High Fidelity Neural Audio Compression](https://arxiv.org/abs/2210.13438) — Défossez et al., TMLR 2023. EnCodec.
- [High-Fidelity Audio Compression with Improved RVQGAN](https://arxiv.org/abs/2306.06546) — Kumar et al., NeurIPS 2023. DAC.
- [SpeechTokenizer: Unified Speech Tokenizer for Speech Large Language Models](https://arxiv.org/abs/2308.16692) — Zhang et al., ICLR 2024. Semantic distillation into RVQ.
- [Finite Scalar Quantization: VQ-VAE Made Simple](https://arxiv.org/abs/2309.15505) — Mentzer et al., ICLR 2024. FSQ.

## W22
- [SLURP: A Spoken Language Understanding Resource Package](https://arxiv.org/abs/2011.13205) — Bastianelli et al., EMNLP 2020. Home-assistant SLU benchmark with intents and entities.
- [SeamlessM4T: Massively Multilingual & Multimodal Machine Translation](https://arxiv.org/abs/2308.11596) — Seamless Communication (Meta), 2023. One model for S2TT, S2ST and ASR across ~100 languages.
- [STACL: Simultaneous Translation with Implicit Anticipation and Controllable Latency using Prefix-to-Prefix Framework](https://arxiv.org/abs/1810.08398) — Ma et al., ACL 2019. wait-k and Average Lagging.
- [ASVspoof 5: Crowdsourced Speech Data, Deepfakes, and Adversarial Attacks at Scale](https://arxiv.org/abs/2408.08739) — Wang et al., ASVspoof Workshop 2024. The current anti-spoofing benchmark.
- [AASIST: Audio Anti-Spoofing Using Integrated Spectro-Temporal Graph Attention Networks](https://arxiv.org/abs/2110.01200) — Jung et al., ICASSP 2022. A strong raw-waveform countermeasure.
- [Proactive Detection of Voice Cloning with Localized Watermarking](https://arxiv.org/abs/2401.17264) — San Roman et al. (AudioSeal), ICML 2024. Sample-level neural watermark detection.
- [Racial Disparities in Automated Speech Recognition](https://doi.org/10.1073/pnas.1915768117) — Koenecke et al., PNAS 2020. 0.35 vs 0.19 WER across five commercial systems.
- [Careless Whisper: Speech-to-Text Hallucination Harms](https://arxiv.org/abs/2402.08021) — Koenecke et al., FAccT 2024. Hallucinated phrases in ~1 % of transcriptions, more for aphasic speech.

## W23
- [On Generative Spoken Language Modeling from Raw Audio](https://arxiv.org/abs/2102.01192) — Lakhotia et al., TACL 2021. GSLM.
- [AudioLM: a Language Modeling Approach to Audio Generation](https://arxiv.org/abs/2209.03143) — Borsos et al., IEEE/ACM TASLP 2023. Semantic + acoustic tokens.
- [SALMONN: Towards Generic Hearing Abilities for Large Language Models](https://arxiv.org/abs/2310.13289) — Tang et al., ICLR 2024. Dual encoders + Q-Former + LLM.
- [Qwen2-Audio Technical Report](https://arxiv.org/abs/2407.10759) — Chu et al., 2024. Encoder + LLM, voice chat and analysis.
- [Kimi-Audio Technical Report](https://arxiv.org/abs/2504.18425) — KimiTeam, 2025. Universal audio foundation model.
- [Qwen3-Omni Technical Report](https://arxiv.org/abs/2509.17765) — Qwen Team, 2025. Omni-modal model with streaming speech output.
- [MMAU: A Massive Multi-Task Audio Understanding and Reasoning Benchmark](https://arxiv.org/abs/2410.19168) — Sakshi et al., ICLR 2025. Expert-level audio reasoning.
- [VoiceBench: Benchmarking LLM-Based Voice Assistants](https://arxiv.org/abs/2410.17196) — Chen et al., TACL 2026. Pipelines vs end-to-end voice assistants.

## W24
- [Moshi: a speech-text foundation model for real-time dialogue](https://arxiv.org/abs/2410.00037) — Défossez et al., Kyutai 2024. Full duplex, Mimi codec, inner monologue; 160 ms theoretical latency.
- [GPT-4o System Card](https://arxiv.org/abs/2410.21276) — OpenAI, 2024. Audio response latency and speech-to-speech risks.
- [LLaMA-Omni: Seamless Speech Interaction with Large Language Models](https://arxiv.org/abs/2409.06666) — Fang et al., ICLR 2025. Streaming speech decoder on an LLM; ~226 ms latency.
- [Qwen2.5-Omni Technical Report](https://arxiv.org/abs/2503.20215) — Qwen Team, 2025. Thinker–Talker architecture.
- [GLM-4-Voice: Towards Intelligent and Human-Like End-to-End Spoken Chatbot](https://arxiv.org/abs/2412.02612) — Zeng et al., 2024. 12.5 Hz speech tokens and interleaved pre-training.
- [ESPnet-SDS: Unified Toolkit and Demo for Spoken Dialogue Systems](https://arxiv.org/abs/2503.08533) — Arora et al., NAACL 2025 (demo). Cascaded vs end-to-end in one toolkit.
- [Full-Duplex-Bench: A Benchmark to Evaluate Full-duplex Spoken Dialogue Models on Turn-taking Capabilities](https://arxiv.org/abs/2503.04721) — Lin et al., ASRU 2025. Pause handling, backchannels, interruptions.
- [WildSpeech-Bench: Benchmarking End-to-End SpeechLLMs in the Wild](https://arxiv.org/abs/2506.21875) — Zhang et al. (Tencent WeChat AI), arXiv 2025. Real-world speech queries; naive pipeline comparable to several end-to-end models.
- [Timing in Turn-Taking and its Implications for Processing Models of Language](https://doi.org/10.3389/fpsyg.2015.00731) — Levinson & Torreira, Frontiers in Psychology 2015. Why ~200 ms gaps require prediction.

## W25
- [ITU-T G.114: One-way transmission time](https://www.itu.int/rec/T-REC-G.114) — ITU-T, 2003. The mouth-to-ear delay guidance for conversation.
- [Hello Edge: Keyword Spotting on Microcontrollers](https://arxiv.org/abs/1711.07128) — Zhang et al., 2017. KWS models sized for MCU memory and compute.
- [Oboe audio library](https://github.com/google/oboe) — Google, 2018–2026 (code). Low-latency audio on Android, with a guide to its latency sources.
- [Hey Siri: An On-device DNN-powered Voice Trigger for Apple's Personal Assistant](https://machinelearning.apple.com/research/hey-siri) — Apple Machine Learning Research, 2017 (blog). A multi-stage always-on cascade in production.

## W26
- [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877) — Jacob et al., CVPR 2018. The int8 inference scheme runtimes implement.
- [Distil-Whisper: Robust Knowledge Distillation via Large-Scale Pseudo Labelling](https://arxiv.org/abs/2311.00430) — Gandhi, von Platen & Rush, 2023. Shrinking Whisper's decoder.
- [DistilHuBERT: Speech Representation Learning by Layer-wise Distillation of Hidden-unit BERT](https://arxiv.org/abs/2110.01900) — Chang, Yang & Lee, ICASSP 2022. Compressing SSL encoders.
- [Moonshine: Speech Recognition for Live Transcription and Voice Commands](https://arxiv.org/abs/2410.15608) — Jeffries et al., 2024. An ASR model designed for edge devices.
- [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) — k2-fsa, 2023–2026 (code). Streaming ASR, VAD, KWS and TTS on Android, iOS and Raspberry Pi.
- [whisper.cpp](https://github.com/ggml-org/whisper.cpp) — G. Gerganov et al., 2022–2026 (code). Quantised Whisper on CPUs and phones.
