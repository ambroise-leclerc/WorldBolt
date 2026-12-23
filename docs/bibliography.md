# Bibliography

The reading that WorldBolt starts from: 48 documents, sorted by subject. The articles themselves
are not in the repository (they are under their publishers' copyright); this page is their index.
Each line says what the document is, from its title page and abstract. It is a reading list, not a
systematic review: no document was appraised for quality, and several are preprints that have not
been peer reviewed.

## What the workshop takes from it

- **Evidence is the scarce resource.** The review by Fan et al. kept 300 sources and found 14 that
  met a strict empirical definition of a medical world model. A workshop for such models is
  therefore built around measurement: every prediction is scored against what was observed, and
  against reference predictors that learn nothing (ADR-005).
- **The model must not see what it is scored on.** VLA-JEPA calls it leakage-free prediction:
  future frames are targets, never inputs. The session enforces the same order at every step
  (ADR-005).
- **Ultrasound with an action is the closest published use case.** Cardiac Copilot guides a probe
  and DreamReg registers 2D slices under action-dependent acquisition. Both pair an image stream
  with a probe motion, which is why ultrasound is the first modality and a simulated probe holder
  the first robotic output (ADR-007).
- **Latent prediction, then action conditioning.** V-JEPA 2 pretrains without actions and adds a
  small amount of interaction data; H-JEPA, WA-JEPA and JEPA-WAM vary the same idea. The model
  interface stays in image space so that a latent predictor can be compared with any other
  (ADR-006).
- **Simulated is not synthetic.** Frangi et al. separate mechanistic simulation from data-driven
  synthesis. The workshop keeps the distinction in the provenance of every stream (ADR-010).
- **Reliability is measured after deployment too.** Drift monitoring (Merkow et al.), fairness
  under distribution shift (Yang et al.) and the COVID-19 record (Huang et al.) describe what a
  measure on one dataset does not show.

## World models in medicine

Work that predicts how a medical scene, a patient state or an examination evolves, often as a function of an action.

- **Fan W. et al. (2026).** *Medical world models in healthcare: capabilities, evidence, and trustworthy clinical translation.* arXiv:2607.25242v3. Review. Screens 1,455 records and keeps 300 sources, of which 14 meet a strict empirical definition of a medical world model; sets out the evidence a clinical claim needs.
- **Yang Y. et al. (2025).** *Medical World Model: Generative Simulation of Tumor Evolution for Treatment Planning.* ICCV 2025. MeWM: a vision-language policy model proposes treatments and a tumour generative model predicts the future state of the disease under each of them.
- **Yang Y. et al. (2025).** *Medical World Model: Generative Simulation of Tumor Evolution for Treatment Planning (preprint).* arXiv:2506.02327v1. Long version of the ICCV paper above, with its appendices.
- **Jiang H. et al. (2024).** *Cardiac Copilot: Automatic Probe Guidance for Echocardiography with World Model.* arXiv:2406.13165v2. Real-time guidance of the probe for freehand echocardiography by less experienced operators: the closest published use case to an ultrasound source coupled with a probe output.
- **Kang L. et al. (2026).** *DreamReg: Belief-Driven World Model for 2D-3D Ultrasound Registration.* arXiv:2606.18825v1. Treats the registration of intraoperative 2D slices to a preoperative 3D volume as the update of a latent belief over rigid transformations, under action-dependent acquisition and speckle.
- **Yue Y. et al. (2025).** *CheXWorld: Exploring Image World Modeling for Radiograph Representation Learning.* arXiv:2504.13820v1. Self-supervised representation learning for radiographs framed as world modelling.
- **Li Y. et al. (2026).** *A World Model of Radiologist Reading for Medical Image Representation Learning.* arXiv:2605.23992v1. GazeWorld: the image is the world and the radiologist's fixations are a trajectory; the model predicts the latent of the next fixated patch.
- **Rapuri S. et al. (2026).** *SAW: Toward a Surgical Action World Model via Controllable and Scalable Video Generation.* arXiv:2603.13024v1. Controllable generation of surgical action videos, aimed at data scarcity, rare events and the simulation-to-reality gap.
- **Dong Z. et al. (2024).** *Brain-JEPA: Brain Dynamics Foundation Model with Gradient Positioning and Spatiotemporal Masking.* NeurIPS 2024. A JEPA applied to brain activity time series, evaluated by fine-tuning and by linear probing.

## Joint-embedding predictive architectures and world models

The JEPA family: prediction in a latent space instead of pixel space, and its use as an action-conditioned world model.

- **Monemi M. et al. (2026).** *Tutorial on Joint Embedding Predictive Architectures (JEPA): Foundations, Applications, and Future Directions.* ACM Computing Surveys. Tutorial and survey: components of a JEPA (context and target, encoders, latent prediction, regularisation), applications by modality, planning with predictive world models.
- **Anonymous (ICLR 2024 submission) (2024).** *V-JEPA: Latent Video Prediction for Visual Representation Learning.* ICLR 2024 submission 3520. Self-supervised learning from video by predicting masked spatio-temporal regions in a learned representation space.
- **Assran M. et al. (2025).** *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning.* arXiv:2506.09985v1. Action-free pretraining on video followed by post-training on a small amount of interaction data, giving an action-conditioned predictor used for zero-shot planning.
- **Zhang W. et al. (2026).** *H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning.* arXiv:2610.06805v2. A hierarchy of action-conditioned JEPAs, each level predicting farther ahead in its own latent space; planning goes top-down.
- **Cui J. et al. (2026).** *A Generalization Theory for JEPA-Based World Models.* arXiv:2606.27014v2. Theory: relates the JEPA objective to a low-rank factorisation of an action-conditioned co-occurrence matrix.
- **Yan H. et al. (2026).** *Is Forward Prediction Enough? Physical State Grounding for JEPA World Models.* arXiv:2608.06799v1. PSG-JEPA: adds training objectives that ground latents in the robot's proprioceptive state; inference is unchanged.
- **Cui T. et al. (2026).** *JEPA-Anything: Learning Predictive Models across Different Worlds.* arXiv:2609.20800v1. A domain-agnostic JEPA framework evaluated across seven domains.
- **Sun J. et al. (2026).** *VLA-JEPA: Enhancing Vision-Language-Action Model with Latent World Model.* arXiv:2602.10098v2. Leakage-free state prediction: future frames are supervision targets only, never inputs of the predicting pathway.
- **Lin Y. et al. (2026).** *JEPA-WAM: Learning Vision-Language-Action Policies with Joint-Embedding World Modeling.* arXiv:2608.09381v1. A latent world-action model: keeps predictive world modelling without the cost of generating video.
- **Wang X. et al. (2026).** *WA-JEPA: Rethinking the Video JEPA Paradigm for World-Action Modeling in Autonomous Driving.* arXiv:2608.20974v2. Replaces V-JEPA's random masking by future-directed masking coupled with action, for planning.
- **Wang L. et al. (2026).** *Drive-JEPA: Video JEPA Meets Multimodal Trajectory Distillation for End-to-End Driving.* arXiv:2601.22032v2. V-JEPA pretraining combined with the distillation of several trajectories for driving.
- **Bagatella M. et al. (2026).** *TD-JEPA: Latent-predictive Representations for Zero-Shot Reinforcement Learning.* ICLR 2026. Temporal-difference learning of representations that predict long-term latent dynamics.
- **Chen D. et al. (2026).** *VL-JEPA: Joint Embedding Predictive Architecture for Vision-language.* ICLR 2026. Predicts continuous embeddings of the target text instead of generating tokens.
- **Huang H. et al. (2026).** *LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architectures.* ICLR 2026. A JEPA-style training objective for language models.
- **He X. et al. (2025).** *DSeq-JEPA: Discriminative Sequential Joint-Embedding Predictive Architecture.* arXiv:2511.17354v4. Orders the predictions of an image JEPA from primary to secondary regions.
- **Abdelfattah M., Alahi A. (2024).** *S-JEPA: A Joint Embedding Predictive Architecture for Skeletal Action Recognition.* Conference paper, 2024. Predicts the latent representations of the missing joints of a skeleton sequence.
- **Fei Z. et al. (2023).** *A-JEPA: Joint-Embedding Predictive Architecture Can Listen.* arXiv:2311.15830v3. The I-JEPA design applied to audio spectrograms.
- **Larey A. et al. (2026).** *JEPA-DNA: Grounding Genomic Foundation Models through Joint-Embedding Predictive Architectures.* arXiv:2602.17162v4. Adds a latent prediction objective to the generative training of genomic models.

## Foundation and large models for medical imaging

Pretraining at scale on medical images, and what adapting such models takes.

- **Zhou Z. et al. (2019).** *Models Genesis: Generic Autodidactic Models for 3D Medical Image Analysis.* MICCAI 2019. Self-supervised 3D pretraining with no manual labelling, as an alternative to transfer from 2D natural images.
- **Chen Z. et al. (2022).** *Masked Image Modeling Advances 3D Medical Image Analysis.* arXiv:2204.11716v2. Shows that masked image modelling also benefits 3D medical images.
- **Zhang S., Metaxas D. (2023).** *On the Challenges and Perspectives of Foundation Models for Medical Image Analysis.* arXiv:2306.05705v2. Position paper: the spectrum of medical foundation models, from general imaging models to modality- and organ-specific ones.
- **Azad B. et al. (2023).** *Foundational Models in Medical Imaging: A Comprehensive Survey and Future Vision.* arXiv:2310.18689v1. Survey of foundation models in medical imaging and of prompting at test time.
- **Kim C. et al. (2023).** *Fostering transparent medical image AI via an image-text foundation model grounded in medical literature.* medRxiv 2023.06.07.23291119. MONET: links images with text to produce dense concept annotations, for auditing data and models.
- **Wang D. et al. (2023).** *A Real-world Dataset and Benchmark For Foundation Model Adaptation in Medical Image Classification.* Scientific Data. A public dataset and benchmark of five clinical tasks for adapting foundation models with few samples.
- **Zhou H.-Y. et al. (2024).** *MedVersa: A Generalist Foundation Model for Medical Image Interpretation.* arXiv:2405.07988v2. A generalist model that combines vision and language inputs across interpretation tasks.
- **Lee J.-O. et al. (2025).** *Multimodal generative AI for interpreting 3D medical images and videos.* npj Digital Medicine. Perspective: treat 3D images as videos and apply video-text models to CT, MRI and procedure videos, with real-time assistance.
- **Bian Y. et al. (2025).** *Artificial intelligence in medical imaging: From task-specific models to large-scale foundation models.* Review article, The Chinese Medical Association, 2025. Review of the move from task-specific models to foundation models across modalities.
- **Fang M. et al. (2025).** *Large models in medical imaging: Advances and prospects.* Review article, The Chinese Medical Association, 2025. Review of large language, vision and multimodal models in medical imaging.

## Simulation, synthesis and generative modelling of medical images

How medical images are produced by models: the vocabulary and the limits.

- **Frangi A. F., Tsaftaris S. A., Prince J. L. (2018).** *Simulation and Synthesis in Medical Imaging.* IEEE Transactions on Medical Imaging 37(3). Editorial that defines simulation (mechanistic, hypothesis-driven) against synthesis (phenomenological, data-driven).
- **Chen X., Pawlowski N. et al. (2018).** *Deep Generative Models in the Real-World: An Open Challenge from Medical Imaging.* arXiv:1806.05452v1. Tests auto-encoder-based generative models on abnormality detection with public data.
- **Amini Z., Rabbani H. (2015).** *Classification of Medical Image Modeling Methods: A Review.* Draft. Classifies image models: spatial or transform domain; deterministic, stochastic, geometric or PDE-based.

## Interpretability, reliability and deployment

What a model must show before and after it reaches a clinical setting.

- **Huang S.-C. et al. (2022).** *Developing medical imaging AI for emerging infectious diseases.* Nature Communications. Of several hundred imaging models built for COVID-19, very few were fit for deployment; recommendations by development stage.
- **Yang Y. et al. (2024).** *The limits of fair medical imaging AI in real-world generalization.* Nature Medicine. Studies how far models use demographic encodings and what that does to fairness in and out of distribution.
- **Wang A. Q. et al. (2024).** *A Framework for Interpretability in Machine Learning for Medical Imaging.* IEEE Access. Formalises the goals and the elements of interpretability for medical imaging models.
- **Merkow J. et al. (2026).** *Scalable drift monitoring in medical imaging AI.* npj Digital Medicine. MMC+: a modular framework for continuous monitoring of input drift, built on CheXstray.
- **Marey A. et al. (2026).** *A perspective on AI implementation in medical imaging in LMICs: challenges, priorities, and strategies.* European Radiology. Barriers to adoption in low- and middle-income countries and a roadmap, from an expert workshop and a scoping review.

## Background on medical imaging

General references on modalities and on classical image analysis.

- **Erickson B. J. et al. (2017).** *Machine Learning for Medical Imaging.* RadioGraphics. Educational review of machine learning methods and of their usual pitfalls.
- **Kashyap R. (2019).** *Medical Imaging Importance in the Real World.* Book chapter. Review of segmentation methods: clustering, histogram, edge, variational and level-set based.
- **Ganguly D. et al. (2010).** *Medical Imaging: A Review.* SUComS 2010, CCIS 78, pp. 504-516. Overview of imaging modalities and of their role in diagnosis.
