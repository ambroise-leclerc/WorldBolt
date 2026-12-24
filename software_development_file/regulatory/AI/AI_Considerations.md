# What learned models add

> Scope: see [`../../README.md`](../../README.md). Version described: 0.1.0.
>
> The workshop contains one learned model, the patch predictor (section 5). This document records
> what each learned model has to answer in the other documents of the file. It
> refers to Regulation (EU) 2024/1689 and to BS/AAMI 34971:2023, the guidance on applying
> ISO 14971 to machine learning; neither was read clause by clause for this note.

## 1. Status

A research workshop with no intended medical purpose is not a medical device (ADR-009). The same
record applies to the AI regulation as the author reads it: a tool used for research and not
placed on the market for a medical purpose is not a high-risk AI system of that regulation. This
is a reading, not an opinion from a lawyer or an authority.

## 2. Questions each learned model will have to answer

| Question | Where the answer will be recorded |
|---|---|
| Which file is the model, exactly? (digest, source, licence of the weights) | SOUP list; printed with every result |
| What was it trained on, and can that data overlap what it is evaluated on here? | This document, one section per model |
| With which plan, backends and precisions was a result computed, and how far is it from the reference? | Stated with every result; SRS requirements REQ-MOD-06, REQ-MOD-07 and REQ-MOD-12 |
| How does it compare with the reference predictors on the same stream? | Reported by the workshop (ADR-005) |
| What does it do on data unlike its training data (another modality, another geometry, noise)? | Scenarios on purpose-built streams; risk file |
| Is a weights file trusted input? (No: REQ-MOD-08) | Security file; risk file |
| What is shown to the user about the model's identity and limits? | Usability file |

## 3. What the present design already settles

- **No leakage by construction.** A model is scored on a frame before it observes it (ADR-005,
  hazard H-02).
- **A baseline is always present** (hazard H-03).
- **Data is labelled by origin** (ADR-010), so results on synthetic, simulated and real data
  cannot be pooled by accident.
- **The same frames can be replayed** through any model (ADR-011).

## 4. What it does not settle

- Measures of clinical relevance. Mean squared error rewards blur.
- Evaluation across subgroups, sites or devices; the bibliography's work on fairness and on drift
  shows why a single figure on a single dataset is not enough.
- Training. Models are trained elsewhere and their weights imported (ADR-006); the workshop
  records nothing about that process itself.
- Reproducibility across backends. The compute engine of ADR-006 trades it for flexibility on
  purpose: results agree within stated tolerances, not bit for bit.
- Data governance for real data: consent, de-identification, retention. The workshop now reads
  real volumes (ADR-014) and does nothing about any of these.

## 5. Patch predictor, version 1

| Question | Answer |
|---|---|
| Which file? | `models/patch-predictor-v1.safetensors`, SHA-256 `ad4fa03a…e9697` (full digest in `models/README.md`); EUPL-1.2 (ADR-013) |
| What is it? | A latent predictor per patch of 8 x 8 pixels with a decoder of the change, about 95,000 weights (`src/models/Learned.cppm`) |
| Trained on what? | Recordings of the workshop's synthetic ultrasound source, seeds 1 to 8, 200 frames each, 128 x 128. No acquired image, no patient data |
| Can training and evaluation data overlap? | Evaluation uses seed 100, which was not used for training. The digests of the training and validation recordings are in the file's metadata |
| Does the engine compute what was trained? | On the golden example, to within 1.0e-6 per pixel; over the validation stream, the same mean squared error to six digits |
| Reproducible? | The engine's result is, on one build. The training is not: it ran on a graphics card and another run gives other weights |
| Against the reference predictors? | Mean squared error 0.001818 against 0.002837 for persistence and 0.004073 for linear extrapolation, 200 frames of seed 100 |
| On data unlike its training data? | One try, on a synthetic volume of a growing sphere read slice by slice (64 x 64, 40 slices): mean squared error 0.0188 against 0.0130 for persistence. **It did worse than repeating the last slice.** Sides that are not multiples of 8 are refused. On a real image, nothing is known |
| Failure modes observed | A first version decoded the whole patch and scored worse than persistence (0.0064). The reference backend takes about 24 ms a step, with no margin at 30 frames per second; the AVX2 backend about 7 ms, the Vulkan backend on the development machine's card 1 to 2 ms |
| Does the backend change the result? | AVX2 against the reference: at most 4.8e-7 on a pixel over five steps. Vulkan against the reference: at most 9.5e-7 on a card and 7.8e-7 on a software adapter. The same mean squared error to six digits on all of them |
| What the user is shown | The model's name, the first digits of the digest, the backend, the precision and the identity of the plan, in the page and in the command line's summary; how the plan was chosen, in the summary only |

## 6. Patch predictor, versions 2 and 3

The same architecture and training tool as version 1; what differs is the data and the length of
the training. Figures and method are in [`models/README.md`](../../../models/README.md).

| Question | Answer |
|---|---|
| Which files? | `models/patch-predictor-v2.safetensors`, SHA-256 `161f3be3…a3b4`; `models/patch-predictor-v3.safetensors`, SHA-256 `f52e18f1…70cc`; EUPL-1.2 |
| Trained on what? | Version 2: recordings of the simulated source (ADR-016), seeds 1 to 8, probe still and probe swept. Version 3: those, and the recordings of the synthetic source version 1 used. No acquired image, no patient data. Each file names its streams in its metadata |
| Can training and evaluation data overlap? | Evaluation uses seeds 100 and 101, which no training used. The seeds change the scatterers and the noise, not the scene: the same cavity, the same probe |
| Does the engine compute what was trained? | On the golden example of each file, to within 1.9e-6 on a pixel |
| Reproducible? | Observed: the same recordings and seed on the same machine wrote the same file twice. Not designed, and not claimed elsewhere |
| Against the reference predictors? | On the simulated source, 200 frames: 0.0025 (v2) and 0.0028 (v3) against 0.0040 for persistence. On the synthetic source: 0.0018 for v3 against 0.0028 |
| On data unlike its training data? | **Version 2 on the synthetic source: 0.087 against 0.0028 for persistence, thirty times worse than doing nothing.** A model of this size trained on one source has learned that source |
| By what it is used for? | Guiding the simulated arm, the best of them equals persistence (0.20 mm against 0.19 mm) and none beats it. A trial trained four times less long had a lower image error than persistence and was a worse guide than it (0.72 mm): the image error did not show it (hazard H-33) |
| What is not known | How much of the gain in image error is a smoother image. Anything about another scene, another probe, or an acquired image |

