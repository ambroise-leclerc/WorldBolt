# Weights from elsewhere

`worldbolt_weights.py` finds, fetches and inspects weights published by others, and keeps a record
of where each file came from. It is a tool: nothing of it is in the workshop's executable. It needs
Python 3.9 or later and nothing else.

```bash
python3 tools/weights/worldbolt_weights.py search "ultrasound" --safetensors   # models on the Hugging Face Hub
python3 tools/weights/worldbolt_weights.py info facebook/dinov2-small          # files, licence, revision
python3 tools/weights/worldbolt_weights.py fetch facebook/dinov2-small model.safetensors
python3 tools/weights/worldbolt_weights.py catalogue                           # the models of the bibliography
python3 tools/weights/worldbolt_weights.py catalogue fetch vjepa2-vitl-fpc64-256
python3 tools/weights/worldbolt_weights.py catalogue decisions                 # each model for ultrasound: what was decided, and why
python3 tools/weights/worldbolt_weights.py inspect FILE                        # tensors, types, digest
python3 tools/weights/worldbolt_weights.py list                                # what was fetched so far
build-gcc/app/worldbolt --weights-info FILE                                    # the same question, asked of the engine
build-gcc/app/worldbolt --encoder-info FILE                                    # an image encoder: its plan on this machine
build-gcc/app/worldbolt --encoder-info FILE --encoder-video 16:256             # a video encoder: its plan for such a video
```

## What it does, and what it leaves to you

- **A fetched file goes under `.cache/weights/`, which Git ignores.** Weights from elsewhere are
  never committed ([ADR-013](../../docs/adr/ADR-013-weights-as-configuration-items.md)).
- **A file is pinned.** The tool asks the Hub which commit a repository is at, fetches the file of
  that commit, and compares its SHA-256 digest with the one the Hub gives. A file that differs is
  not kept.
- **Each file gets a `PROVENANCE.json` beside it**: repository, revision, size, digest, the licence
  the repository states, the day.
- **The licence printed is what the repository says of itself.** Reading it, and deciding what it
  allows, is yours. Two entries below state one licence on the Hub and another in their code
  repository; several state none. What a model was trained on can restrict its use further, and a
  model trained on images of patients can hold traces of them.
- **Only safetensors files are fetched unless you ask for more.** A safetensors file holds numbers
  and no code. The other formats (`.pt`, `.pth`, `.ckpt`, `.bin`) are serialised objects that can
  run code when a framework loads them: nothing in the workshop loads them, and `--all` fetches
  them at your own risk.
- **Requests go to huggingface.co with no account.** For a repository that asks for one, accept its
  terms on the Hub yourself and set `HF_TOKEN`; the tool never stores it.

## What the engine does with such a file

`worldbolt --weights-info FILE` describes a safetensors file from its header alone: its tensors,
their element types, what the engine reads of them. The engine reads tensors of 32-bit floats, and
of 16-bit floats (`F16`, `BF16`), which it widens without changing a value.

**Reading a file is not running a model.** The engine has the operations of the patch predictor
and, since the image encoder, the normalisation of rows and attention with several heads: no
convolution but one whose step is its size, which is a linear layer. Of the models below, two are
assembled from its bricks and compared with what their publishers' code gives: DINOv2 small, and
V-JEPA 2 ViT-L, its encoder and its predictor
([the examples and the figures](../../models/published/README.md)). What each other would need is
in its `operations` field, and the [roadmap](../../docs/roadmap.md) says in what order it comes
(track W).

Tried on 2026-12-24 with `facebook/dinov2-small`: fetched (84 MiB), its digest the one the Hub
gives; described by the engine as 223 tensors of 32-bit floats; read whole by the engine in 0.4 s.

## The catalogue

`catalogue.json` says where the weights of the models of [the bibliography](../../docs/bibliography.md)
are published. Each entry was read on the publisher's page or on the Hub on **2026-12-24**, and
says how (`verified`); those of the models for ultrasound were read again on 2026-12-26. `catalogue show ID` prints an entry whole, with its files, the licence
statement as written and the notes.

Of the 48 documents of the bibliography, 18 have public weights; the others are reviews and
theory, or models whose weights were not found.

**Open, in safetensors, from their authors, with a licence that does not forbid commercial use:**
`vjepa2-vitl-fpc64-256`, `vjepa2-vith-fpc64-256`, `vjepa2-vitg-fpc64-256`, `vjepa2-vitg-fpc64-384`, `vjepa2-vitl-fpc16-256-ssv2`, `vjepa2-vitg-fpc64-384-ssv2`, `vjepa2-vitl-fpc32-256-diving48`, `vjepa2-vitg-fpc32-384-diving48`, `dinov2-small`, `dinov2-base`.

**No world model and no general encoder for ultrasound is both permissively licensed and in
safetensors.** Models for one task are: classifiers of single images, and a generator of images.
Until 2026-12-26 this page said that there was none at all, which was wrong.

### Models for ultrasound: a decision for each

Taken on 2026-12-26, after the page, the licence and the README of each publisher were read again
(roadmap, W5). A decision here is about what the workshop does next: it does not say what a licence
allows you.

| Id | Decision | Why | What it would take |
|---|---|---|---|
| `usfm-safetensors-unofficial` | first candidate | The only general encoder of ultrasound images found in a format the engine reads. It is an image encoder, not a world model, and a port made by a third party. Both its card and the authors' repository state cc-by-nc-4.0. | A bias of attention that depends on the relative position of two patches, which the engine does not have; an example computed by the code its publisher names, to compare the engine with, and the port compared with the authors' file by whoever makes that example. The weights are fetched, never committed, and their terms are said wherever they are used. |
| `echojepa` | waits for a statement of its authors | The nearest to the subject: a video world model of the family the engine computes already (V-JEPA 2 ViT-L), trained on echocardiograms. But no licence is stated for the checkpoints themselves, the terms under which weights trained on MIMIC-IV-ECHO may be reused were not found, and the files are .pt. | The authors' licence for the checkpoints; a conversion to safetensors made outside the workshop, best by the authors; then the encoder that exists, compared with an example of theirs. Whether the files hold the predictor was not read. |
| `echofm` | waits for a statement of its authors | Two licences: cc-by-nc-4.0 on the Hub, "CC-BY-NC-ND 4.0" in the README of the code repository, which also prohibits commercial use of "models trained on outputs from the EchoFM model". The file is .pth. A masked autoencoder of video: it completes a clip, it does not predict the next images. | One licence, from the authors; and a file in safetensors published by them, since the second licence is one of those named "NoDerivatives". |
| `dreamreg-camus` | waits for a statement of its authors | A world model of ultrasound by its paper, but no licence is stated for the code or for the weights, and the file is .pth.tar. Its architecture was not read. | A licence, from the authors; a file in safetensors; then a reading of its architecture. |
| `dreamreg-muregpro` | waits for a statement of its authors | A world model of ultrasound by its paper, but no licence is stated for the code or for the weights, and the file is .pth.tar. Its architecture was not read. | A licence, from the authors; a file in safetensors; then a reading of its architecture. |
| `usfm` | not used | A .pth file, which nothing in the workshop loads. The same model is in safetensors, as a port. | Nothing here: see usfm-safetensors-unofficial. |
| `echo-clip` | not used | Two licences: mit on the Hub, the Cedars-Sinai "Academic Software License" in the authors' repository, which permits "academic or nonprofit researchers" only and prohibits "further transferring the Software". The file is a serialised object. It pairs images and text, and predicts nothing. | One licence, from the authors. |
| `echoprime` | not used | The Cedars-Sinai "Academic Software License" permits "academic or nonprofit researchers" only and prohibits "further transferring the Software -- including any derivatives". No file is in safetensors. It pairs videos and text, and predicts nothing. | Another licence, from the authors. |
| `lung-ultrasound-diffusion` | not used | It draws an image from noise and is given none: it predicts nothing of a sequence. What it was trained on is not stated. | A stated origin of its training images, and a use for such a model in the workshop. |
| `fetal-planes-swin` | not used | A classifier of single images: it names an anatomical plane and predicts nothing of a sequence. The terms of its training images were not read. | A use for a classifier in the workshop; the windowed attention of Swin, which the engine does not have. |
| `busi-siglip` | not used | A classifier of lesions: it predicts nothing of a sequence, and a diagnosis is not what the workshop is for (ADR-009). | Nothing: it is outside what the workshop does. |

The three last were found that day by seven searches of the Hub, among 140 models: the others in
safetensors are models of text, models of images whose repository states no licence,
states another, or is closed until its owner agrees, and adaptations of general models. They were not read one by one, and models
published elsewhere were not searched. **None of the eleven was run.**

### Models of the bibliography

| Id | Paper | Model | Where | Licence, as stated | Gated | safetensors |
|---|---|---|---|---|---|---|
| `dreamreg-camus` | Kang 2026 | DreamReg (CAMUS) | url: [link](https://drive.google.com/drive/folders/1JH3n3E-vQrpcjqjCx1qoYqdIov0nCWS-) | not stated | no | no |
| `dreamreg-muregpro` | Kang 2026 | DreamReg (mu-RegPro) | url: [link](https://drive.google.com/drive/folders/1fH5Xm7C3amK__xbLPid-Jmr43ZHdZmHG) | not stated | no | no |
| `chexworld` | Yue 2025 | CheXWorld (ViT-Base) | url: [link](https://drive.google.com/drive/folders/1XdmQaNo0U2ilDEGYnLRz39Eywkom13BP) | not stated | no | no |
| `gazeworld` | Li 2026 | GazeWorld | huggingface: `Levi980623/GazeWorld` | mit | no | no |
| `brain-jepa` | Dong 2024 | Brain-JEPA (ViT-B, 300 epochs) | url: [link](https://drive.google.com/drive/folders/1zoe5zjWkj2KY824XWTukrXxrMno2mlN5) | not stated | no | no |
| `brain-jepa-safetensors-unofficial` | Dong 2024 | Brain-JEPA (third-party safetensors conversion) | huggingface: `eugenehp/brainjepa` | mit (label set by the converter, not by the authors) | no | yes |
| `vjepa-v1` | V-JEPA 2024 | V-JEPA (ViT-L/16, ViT-H/16, ViT-H/16 384) | url: [link](https://dl.fbaipublicfiles.com/jepa/) | CC-BY-NC-4.0 (repository LICENSE: "Attribution-NonCommercial 4.0 In... | no | no |
| `vjepa2-vitl-fpc64-256` | Assran 2025 | V-JEPA 2 ViT-L/16, 64 frames, 256 px | huggingface: `facebook/vjepa2-vitl-fpc64-256` | mit | no | yes |
| `vjepa2-vith-fpc64-256` | Assran 2025 | V-JEPA 2 ViT-H/16, 64 frames, 256 px | huggingface: `facebook/vjepa2-vith-fpc64-256` | mit | no | yes |
| `vjepa2-vitg-fpc64-256` | Assran 2025 | V-JEPA 2 ViT-g/16, 64 frames, 256 px | huggingface: `facebook/vjepa2-vitg-fpc64-256` | apache-2.0 | no | yes |
| `vjepa2-vitg-fpc64-384` | Assran 2025 | V-JEPA 2 ViT-g/16, 64 frames, 384 px | huggingface: `facebook/vjepa2-vitg-fpc64-384` | apache-2.0 | no | yes |
| `vjepa2-vitl-fpc16-256-ssv2` | Assran 2025 | V-JEPA 2 ViT-L/16 fine-tuned on SSv2 | huggingface: `facebook/vjepa2-vitl-fpc16-256-ssv2` | mit | no | yes |
| `vjepa2-vitg-fpc64-384-ssv2` | Assran 2025 | V-JEPA 2 ViT-g/16 384 fine-tuned on SSv2 | huggingface: `facebook/vjepa2-vitg-fpc64-384-ssv2` | mit | no | yes |
| `vjepa2-vitl-fpc32-256-diving48` | Assran 2025 | V-JEPA 2 ViT-L/16 fine-tuned on Diving48 | huggingface: `facebook/vjepa2-vitl-fpc32-256-diving48` | mit | no | yes |
| `vjepa2-vitg-fpc32-384-diving48` | Assran 2025 | V-JEPA 2 ViT-g/16 384 fine-tuned on Diving48 | huggingface: `facebook/vjepa2-vitg-fpc32-384-diving48` | mit | no | yes |
| `vjepa2-direct` | Assran 2025 | V-JEPA 2 pretrained checkpoints (direct files) | url: [link](https://dl.fbaipublicfiles.com/vjepa2/) | MIT (repository LICENSE; "The majority of V-JEPA 2 is licensed unde... | no | no |
| `vjepa2-ac-vitg` | Assran 2025 | V-JEPA 2-AC (action-conditioned predictor, ViT-g) | url: [link](https://dl.fbaipublicfiles.com/vjepa2/) | MIT (repository LICENSE) | no | no |
| `h-jepa` | Zhang 2026 | H-JEPA (and HWM, LeWM baselines), 93 checkpoints | huggingface: `jepa-world-models/h-jepa` | mit | no | no |
| `psg-jepa-libero` | Yan 2026 | PSG-JEPA (LIBERO-Goal encoder + OFT head) | huggingface: `Haodong082399/PSG-JEPA-LIBERO` | mit | no | no |
| `jepa-anything` | Cui T. 2026 | JEPA-Anything task checkpoints (36 files) | huggingface: `Gen-Verse/jepa-anything` | apache-2.0 | no | no |
| `vla-jepa-official` | Sun 2026 | VLA-JEPA (Pretrain, LIBERO, SimplerEnv, Real-world) | huggingface: `ginwind/VLA-JEPA` | apache-2.0 | no | no |
| `vla-jepa-pretrain-lerobot` | Sun 2026 | VLA-JEPA Pretrain (LeRobot port) | huggingface: `lerobot/VLA-JEPA-Pretrain` | apache-2.0 | no | yes |
| `vla-jepa-libero-lerobot` | Sun 2026 | VLA-JEPA LIBERO (LeRobot port) | huggingface: `lerobot/VLA-JEPA-LIBERO` | apache-2.0 | no | yes |
| `vla-jepa-simplerenv-lerobot` | Sun 2026 | VLA-JEPA SimplerEnv (LeRobot port) | huggingface: `lerobot/VLA-JEPA-SimplerEnv` | apache-2.0 | no | yes |
| `jepa-wam` | Lin 2026 | JEPA-WAM (base VLM + LIBERO policy) | huggingface: `CokeAnd1ce/JEPA_WAM` | mit | no | no |
| `wa-jepa` | Wang X. 2026 | WA-JEPA (stage-2 checkpoint + stage-1 step 24000) | huggingface: `AFARI-Research/WA-JEPA` | apache-2.0 | no | no |
| `drive-jepa` | Wang L. 2026 | Drive-JEPA (agents + pretrained ViT-L encoder) | huggingface: `LinhanWang/Drive-JEPA` | cc0-1.0 | no | no |
| `vl-jepa-placeholder` | Chen D. 2026 | VL-JEPA (placeholder repos, no weights) | huggingface: `delong-chen/VL-JEPA` | fair-noncommercial-research-license | yes | no |
| `dseq-jepa` | He 2025 | DSeq-JEPA (ViT-B, ViT-H) | url: [link](https://drive.google.com/drive/folders/1a6HA5BKXohARqpP6BrRqgQhbWxyRFSJG) | MIT for the code repository; no separate statement for the weights | no | no |
| `nv-jepa-dna-dnabert2` | Larey 2026 | JEPA-DNA (DNABERT-2 backbone) | huggingface: `nvidia/NV-JEPA-DNA-DNABERT2` | other: nvidia-noncommercial-license (NVIDIA OneWay Noncommercial Li... | no | no |
| `nv-jepa-dna-ntv3` | Larey 2026 | JEPA-DNA (NTv3 backbone) | huggingface: `nvidia/NV-JEPA-DNA-NTv3` | other: nvidia-noncommercial-license (NVIDIA OneWay Noncommercial Li... | no | no |
| `nv-jepa-dna-hyenadna` | Larey 2026 | JEPA-DNA (HyenaDNA backbone) | huggingface: `nvidia/NV-JEPA-DNA-HyenaDNA` | other: nvidia-noncommercial-license (NVIDIA OneWay Noncommercial Li... | no | no |
| `models-genesis` | Zhou 2019 | Models Genesis (Genesis Chest CT, 3D U-Net) | huggingface: `MrGiovanni/ModelsGenesis` | CONFLICT: hub card metadata "apache-2.0"; GitHub LICENSE is the ASU... | no | no |
| `monet` | Kim 2023 | MONET (CLIP ViT-L/14, dermatology) | huggingface: `suinleelab/monet` | not stated in the hub card metadata; GitHub LICENSE: CC-BY-NC-SA-4.... | no | yes |
| `medversa` | Zhou H.-Y. 2024 | MedVersa | huggingface: `hyzhou/MedVersa` | Harvard "Non-Commercial Research Use Only Software License and Term... | yes | yes |

No public weights were found for: Yang 2025, MeWM (both entries): code only; Jiang 2024, Cardiac Copilot; Rapuri 2026, SAW; Bagatella 2026, TD-JEPA: code only; Chen D. 2026, VL-JEPA: the repositories found are empty and gated (see vl-jepa-placeholder); Huang 2026, LLM-JEPA: code only; Abdelfattah 2024, S-JEPA; Fei 2023, A-JEPA; Chen Z. 2022, masked image modelling for 3D medical images: the repository named in the paper was not found; Chen X. 2018.

### Other models, close to the subject

| Id | Paper | Model | Where | Licence, as stated | Gated | safetensors |
|---|---|---|---|---|---|---|
| `ijepa-vith14-1k` | - | I-JEPA ViT-H/14 (ImageNet-1k) | huggingface: `facebook/ijepa_vith14_1k` | cc-by-nc-4.0 | no | yes |
| `vjepa2.1-direct` | - | V-JEPA 2.1 (ViT-B/16, ViT-L/16, ViT-g/16, ViT-G/16, 384 px) | url: [link](https://dl.fbaipublicfiles.com/vjepa2/) | MIT (repository LICENSE) | no | no |
| `dinov2-small` | - | DINOv2 ViT-S/14 | huggingface: `facebook/dinov2-small` | apache-2.0 | no | yes |
| `dinov2-base` | - | DINOv2 ViT-B/14 | huggingface: `facebook/dinov2-base` | apache-2.0 | no | yes |
| `dinov3-vits16` | - | DINOv3 ViT-S/16 (LVD-1689M) | huggingface: `facebook/dinov3-vits16-pretrain-lvd1689m` | other: dinov3-license | yes | yes |
| `videomae-base` | - | VideoMAE base (self-supervised pretraining) | huggingface: `MCG-NJU/videomae-base` | cc-by-nc-4.0 | no | yes |
| `echojepa` | - | EchoJEPA-L (echocardiography, V-JEPA 2 / 2.1 based) | url: [link](https://drive.google.com/drive/folders/1RFEXMe8TTcABMBz4H_qtiLB43K9jD_lf) | no statement specific to the checkpoints; GitHub API reports Apache... | no | no |
| `echo-clip` | - | EchoCLIP (echocardiography image-text) | huggingface: `mkaichristensen/echo-clip` | CONFLICT: hub card metadata "mit"; GitHub LICENSE is the Cedars-Sin... | no | no |
| `echoprime` | - | EchoPrime (echocardiography video-text) | github: echonet/EchoPrime | Cedars-Sinai "Academic Software License" (academic or nonprofit res... | no | no |
| `usfm` | - | USFM (universal ultrasound foundation model) | url: [link](https://drive.google.com/file/d/1KRwXZgYterH895Z8EpXpR1L1eSMMJo4q/view) | CC-BY-NC-4.0 | no | no |
| `usfm-safetensors-unofficial` | - | USFM (third-party transformers port) | huggingface: `Larxel/USFM` | cc-by-nc-4.0 | no | yes |
| `echofm` | - | EchoFM (echocardiography video MAE, ViT-L) | huggingface: `sekeun/EchoFM` | CONFLICT: hub card metadata "cc-by-nc-4.0"; README of github.com/Sekeun... | no | no |
| `lung-ultrasound-diffusion` | - | UltraSound-lung (diffusion, example of a course) | huggingface: `Ketansomewhere/UltraSound-lung` | mit | no | yes |
| `fetal-planes-swin` | - | Classification of obstetric ultrasound planes (Swin-B) | huggingface: `Beijuka/ultrasound_plane_classification-swin-all-planes-class-weight-v1` | apache-2.0 | no | yes |
| `busi-siglip` | - | Classification of breast ultrasound (SigLIP 2, BUSI) | huggingface: `ghostsas001/busi-breast-ultrasound-siglip` | apache-2.0 | no | yes |

