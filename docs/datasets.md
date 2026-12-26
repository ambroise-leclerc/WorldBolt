# Data sets that could improve the training

A survey, made on **2026-12-24**, of data that can be downloaded and that could be added to the
recordings the patch predictor is trained on. Today those recordings come from the workshop's own
synthetic and simulated sources ([models](../models/README.md)): no acquired image.

> **How to read this page.** Nothing here was downloaded, and no agreement was accepted. Each line
> says what the page of the data set stated on that day. "Read: primary" means the licence was read
> on the publisher's own page; "secondary", on a copy or a mirror; "unverified", not at all. **A
> licence quoted here is a quotation, not a permission**: read it before using a set, and read it
> again if weights trained on it are to be committed (ADR-013). No licence read that day says in so
> many words whether a model trained on the data may be distributed. Every clinical set is someone's
> examination, even de-identified: none of it belongs in the repository.

The survey was a delegated search over 34 sets. Six of its statements were checked again
against the publishers' interfaces (the Zenodo records 7740734, 11178509 and 17659415, and the
Hugging Face repositories of Open-H-Embodiment, Open-H-RF and EchoXFlow): licence, access and size
agreed.

## What is missing today, and what could fill it

The predictor learns from a simulated pulsating cavity seen by a linear probe that moves sideways.
Three things are missing: real speckle and anatomy, real probe motion paired with images, and real
periodic motion of tissue.

| Order | Set | Why | What it costs |
|---|---|---|---|
| 1 | **Freehand ultrasound without external trackers** (Zenodo 7740734), then TUS-REC2024 | Real B-mode frames with a tracked pose for every frame. Its 228 sequences are `.mha` files; the two that were read are compressed (2026-12-26). The anatomy is a forearm, so the image moves because the probe does: the cleanest test of a model that is told the action | 8.5 GB under CC BY 4.0 for the first. TUS-REC2024 is 89 GB under CC BY-NC-SA 4.0, with a policy that forbids commercial use |
| 2 | **Open-H-Embodiment**, its `Ultrasound/` folder | The only source found with ultrasound video paired with the state and the actions of a robot, at scale, under CC BY 4.0; its card names world models as an intended use | Video is MP4, so lossy; the actions come in several conventions that must be mapped to the workshop's arm |
| 3 | **Open-H-RF**, subset `tue-carotid` | A pulsating vessel under a linear probe, as raw channel data: the real counterpart of the simulated source. It lets the physics of the simulation be compared with a measurement before anything is learned | About 5 GB a file, and a beamforming step |
| 4 | **EchoXFlow** | The largest echocardiography video set that needs no registration: 26,356 B-mode recordings with ECG | CC BY-NC-SA 4.0: weights trained on it would have to be kept apart from weights meant for release. A decision to take first |
| 5 | **PhysioNet gastric cine loops**, **ThrombUS+** | Small, CC BY 4.0. The gastric set (1.3 GB, healthy volunteers) is the lowest-risk real video to build the import path with; ThrombUS+ is the only open set already in DICOM | The gastric set is 480 MP4 and 242 PNG files, by the list of digests its publisher gives (read on 2026-12-26): the workshop reads neither. The pixel format of ThrombUS+ was not checked against the workshop's DICOM reader |

**To avoid for now:** the EchoNet family (a personal agreement, no redistribution, no derivative
works); MIMIC-IV-ECHO (personal credentialing, access that cannot be shared); CLUST (use limited
to its challenge); sets whose licences are mixed, missing or forbid derivatives (COVIDx-US, POCUS,
COVID-BLUES, BUV, UFUV); still images (Unity, TMED-2); and any copy of a restricted set re-uploaded
by a third party under a more permissive tag: the tag is not the owner's.

**To settle before training on any of it:**
- **Lossy video.** Most video sets are MP4 or AVI: a predictor trained on them learns the codec
  with the speckle. The codec belongs in the provenance of a stream.
- **A strong trivial reference.** Consecutive frames are nearly the same: persistence is compared
  on every real set, as on the simulated one.
- **Split by subject**, never by clip: several sets hold many clips of one person.
- **Formats.** The workshop reads its own recordings, NIfTI-1, uncompressed monochrome DICOM, PNG
  images of greys ([ADR-023](adr/ADR-023-png-images.md)), and MetaImage sequences, compressed or not, whose elements follow their header (`.mha`,
  [ADR-019](adr/ADR-019-metaimage-sequences.md)): one whose elements are in another file is not
  read. HDF5 and MP4 need a converter that does not exist yet
  ([roadmap](roadmap.md), track D). Of this survey, two sequences of
  the forearm set were read, and no set whole.

## Sequences that come with the motion of the probe

| Set | What it is | Sequences | Access | Licence, as stated | Size | Read |
|---|---|---|---|---|---|---|
| [Open-H-Embodiment, Ultrasound part (SonATA, IT2S, Ultra...](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Open-H-Embodiment) | B-mode ultrasound video (plus externa...; abdomen, thyroid and arm phantoms (So... | yes | Direct open download, no login (gated: False). Sub-folders can be f... | CC BY 4.0 | 4.5 TB for the whole collection... | primary |
| [TUS-REC2024 (Trackerless 3D Freehand Ultrasound Reconst...](https://zenodo.org/records/11178509) | 2D B-mode, curvilinear probe (Ultraso...; forearm (left and right), in vivo vol... | yes | Direct open download from Zenodo (training and validation). Test se... | CC BY-NC-SA 4.0 (Zenodo licence field) plus a data usage ... | Part 1 43.38 GB, part 2 40.38 G... | primary |
| [Freehand ultrasound without external trackers (UCL fore...](https://zenodo.org/records/7740734) | 2D B-mode, curvilinear probe (Ultraso...; forearm, 19 volunteers | yes | Direct open download from Zenodo. | CC BY 4.0 | 8.50 GB | primary |
| [UltraBones100k](https://huggingface.co/datasets/luohwu/UltraBones100k) | 2D B-mode (tracked), plus CT-derived ...; tibia, fibula, foot; 14 cadaveric spe... | yes | Direct open download, no login (gated: False). | CC BY 4.0 | about 40 GB (card); 41.6 GB stored | primary |
| [SonoGym LeRobot dataset (simulation)](https://huggingface.co/datasets/yunkao/SonoGym_lerobot_dataset) | simulated B-mode (physics-based and g...; spine (lumbar vertebrae), simulated p... | yes | Direct open download, no login. | CC BY 4.0 | 34.3 GB stored | primary |

## Other sets

| Set | What it is | Sequences | Access | Licence, as stated | Size | Read |
|---|---|---|---|---|---|---|
| [FPUS23 (fetus phantom)](https://github.com/bharathprabakaran/FPUS23) | 2D B-mode; fetus phantom | no | Direct link to Google Drive from the README. | not stated for the data (repository licence: MIT, per Git... | not stated | primary |
| [EchoXFlow](https://huggingface.co/datasets/Ahus-AIM/EchoXFlow) | 2D and 3D B-mode, M-mode, colour / ti...; heart (transthoracic), routine care, ... | yes | Direct open download, no login (gated: False). | CC BY-NC-SA 4.0 | 921 GB stored (original reposit... | primary |
| [CAMUS](https://www.creatis.insa-lyon.fr/Challenge/camus/) | 2D B-mode, GE Vivid E95, M5S probe; heart, apical 2CH and 4CH | yes | Official platform: could not be opened today (site did not answer f... | CC BY-NC-SA 4.0 (as recorded by the mirrors) | 3.8 GB (NIfTI mirror); 137.6 GB... | secondary |
| [EchoNet-Dynamic](https://echonet.github.io/dynamic/) | 2D B-mode; heart, apical 4-chamber | yes | Free registration on the Stanford AIMI portal and acceptance of the... | Stanford University School of Medicine EchoNet-Dynamic Da... | not stated on the page | primary |
| [EchoNet-Pediatric](https://echonet.github.io/pediatric/) | 2D B-mode; heart, children 0-18 years, A4C and PSAX | yes | Free registration and acceptance of the Research Use Agreement, per... | Stanford University School of Medicine EchoNet-Pediatric ... | not stated on the page | primary |
| [EchoNet-LVH](https://echonet.github.io/lvh/) | 2D B-mode; heart, parasternal long axis | yes | Free registration and acceptance of the Research Use Agreement, per... | Stanford University School of Medicine EchoNet-LVH Datase... | not stated on the page | primary |
| [MIMIC-IV-ECHO](https://physionet.org/content/mimic-iv-echo/) | 2D echo cine (GE Vivid E90 / E95 / S7...; heart, transthoracic, many views per ... | yes | Credentialed access: PhysioNet credentialing, required training (CI... | PhysioNet Credentialed Health Data License 1.5.0 | not stated on the page | primary |
| [HMC-QU](https://www.kaggle.com/datasets/aysendegerli/hmcqu-dataset) | 2D B-mode (Philips, GE Vivid); heart, apical 4-chamber and 2-chamber | yes | Unclear: the Kaggle description says "For access to the dataset, pl... | CC BY-NC-SA 3.0 IGO (Kaggle licence field) | 171 MB reported by the Kaggle A... | primary |
| [CardiacUDC (CardiacUDA)](https://www.kaggle.com/datasets/xiaoweixumedicalai/cardiacudc-dataset) | 2D B-mode (Philips, Hitachi); heart: parasternal LV long axis, pulm... | yes | Kaggle account needed to download (free registration). | CC BY-NC 4.0 (Kaggle licence field) | 4.5 GB | primary |
| [EchoNet-Synthetic](https://huggingface.co/datasets/HReynaud/EchoNet-Synthetic-v1) | generated 2D B-mode video; heart, apical 4-chamber (the Hub repo... | yes | Direct open download, no login. | Apache-2.0 (Hub card); the GitHub repository has no licen... | 6.9 GB | primary |
| [TMED-2 (Tufts Medical Echocardiogram Dataset)](https://tmed.cs.tufts.edu/tmed_v2.html) | 2D B-mode stills; heart (PLAX, PSAX, A2C, A4C, other) | no | could not verify: the site's access page now only says to contact t... | could not verify | not stated | primary |
| [Unity Imaging echocardiography dataset](https://data.unityimaging.net/) | 2D B-mode images with keypoint labels; heart (PLAX and apical views) | no | Direct open download links on the page. | CC BY-NC-ND 4.0 (datasets); CC BY 4.0 (their trained weig... | not stated | primary |
| [Point-of-Care Gastric Ultrasound in Healthy Volunteers ...](https://physionet.org/content/gastric-ultrasound/1.0.0/) | 2D B-mode, Esaote MyLab A70, curvilin...; stomach (antrum), with liver, aorta a... | yes | Direct open download. | Creative Commons Attribution 4.0 International Public Lic... | 1.3 GB | primary |
| [ThrombUS+ Ultrasound Dataset #1 (compression ultrasound...](https://zenodo.org/records/17659415) | 2D B-mode cine, conventional machines...; common femoral, great saphenous, femo... | yes | Direct open download from Zenodo. | CC BY 4.0 | 9.73 GB (training), 2.5 GB (tes... | primary |
| [ACOUSLIC-AI (blind-sweep prenatal ultrasound)](https://zenodo.org/records/12697994) | 2D B-mode sweeps; fetal abdomen | yes | Direct open download from Zenodo (training set). | CC BY-NC-SA 4.0 | 38.03 GB | primary |
| [Maternal-Fetal Ultrasound Video Dataset for intrapartum...](https://zenodo.org/records/17655183) | 2D B-mode video, multi-centre, multi-...; fetal head and pubic symphysis | yes | Direct open download from Zenodo. | CC BY 4.0 | 1.08 GB | primary |
| [BUV (breast ultrasound video, CVA-Net)](https://github.com/jhl-Det/CVA-Net) | 2D B-mode video; breast | yes | Direct links to Google Drive / Baidu in the README. | not stated for the data (GitHub reports a licence file it... | not stated | primary |
| [UFUV (uterine fibroid ultrasound video)](https://huggingface.co/datasets/huihuixu/uterine_fibroid_ultrasound_video_segmentation) | 2D B-mode video; uterus | yes | Direct open download, no login. | MIT (Hub card tag) | 1.59 GB | primary |
| [COVIDx-US](https://github.com/nrc-cnrc/COVID-US) | 2D B-mode video, convex and linear pr...; lung | yes | Open: the repository holds scripts; the user downloads the videos f... | AGPL-3.0 for the project, per the README (GitHub detects ... | not stated | primary |
| [POCUS lung ultrasound dataset (covid19_ultrasound) and ...](https://github.com/jannisborn/covid19_ultrasound) | 2D B-mode video (COVID-BLUES: Philips...; lung | yes | Direct open download from GitHub. Part of POCUS must be fetched by ... | COVID-BLUES: CC BY-NC-ND 4.0. POCUS: licence recorded per... | not stated | primary |
| [ERDES (ocular ultrasound clips)](https://zenodo.org/records/18644370) | 2D B-mode video; eye | yes | Direct open download from Zenodo. | CC BY 4.0 | 1.94 GB | primary |
| [CLUST (Challenge on Liver Ultrasound Tracking, 2014/2015)](https://clust.ethz.ch/) | 2D and 3D B-mode over time; liver under respiratory motion | yes | Username and password by request from an institutional e-mail addre... | Challenge rules (no open licence) | not stated | primary |
| [usliverseq (ETH 2D liver sequences, the open subset nam...](https://caim.research.it.uu.se/clust/partOfImages.html) | 2D B-mode (Siemens Antares, CH4-1, pe...; liver, healthy volunteers | yes | Direct open download link on the CLUST page. | not stated | not stated on the page (a re-en... | primary |
| [Biceps brachii myotendinous junction ultrasound videos](https://zenodo.org/records/7081639) | 2D B-mode video; upper arm, muscle-tendon junction | yes | Direct open download from Zenodo. | CC BY 4.0 | 27.34 GB | primary |
| [Open-H-RF](https://huggingface.co/datasets/nvidia/Open-H-RF) | RF / channel data (plane wave, focuse...; many: carotid, heart, liver, muscle, ... | yes | Direct open download, no login (gated: False); sub-folders can be f... | CC BY 4.0 | 39.07 TB in total; single files... | primary |
| [PICMUS (Plane-wave Imaging Challenge in Medical UltraSo...](https://www.creatis.insa-lyon.fr/Challenge/IEEE_IUS_2016/) | plane-wave RF and IQ channel data, Ve...; simulated and physical phantoms; in-v... | no | Official download page: seen only as an Internet Archive snapshot (... | 'free of use' with citation (as quoted by the zea copy; H... | 5.2 GB (zea copy) | secondary |
| [CUBDL (Challenge on Ultrasound Beamforming with Deep Le...](https://ieee-dataport.org/competitions/challenge-ultrasound-beamforming-deep-learning-cubdl) | ultrasound channel data; not stated on the page read (details ... | no | Agreement: "If you agree to abide by all terms in the CUBDL Data Re... | CUBDL Data Release Agreement (text not read) | not stated | unverified |
| [Plane-wave speed-of-sound inversion simulations (k-Wave)](https://huggingface.co/datasets/laughingrice/Ultrasound_planewave_sos_inversion) | simulated plane-wave channel data, 12...; random synthetic media (ellipses and ... | no | Direct open download, no login. | MIT (Hub card tag) | 248 GB stored | primary |
| [Photorealistic synthetic echo videos with reference mot...](https://arxiv.org/abs/2605.28697) | simulated 2D B-mode video with motion...; heart | yes | could not verify: only the abstract was read; no download address f... | could not verify | could not verify | unverified |

## Bringing a set in

The workshop fetches nothing (ADR-020). Whoever may use a set fetches it, into a folder, and
writes a manifest: the name and the version of the set, where it was fetched from, its licence
as its publisher stated it and the day that was read, what that licence limits, and for each
file its path, its SHA-256 and its modality. The fields of a line are separated by a tab:

```text
WBDATASET 1
n	Name of the set
v	v1.2
u	https://example.org/the-set
l	CC BY-NC-SA 4.0
c	attribution, non-commercial, share-alike
r	2026-12-25
o	real
f	loops/first.mha	<64 digits>	ultrasound
z	9
```

The line `c` holds the words of [ADR-022](adr/ADR-022-weights-under-restricted-terms.md), or `none`.
It may be left out: the licence is then said, everywhere, to be one to read. Each recording keeps
these terms, and weights trained on it state them.

A line `s` with the word `png`, before the files, states that the PNG images of each folder are the frames of one
sequence, in the order the manifest names them. `--describe` writes it from `--series png`, with the images in the
order of their names. It is for whoever knows the set to say: without it PNG images are left out.

A line `i`, before the files, gives the part of each image to bring in, in pixels: its first column, its first
row, its width and its height. `--describe` writes it from `--region "COLUMN ROW WIDTH HEIGHT"`. It leaves out the black
border of a scanner, or gives frames of the size of the others to a training.

A tracked set may have one more line, before its files, for the calibration of its probe: `p`, the name
of the tool the tracker follows, the seconds from a frame to its pose, and twelve numbers, three rows of
four, that take a pixel (column, row, 0, 1) to the frame of the tool in millimetres
([ADR-019](adr/ADR-019-metaimage-sequences.md), point 9). `--describe` writes it from `--probe "TOOL DELAY
N1 ... N12"`. Read which axis of the image the publisher calls the first: the forearm set gives the rows
first. The recordings then tell a model how far the probe went along the rows of its image, and the index
says what of the motion they do not tell.

```bash
build-gcc/app/worldbolt-data --describe set.wbset --from fetched --name "Name of the set" --set-version v1.2 \
    --address https://example.org/the-set --licence "CC BY-NC-SA 4.0" --licence-read 2026-12-25 \
    --limits "attribution, non-commercial, share-alike" --origin real --modality ultrasound
build-gcc/app/worldbolt-data set.wbset --from fetched --into recordings
```

The first command writes the manifest: it finds the sequences and their digests, and states of the
set what it is told. Every file is checked against its digest before anything is written. Each sequence becomes a
recording whose stream names its set, its version and its licence as stated, and an index says
what each recording was made from and what was lost on the way. Only MetaImage sequences are
read, compressed or not (ADR-019). **No set of this page was imported whole**: fourteen sequences
of the forearm set were, with the motion of their probe ([what the models made of them](../models/README.md#on-acquired-images)), and the tool was tried on
files built for it.

## What could not be verified

- The sites of CREATIS did not answer: the licence of CAMUS was read on mirrors only, and that of
  PICMUS on a copy.
- The agreement of CUBDL was not opened; the access terms of TMED-2 could not be read.
- The download sizes and formats of the EchoNet sets, behind a portal that needs a browser.
- The inner file formats of several archives, and the pixel format of the ThrombUS+ DICOM files.
- Whether one subset of Open-H was recorded on phantoms or on people.
