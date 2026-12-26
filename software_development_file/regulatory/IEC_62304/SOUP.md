# SOUP and tools

> IEC 62304 §5.3.3, §5.3.4, §7.1.3, §8.1.2. Scope: see [`../../README.md`](../../README.md). Version
> described: 0.1.0.
>
> Every item is pinned in a build file, and that build file is the source of truth: when this
> table and the build file disagree, the build file is right and this table has to be fixed.

## 1. SOUP in the delivered executable

| Item | Version | Licence | Pinned in | Used for | With the interface off |
|---|---|---|---|---|---|
| C++ standard library (libstdc++) | GCC 16.1.0 | GPL-3.0 with the GCC Runtime Library Exception | compiler | everything | present |
| [WebFront](https://github.com/BareNative/WebFront) | v1.7.0, commit `2c277b99` | Apache-2.0 OR CeCILL-B | `app/CMakeLists.txt` | serving the page and its bridge | absent |
| [stdnet](https://github.com/ambroise-leclerc/stdnet) | commit `8005774e` | Apache-2.0 with LLVM Exceptions | WebFront's `cmake/WebFrontDependencies.cmake` | WebFront's networking | absent |
| [stdexec](https://github.com/NVIDIA/stdexec) | commit `7df6de8e` | Apache-2.0 | stdnet's `CMakeLists.txt` | senders and receivers for stdnet | absent |
| [MuJoCo](https://github.com/google-deepmind/mujoco) | 4.2.0, the release archive for Linux on x86-64, SHA-256 `dcee29be…3152` | Apache-2.0 | `src/CMakeLists.txt` | simulating the arm that holds the probe (ADR-007) | present unless `WORLDBOLT_MUJOCO=OFF`; absent from the `gcc-headless` preset |

**What is asked of the SOUP (§5.3.3) and what it needs (§5.3.4).** WebFront must serve the embedded page on the loopback address, carry three functions with the
types of `InterfaceServer.cpp`, and refuse a bridge from another origin. Nothing else is asked of
it. It needs a C++23 compiler, threads and the loopback network interface; with the system
browser it needs a browser installed on the machine.

MuJoCo must compile the model of the arm, advance it by steps of 1 ms, and give the place and the
orientation of one site. Nothing else is asked of it: no contact, no rendering, no plugin. It is
a shared library with no dependency beyond the C library, and the executable does not start
without it. It ends the program on an error it holds fatal. Its third-party notices are in its
archive and were not reviewed here. **Gap.**

WebFront was upgraded from v1.6.0 to v1.7.0 on 2026-12-24. Its release notes were read: they
announce no breaking change and one change of behaviour, for the page of a secondary window, which
the workshop does not have. The commits it pins for stdnet and stdexec are the same. After the
upgrade the suite passed and the page was read from a browser: it connected and ran the stream at
its rate.

**Known anomalies that matter here (§7.1.3).**
- stdexec with GCC 16.1: internal compiler error when the including translation unit is compiled
  with C++ module support. Worked around by ADR-004.
- stdexec with GCC 16 at `-O2` and above: a `-Wstringop-overflow` report inside its task
  scheduler, which WebFront's own build keeps from being an error. Silenced for the one target
  that includes it. Whether it is a false positive has not been established here.
- WebFront, stdnet and stdexec publish no anomaly list that was reviewed for this version. **Gap.**
- MuJoCo's open issues were not reviewed for this version. **Gap.**

## 2. Software opened at run time

Not linked into the executable and not needed to start it. Opened by name when the probe or a
Vulkan backend asks.

| Item | Version observed | Licence | Used for | Recorded with a result |
|---|---|---|---|---|
| Vulkan loader (`libvulkan.so.1`) | 1.4.341 on the development machine | Apache-2.0 | Reaching the graphics drivers | no |
| Graphics drivers, as installed | RADV and llvmpipe of Mesa 26.2.4 on the development machine | each driver's own | Adapter properties; buffers and copies for the transfer probe; for the Vulkan backend, compiling the kernels for the adapter and running them | name and version are printed by `--probe`, and with every result computed on an adapter |

| GTK 4 and WebKitGTK 6 (`libwebkitgtk-6.0.so.4`, which brings GTK) | GTK 4.22.4 and WebKitGTK 2.52.6 on the development machine | LGPL-2.1-or-later (GTK); LGPL-2.1-or-later and BSD-2-Clause (WebKitGTK) | Opened by WebFront, only by `worldbolt --view` and `worldbolt-native-trial`: the windows, their renderer, the web view of the page | the version of GTK and its renderer are printed by every run that opens a window |

What is asked of them: Vulkan 1.1, buffers, memory mapping and buffer copies; for the backend,
compute pipelines from SPIR-V 1.3 modules, storage buffers, push constants and barriers: an
adapter older than Vulkan 1.1 is refused. A driver that lacks an extension is simply not asked the corresponding question.
To hand an image over, the backend asks a driver for `VK_KHR_external_memory_fd`,
`VK_EXT_external_memory_dma_buf`, `VK_KHR_image_format_list` and `VK_EXT_image_drm_format_modifier`,
and for `VK_EXT_queue_family_foreign` when it is there; without the first four it computes as
before and says why it cannot export. The licences of GTK and WebKitGTK are as their projects
state them; neither is distributed with the workshop.
Driver code runs inside the program with the user's rights. **A driver computes the results of the
Vulkan backend**: it compiles each kernel for its adapter and is free, within what Vulkan allows,
in the precision of `exp`, in whether a product and a sum are fused, and in what it does with
values too small to be normal floats. That is why the backend is tested against the reference on
every adapter of the machine that runs the tests (hazard H-22).

**Known anomaly that matters here.** RADV prints on the standard error that it is not a
conformant implementation for the Radeon AI PRO R9700; that warning is the driver's. The results
on that card are those of a driver that does not claim conformance.

## 3. SOUP in test executables only

| Item | Version | Licence | Pinned in | Used for |
|---|---|---|---|---|
| [SpecLab](https://github.com/Compliatory/SpecLab) | v0.5.0, commit `94db7dc3` | EUPL-1.2 | `tests/CMakeLists.txt` | Given/When/Then scenarios and their runner (ADR-008) |

## 4. Tools

Not part of the delivered software. A tool that can alter the result is assessed in the risk file.

| Tool | Version | Licence | Role | Can alter the result |
|---|---|---|---|---|
| GCC | 16.1.0 | GPL-3.0 | compiler | yes (accepted: single qualified version, ADR-002) |
| CMake | 4.2.3 locally, 4.3.6 in CI | BSD-3-Clause | build system | yes (range checked at configuration) |
| Ninja | distribution's | Apache-2.0 | build executor | no |
| [CPM.cmake](https://github.com/cpm-cmake/CPM.cmake) | 0.43.2, copied in `cmake/` | MIT | fetches pinned dependencies | yes (fetches by commit) |
| Vulkan headers | 1.4.341 locally; the distribution's `libvulkan-dev` in CI | Apache-2.0 OR MIT | types and constants of Vulkan, at build time only | no |
| `glslc` ([shaderc](https://github.com/google/shaderc)) | shaderc 2026.1 with glslang 16.1.0 locally; the distribution's `glslc` in CI | Apache-2.0 | compiles the kernels of the Vulkan backend to SPIR-V, at build time | yes: its output is what an adapter runs (hazard H-23). Not pinned: the version found is printed at configuration |
| Python with PyTorch and NumPy | PyTorch 2.13 (a ROCm build), NumPy 2.4 on the development machine | BSD-3-Clause | trained the weights of versions 1 to 3 of the patch predictor, outside the build. Nothing new is trained with them: since ADR-018 weights are trained by the workshop's own code | yes: they produced three configuration items. Checked by the golden example each of those files carries (ADR-013) |
| Python with `transformers`, PyTorch and `safetensors` | `transformers` 5.16.1, PyTorch 2.13 (a ROCm build) on the development machine | Apache-2.0, BSD-3-Clause | computed once, outside the build, the example of a published image encoder that the engine is compared with (`models/published/`, whose record says how); no code of the workshop uses them | no: nothing of them is built, linked or run by the workshop; what they gave is a file of 2,688 numbers whose provenance it states |
| Python, standard library only | 3.9 or later; 3.14 on the development machine | PSF-2.0 | running `tools/weights/worldbolt_weights.py`, outside the build | no: it fetches and describes files; what it fetches is checked against the digest its publisher gives |
| [cppmcache](https://github.com/ambroise-leclerc/cppmcache) | 0.8.0 or later; in CI the 0.8.0 release archive, pinned by its SHA-256 digest | GPL-3.0-or-later | compiler cache | yes (hazard H-07; off for releases, ADR-003) |

**Known anomalies of the tools that matter here.**
- GCC 16.1: internal compiler error on stdexec when C++ module support is on (ADR-004).
- GCC 16.1: the `target` attribute is refused in a module ("currently unsupported in modules"). The
  AVX2 kernels are therefore a translation unit of their own, compiled with `-mavx2 -mfma`.
- GCC 16.1: internal compiler error (`module_state::mangle`) in files importing a module whose
  interface declares comparison operators as defaulted friends, met in
  `worldbolt.compute.inventory`. Worked around by declaring them as members. The same form
  compiles in `worldbolt.core`; what distinguishes the two cases was not established.

## 5. Configuration items that are not code

| Item | Identity | Produced by |
|---|---|---|
| `models/patch-predictor-v1.safetensors` | SHA-256 `ad4fa03af5fa698c581aa43cc17d1e1e1384b127dcb7bbbfc9004b47247e9697` | `tools/train/train_patch_predictor.py`, 6,000 steps, on recordings of the synthetic source |
| `models/patch-predictor-v2.safetensors` | SHA-256 `161f3be32005a9e37db82ac2c9cd4273be5b55b5c5e7c3837709fcfecaa7a3b4` | the same tool, 24,000 steps, on recordings of the simulated source |
| `models/patch-predictor-v3.safetensors` | SHA-256 `f52e18f148cc626f468d4651cd5576570cdc2209958603f8defafd7d290e70cc` | the same tool, 24,000 steps, on recordings of the simulated and of the synthetic source |
| `models/patch-predictor-v4.safetensors` | SHA-256 `97ae5020598942ec1f7e55642fc2ced3f1e64bb7fe450e62c52eef9c943cdd5c` | `worldbolt-train`, the workshop's own trainer (ADR-018), 24,000 steps, seed 1, on 40 recordings of the simulated and of the synthetic source, of which 24 tell the motion of the probe |
| `models/patch-predictor-v5.safetensors` | SHA-256 `7bf5f2d69b92ff773b757815542d8fecf2a81832a857c2d7687f68862789ee98` | `worldbolt-train --loop`, the weights of step 2,000 of 24,000, chosen as a guide of the simulated arm among the steps that predict better than both persistences; seed 1, on 52 recordings of the simulated and of the synthetic source |
| `models/patch-predictor-v6.safetensors` | SHA-256 `c037b6995d08a90d4221724d1d82eb8abe8e292a875aa5f363fe38c637c75edf` | `worldbolt-train`, 24,000 steps, seed 1, the weights of the last step, on 88 recordings: the 40 of version 4 and 48 of other scenes of the simulated source, of which 40 tell the motion of the probe |
| `models/patch-predictor-v7.safetensors` | SHA-256 `42e638336e418f9b0f43ee290009b11b030a43089243f6bc37be209491531cbc` | `worldbolt-train --latent-steps 3`, 24,000 steps, seed 1, the weights of the last step, on the 88 recordings of version 6: the prediction trained three frames ahead in the latent space where the probe does not move |
| `models/restricted/patch-predictor-v8.safetensors` | SHA-256 `b5f5a4c3704928037903eb1a065164f4b00160043a7aa83cc630f966bf733bf9` | `worldbolt-train --choose-on`, 24,000 steps, seed 1, the candidate of the last step, on the 88 recordings of version 6 and 48 made from 8 sequences of a published set of acquired images, under CC BY 4.0: whoever made them is credited (`models/restricted/README.md`) |
| `models/restricted/patch-predictor-v9.safetensors` | SHA-256 `3050515476ae4fe842c5904e49a9ed93a6a7679ad7d80a770aadbf35ccbfb80e` | `worldbolt-train --from-filter --choose-on`, 24,000 steps, seed 1, the candidate of the last step, on the 136 recordings of version 8, under the same terms |

Weights published by others are not in this table: none is committed, and none is part of the
workshop. A file fetched by the weights tool is kept outside the repository with a record of its
repository, its revision, its digest and the licence its repository states (ADR-013).

## 6. Platform interfaces

Not SOUP and not tools: what the software asks of the system it runs on. They are inputs the
software trusts.

| Interface | Used by | For |
|---|---|---|
| CPUID and the extended control register | `worldbolt.compute.host` | Processor name, vector features, what the system saves |
| `/proc/meminfo`, `/sys/devices/system/cpu`, `/sys/devices/system/node` | `worldbolt.compute.host` | Memory, cores, caches, memory nodes |
| `stat`, `statfs`, `/sys/dev/block` | `worldbolt.compute.host` | The file system and the block device of a file |
| `open` with `O_DIRECT`, `pread` | `worldbolt.compute.links`, `worldbolt.compute.lanes` | Reads that bypass the page cache |
| `mmap` | `worldbolt.compute.lanes` | The mapping of a weights file, read only |
| `/sys/bus/pci/devices` | `worldbolt.compute.host` | The display adapters the kernel shows |
| `dlopen` | `worldbolt.compute.vulkan`, `worldbolt.compute.vulkan.backend` | Opening the Vulkan loader |

## 7. Adding or upgrading an item

1. Check its licence against ADR-001.
2. Pin it by commit in the build file and update the table above in the same commit.
3. Read its changes since the previous pin; record an anomaly that matters here.
4. If it can alter what the workshop measures or shows, add or update a hazard in the risk file.
