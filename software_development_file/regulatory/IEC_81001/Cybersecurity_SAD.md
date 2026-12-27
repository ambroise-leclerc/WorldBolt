# Security architecture

> IEC 81001-5-1. Scope: see [`../../README.md`](../../README.md). Version described: 0.1.0.
>
> No secure development process has been run: no threat modelling session, no security testing,
> no fuzzing. This file records the security-relevant architecture as it is.

## 1. Context of use

A program run by one user on their own workstation. It is not a network service, holds no
credential and stores no personal data of its own. It reads files the user names and, with the
interface, opens one network port on the local machine.

## 2. Assets

| Asset | Why it matters |
|---|---|
| The user's machine and account | The program runs with the user's rights |
| Real volumes a user brings, and recordings made from them | May be personal data concerning health |
| The integrity of what is measured and shown | It is the purpose of the workshop |

## 3. Interfaces and trust boundaries

| Interface | Direction | Trust | Protection |
|---|---|---|---|
| Command line | in | The user | Parsed strictly; anything unknown is refused |
| `.wbrec` file read by a replay | in | **Untrusted** | Signature checked; every size bounded before allocation; frames checked for length (ADR-011) |
| NIfTI volume read by a source | in | **Untrusted**, and possibly personal data | Dimensions, data type and position of the voxels checked against the size of the file before any voxel is read; no text of the file is read (ADR-014) |
| DICOM file, or folder of DICOM files, read by a source | in | **Untrusted**, and personal data | Every length checked against the file before it is used; nesting of sequences bounded; a kept value bounded in size; transfer syntax, depth and sizes checked before a pixel is read. A folder is listed, not walked into; at most 100,000 files |
| PNG image, or folder of them, read by a source | in | **Untrusted**, and possibly personal data | Every length and the check of every part verified before the part is used; the size declared compared with what the compressed bytes could stand for before anything is held for it; no text of the file is kept. A folder is listed, not walked into; at most 100,000 files of at most 1 GiB, one held at a time (ADR-023) |
| Images of a camera | in | The kernel and the camera, a USB device most often; **personal data** possibly | Opened only when named. The size of each image is compared with its buffer and with the format before a pixel is read; an image the driver marks as damaged is not used. The name the camera gives itself is bounded, and shown as it is (ADR-024) |
| Serial port of a real arm | out, then in | The arm, or whatever is at the port: **untrusted** | Opened only when named, with the user's rights, and refused to who opens it after; a program of another user that had it open before is not seen (H-86). Five questions can be written to it and nothing else (ADR-025, ADR-026). What comes back is bounded, 1,024 bytes a line and 64 lines an answer, waited for a limited time, shown with every byte that is no plain character replaced, and only three numbers of it are interpreted |
| Input of `worldbolt-arm`, the program that moves an arm | in | Whoever starts it, with the user's rights: **it is not known to be a person** | Not built by default. Four words are understood, and any other stops it; a line is bounded. What is asked is held by the limits. The window starts it from the path it was given, and joins it by two files no other program has; whoever starts it otherwise is not checked (H-91). Its port is opened as the one above, and seven kinds of lines can be written to it |
| Program named by `--arm-program`, and what it says | out, then in | The user, who names it: **it is run with their rights**, whatever it is | Started only when a person arms the arm in the window, never looked for, and not checked to be `worldbolt-arm`. Its lines are kept in the record as they come and only a few are interpreted; nothing it says makes the window arm or ask a move |
| Weights file read by a learned model | in | **Untrusted** | Header bounded; offsets and sizes checked; unknown element types refused; values only ever used as numbers (ADR-013) |
| Requests of the weights tool to the Hugging Face Hub | out, then in | The Hub, over HTTPS | Made by a tool, never by the executable. No account and nothing about the user is sent; a token is sent only if the user set `HF_TOKEN`, and only to the Hub. What comes back is JSON read by the standard library, and files that are kept only when their digest matches |
| `.wbrec` file written by a recording | out | - | Written where the user says; replaces an existing file without asking |
| HTTP and WebSocket port of the interface | in | Local machine only | Loopback address; WebFront refuses a bridge whose origin is not the one it listens on; a content security policy is set by WebFront |
| Bridge functions | in | The page | Three functions; `restart` accepts two literal values and refuses others |
| File named by `--probe-read` | in | The user | Opened read-only with the user's rights, read directly and through its mapping; never written; its content is not interpreted, only timed and compared with itself |
| `/proc`, `/sys`, CPUID | in | The system | Trusted; values are parsed strictly and an unreadable one is left absent |
| Vulkan loader and graphics drivers | in and out | The system's installed software | Opened by the fixed name `libvulkan.so.1` through the system's search path, only when the probe runs or a model is computed with `--backend vulkan`; their code then runs in the program with the user's rights. The backend gives the driver kernels built from the project's own sources, never code read from a file at run time |
| GTK 4 and WebKitGTK 6, opened by the native window | in and out | The system's installed software | Opened by WebFront by their fixed names, only by `worldbolt --view` and `worldbolt-native-trial`; their code then runs in the program with the user's rights. The web view loads the page the program serves on the loopback address, on a port the system chooses, with WebFront's proof that the view is the program's own; its functions give the rows, captions, controls and charts the window shows; the two that change something, using a control and keeping the places of the panels, answer only the view the program mounted, not a browser that reaches the port |
| Images handed to the display by the native window | out | The compositor of the session | A descriptor of memory of the adapter (DMA-BUF) is given to GTK, which gives it to the compositor: they can read the image, which holds the frames of the session. With a real source these are real images: whoever can read the screen can read them, as with any window. The descriptor stays the program's and is closed with the backend |
| `worldbolt/window-places` in the user's configuration | in and out | The user's own file, and what a page sends | Read at start and rewritten when a panel is moved, by `worldbolt --view` only. A line is kept only if it is printable, on one line and at most 4,096 characters; at most eight are kept; the text is given back to the page and never interpreted by the program. The file is written whole beside itself, then put in its place |
| Dependencies fetched at configuration | in | Their publishers | Pinned by commit (SOUP list) |
| MuJoCo, fetched at configuration as a binary | in | Its publisher | Pinned by version; the SHA-256 digest of the archive is checked before it is unpacked; linked, so its code runs in the program with the user's rights |

## 4. Threats considered

| Threat | Answer | Residual |
|---|---|---|
| A crafted recording crashes the program or exhausts memory | Bounded sizes and checked reads (hazard H-08) | Not fuzzed |
| A crafted weights file crashes the program, exhausts memory or steers the computation | Checked reader (hazard H-13). Weights are numbers: the format carries no code, unlike serialised objects of training frameworks | Not fuzzed; the file is read whole in memory |
| A fetched file is not the one its publisher published, or carries code | The digest the Hub gives is checked before a file is kept; only safetensors files are fetched by default and read by the engine (hazards H-35, H-36) | A publisher's own file can be hostile in what it makes a model compute; the reader is not fuzzed |
| A crafted DICOM file crashes the program, exhausts memory or makes it read outside the file | Checked reader (ADR-015): lengths against the file, sixteen levels of nesting, values of at most 1024 bytes, frames of at most 8192 pixels a side | Not fuzzed. The reader was exercised on files it built and on one real header |
| A crafted PNG file crashes the program, exhausts memory or makes it read outside the file | Checked reader (ADR-023): refused when cut at any byte and with any one bit changed, on an image made by another program (SRC-PNG-002); images of at most 8192 pixels a side | Not fuzzed |
| A web page on another origin drives the workshop through the open port | Origin check by WebFront, observed during integration: a page loaded under another host name failed to connect (ADR-004) | Relies on the pinned WebFront; no test here |
| Another local user or process connects to the port | None: no authentication | Accepted for a single-user workstation; stated in the README |
| A dependency is replaced upstream | Pins are commit hashes | The first fetch trusts the hosting platform; there is no vendored copy or checksum of an archive |
| A compiler cache serves a tampered object | No remote cache is configured (ADR-003) | A local cache directory writable by others would be a problem |
| A library placed on the search path is loaded in place of the Vulkan loader | The name is fixed and no directory is added to the search path by the program | Whoever controls the user's library path controls what is loaded, as for any program |
| Recordings of real data are left on disk | None in the software: `*.wbrec` is in `.gitignore` so that one is not committed by accident | The user is responsible for where recordings go |

## 5. Security of the development environment

- After the initial commit, changes reach the default branch through pull requests. This is a
  practice: no branch protection rule enforces it.
- CI runs with read-only permissions on the repository's contents and pins the actions it uses by
  commit.
- No secret is needed to build or test.

## 6. Vulnerability handling

See `SECURITY.md` at the root of the repository. There is no supported release yet: fixes go to
the default branch.

## 7. Planned interfaces that will widen this analysis

The compute engine (ADR-006, ADR-012) will open optional vendor runtimes at run time and stream
large weights. None of that exists yet. Each arrives with its row in sections 3 and 4, and none may ask for
elevated privileges.

## 8. Not done

Threat modelling with a method, static analysis beyond compiler warnings, fuzzing of the recording
reader, dependency vulnerability scanning, a software bill of materials generated by the build.
