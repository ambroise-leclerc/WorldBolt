# ADR-012: Placement by measurement: inventory, links, executors and execution plans

## Status
Accepted (2026-12-23). It completes ADR-006. Nothing of what it decides is implemented at this
date.

## Context
ADR-006 gives WorldBolt its own compute engine and a list of backends, and treats the backend as
one choice per run. That is not enough. A model does not always fit in one memory, and a machine
is not one device: it is a processor with its vector units, host memory, one or several graphics
cards each behind its own link, and a disk the weights come from. Where each weight lives and
where each part of the computation runs decides whether a model is usable at all, and what
decides it is how fast bytes actually move between those places on that machine.

[LocalMind](https://github.com/BareNative/LocalMind), an inference engine by the same author for
large language models, was built on that observation. Its decision records, read on 2026-12-23,
report among others:

- **Data sheets do not describe a machine.** A PCIe link falls back to 2.5 GT/s at rest, a card
  sits behind its own switch, a disk reads small blocks differently from a sequential stream
  (LocalMind ADR 0003).
- **A disk goes to sleep.** On one NVMe disk, bursts separated by 5 ms or more read at 2.0 to
  2.5 GB/s against 4.7 to 5.4 GB/s without the pause (ADR 0027 on keeping the disk awake).
- **An obvious fast path can cost more than it saves.** Importing host memory into Vulkan avoided
  a copy and made every submission pay about 13 ms per GiB imported on one card and driver
  (ADR 0051). `io_uring` brought no gain over a thread pool for that workload (ADR 0049).
- **Unified memory is one reserve.** On a 16 GB Apple M2, where the card's cache, the trunk and
  the arena of weights read from disk draw from the same memory, the default plan generated 0.12
  to 0.43 token per second; keeping 1 GiB for that arena before filling the card's share gave
  0.84 to 0.91 (ADR 0027 on the arena in unified memory).
- **The same card appears several times.** The kernel and each Vulkan driver show it; adding up
  what is visible counts shared heaps more than once (ADR 0044, ADR 0037).
- **A link has a direction, a transfer size and a load** (ADR 0047), and the throughput of one
  kernel in isolation predicts a model's throughput poorly (ADR 0037).

These figures belong to another workload, a mixture of experts read sparsely from disk, and to the
machines they were measured on. WorldBolt takes from them the questions to ask and the shape of
the interfaces, not the numbers. World models add constraints of their own: a source that
delivers frames at a fixed rate, rollouts over many steps, and soon an action loop (ADR-007).

The machines the workshop has to serve include discrete cards (a Radeon AI PRO R9700 today),
several cards in one machine, and unified-memory architectures such as Apple Silicon and AMD
Strix Halo, where the processor and the graphics processor draw from the same memory.

## Medical Device Considerations
- **A result depends on its plan.** Splitting a computation across executors and precisions
  changes its arithmetic (ADR-006). A result therefore names the plan it was computed with, and
  two results from different plans are comparable only within the tolerances of ADR-006. To be
  added to the risk file with the engine.
- **Latency becomes a property of a plan.** When a model drives an action loop (ADR-007), a
  prediction that arrives late is a hazard of its own, to be analysed then. The plan is where the
  latency of a step can be estimated and measured.
- **IEC 62304 (SOUP).** Graphics drivers, and vendor runtimes when one is used, are software the
  result depends on and the project does not control. They are opened at run time, never linked,
  and their identity and version are recorded in the inventory and with every result.
- **IEC 81001-5-1.** Probes read the hardware and write to scratch storage; direct reads bypass
  the page cache; vendor runtimes are loaded by name from the system. None of this may ask for
  elevated privileges, and a capability that would need them is reported as unavailable.
- This engine is not a device engine (ADR-006): a plan chosen by measurement on each machine is
  the opposite of a fixed, verified configuration.

## Decision
The engine separates **what a model computes** from **where and how it is computed on a given
machine**. Five interfaces carry that separation. They are fixed before the first learned model,
because adding ownership and placement to a tensor afterwards would reshape every operation;
their implementations arrive one by one, each with the model that needs it.

1. **Inventory.** The engine enumerates the machine and keeps each *view* as the interface that
   gave it: the operating system, each Vulkan driver, later each vendor runtime. A pure function
   groups the views into *executors* and *memory domains*.
   - Processor: cores, caches, memory nodes, and the vector units actually present with their
     limits (width, half-precision conversion, integer dot products), detected and not assumed.
   - Memory domains: host memory, the memory of each discrete card, and for unified-memory
     machines one shared domain that several executors draw from. An integrated adapter draws
     from the host domain. A discrete card does not become unified because an integrated adapter
     accompanies it.
   - Accelerators: each card is one executor however many drivers show it. Two views are merged
     only on evidence (the same bus address, or the same identifier from two different drivers).
     Views that can be neither merged nor told apart are kept and never used together. The memory
     of a card is the largest its views announce, never their sum.
   - Storage: the device and file system of each weights file, and whether direct reads are
     accepted.
2. **Links.** A link goes from one memory domain to another: storage to host, host to a card, a
   card to host, host to host, and card to card as a relay through the host unless a direct route
   is proven. Each link is **measured on the machine**, by transfer size and under load, and keeps
   its median and its 95th percentile. Probes are part of the workshop (`worldbolt --probe`);
   their results are stored with the identity of what was measured. **What is not measured is
   unknown**: neither a data sheet, nor the other direction, nor an idle measure stands in for it.
   *What is stored, since 2026-12-24:* a link measured for the view of the machine is kept in the
   user's cache under the digest of the machine as its system and its drivers show it, of the
   start of the system, of the link, and of how it was measured: it is kept until the system is
   started again. It is used again while those are the same, shown with its
   day and as kept, and made again when they are not or when it is asked. A kept measure is still
   a measure: nothing is estimated. The time of a whole step, on which a plan is preferred, is
   never kept. A measure under load is kept the same way *(2026-12-25)*, with the load and its number
   of threads in its identity: it is used again under that load only. The links a plan relies on
   and those of the probe are not stored.
3. **Executors.** A backend of ADR-006 is an executor. It announces the *segments* it accepts (a
   run of operations taken together, not one operation at a time, so that the cost of going back
   and forth is visible), the precisions it supports, the memory domain its operands must be in,
   and what it has measured of its own throughput on them. Vendor runtimes (CUDA, HIP, Metal) are
   optional executors **opened at run time**: neither the build nor the start of the program
   changes for a machine that does not have them, and a missing one gives a reason, not a failure.
4. **Execution plan.** A model is a program of bricks that names no device. A plan, made for one
   machine and one load, says where each weight tensor or part of one lives, which executor runs
   each segment, which transfers happen on which links and in which order, and what each memory
   domain holds: weights, staging buffers and state, each real allocation counted once. A plan is
   data: it is printed, stored, compared and replayed. A budget the driver does not give is kept
   as unknown and bounded by an allocation that is actually obtained, never assumed.
5. **Weight streaming.** Weights reach memory through a *read lane*: a request names an aligned
   range of a file, a destination and a ticket, and receives exactly one completion. The memory
   mapping of the file is the reference lane. Direct reads, and each operating system's fast path
   for large contiguous reads, are other lanes behind the same interface, **adopted on a
   measurement and not on a reputation**. The imported form of a model lays out what is read
   together as one aligned, contiguous range.

Three rules hold across them:

6. **The reference stays.** The scalar backend with memory-mapped weights and a plan of one
   executor is always available, and every other plan is compared with it (ADR-006, point 4).
7. **Every result names its plan**, with the backends, precisions and weights digest ADR-006
   already asks for. This replaces point 6 of ADR-006, which spoke of one backend per run.
8. **Implementation follows need** (ADR-006, point 7): the inventory of the host and plans of one
   executor come with the first tensor; card views and host-to-card links with the Vulkan
   executor; read lanes other than the mapping when a model does not fit in host memory; plans
   across several executors and several cards when a measured case asks for them.

Running one model across several machines is not decided here.

*(added on 2026-12-25)* **The image encoder is planned as the patch predictor is.** What it asks
is traced, a plan is made on each backend the machine offers, and the backend is chosen on the
measured time of one whole encoding of an image (`worldbolt --encoder-info`). An encoding takes
seconds where a step of the patch predictor takes milliseconds: it is timed once, not nine times,
and each backend alone, its encoder given back before the next is made. An encoding that has not
ended after twenty times the shortest whole encoding so far is told to stop, and is given up when
its block ends: until then it did the work of any encoding, so that what is known of it is that
its whole encoding takes longer than that. A backend given up is never chosen.

*(added on 2026-12-25)* **A link has a figure under load, and it is another figure.** The probe
measures each link between memories a second time while every logical processor but one computes
(`--probe --under-load`): a load of the workshop's own, threads that each add up the products of
two arrays of a million floats. On the development machine, 24 logical processors and one card,
one transfer at a time, median of 9 passes:

| Link | Transfer | At rest | While 23 other threads compute |
|---|---|---|---|
| Host memory to host memory | 256 KiB | 50.1 GiB/s | 3.9 GiB/s |
| | 64 MiB | 10.9 GiB/s | 0.7 GiB/s |
| Host memory to the card | 256 KiB | 1.8 GiB/s | 0.4 GiB/s |
| | 64 MiB | 6.5 GiB/s | 0.8 GiB/s |
| The card to host memory | 64 MiB | 6.3 GiB/s | 0.6 GiB/s |

A copy of 64 MiB is fifteen times slower, a transfer to the card eight times. That is one load on
one machine, chosen to fill the processor and its memory, and no model of the workshop does that
today: it says how far a figure at rest can be from a machine at work, not what a session gets.
No plan uses a measure under load: a plan is preferred on the measured time of a whole step,
which is under the load of that step and of no other.

*(added on 2026-12-25)* **A model can be computed by two executors, and it is not yet a plan.**
The image encoder takes a second backend for its blocks from a given one on. Each block's weights
are placed where it is computed, and at each image the tokens are fetched from the first backend
and placed on the second: a transfer that is asked for, counted by the backend that makes it. On
the development machine, the published encoder of 12 blocks, an image of 518 x 518, one encoding
after one that was not timed (`--encoder-info ... --backend FIRST --encoder-split N:SECOND`):

| Computed by | One image |
|---|---|
| The card alone | 0.160 s |
| The AVX2 backend alone | 4.636 s |
| 11 blocks on the card, 1 on AVX2 | 0.545 s |
| 6 blocks on the card, 6 on AVX2 | 2.511 s |
| 6 blocks on AVX2, 6 on the card | 2.331 s |
| 6 blocks on the card, 6 on the reference | 19.210 s |

The tokens that cross are 2.0 MiB, which the card says it brought back, and the tokens of a split
are within 3.2e-05 of those of the card alone. A split costs what its slower half costs: the
transfer is not what is paid here. This model fits the card, so nothing is gained, and that is
not what a split is for. What is missing for a plan across executors: a model that does not fit
one memory, a place to split chosen on a measure and not on the command line, and a plan that
states each transfer as it states the transfers of a step today.

*(added on 2026-12-25)* **Where to split is chosen on a measure, under a budget.** The first
backend is allowed so many bytes, as if its memory held no more (`--encoder-within MIB:BACKEND`).
Every number of blocks on it is considered: what the weights it would be given put over the budget
alone is not made; the rest is computed, compared with what the backend published that it held, and timed.
The same encoder, a card allowed 180 MiB, the rest on AVX2:

| Blocks on the card | The card held, at most | One image |
|---|---|---|
| 12, all | 215 MiB, of which 84.1 of weights | refused |
| 11 to 7 | 208 to 181 MiB | refused |
| 6 | 175 MiB, of which 43.5 of weights | 2.467 s: taken |
| 5 | 168 MiB, of which 36.7 of weights | 2.655 s |
| 4 to 1 | 161 to 113 MiB | given up after 2.7 to 2.8 s |
| none: AVX2 alone | | given up after 2.7 s |

**The weights do not say what a card holds.** Computing an image takes about 130 MiB more, the
tensors of a batch of its kernels, whatever the blocks: on their weights, eight blocks were within
60 MiB, and the card held 188. Allowed 60 MiB, no way with the card holds, and AVX2 alone is
taken: 4.563 s. A budget is found out to be passed by passing it: on a card that has no more, the driver
would refuse.

*(added on 2026-12-25)* **What was taken is a plan, and is kept.** `--save-plan FILE` writes it:
the digest of the weights and of the program, the blocks of each backend with its device and its
driver, the budget, and each transfer of an image with its bytes. It holds no time, as every plan:
it was the fastest measured when it was made, and nothing says that it still is.
`--encoder-plan FILE` computes the encoder as it says and chooses nothing; for other weights,
another card or another version of its driver it is refused with what differs, and it is refused
too when the backends say they moved other bytes than those it states. For the encoder and the
180 MiB above, the search took 56 s and running the plan 6 s, an image 2.411 s. The two transfers,
3.1 MiB to the card and 2.0 MiB back, take 0.42 and 0.36 ms on a link measured alone: what a split
costs here is the slower backend. A driver that is updated makes every plan be searched for again,
which is the price of never running one that was measured on something else.

*(added on 2026-12-25)* **So is the plan of a session.** With `--save-plan FILE` a session of the
learned predictor writes the plan it took, in the same file: one block, on one executor. With
`--model-plan FILE` another is computed by it, tries nothing, and is refused where the plan does not
hold. The file has a name of its own beside that of the plan in the summary: it holds less, neither
the memory each domain had nor the measures of the links. On the development machine 200 frames took
2.5 s by the plan and 2.9 s when a step was measured on four candidates first, three runs each: what
it gives is less the time than the certainty of what computed. An experiment saved from such a
session holds the plan itself: run again elsewhere, it says what differs instead of choosing anew.
One whose session was left to choose keeps naming a backend, and can be run on another machine.

*(added on 2026-12-25)* **A brick can be put elsewhere to see what it costs.** `--bricks
ENC:PRED:DEC` computes the encoder, the predictor and the decoder of the learned predictor each by
the backend it names. It is not a plan and is not called one: it was asked for, and what the
session prints says that nothing measured that it is worth what crosses. On the development
machine, frames of 128 x 128, 400 frames, two runs each, the mean time of a prediction:

| Encoder, predictor, decoder | ms |
|---|---|
| the card for the three | 1.42, 1.51 |
| card, AVX2, card | 4.64, 4.85 |
| AVX2, card, AVX2 | 5.12, 5.17 |
| card, AVX2, AVX2 | 5.14, 5.55 |
| AVX2, AVX2, card | 5.88, 6.38 |
| AVX2 for the three | 6.49, 6.64 |

No way of sharing this model is worth it here: all are slower than the card alone, and the error of
the predictions is the same to the six digits printed. What it is for is to show it.

*(added on 2026-12-25)* **Weights can go to a card without resting in host memory.** The image
encoder takes its weights one block at a time, and gives each back once it is placed
(`worldbolt --encoder-info FILE --by-parts`). The file is read twice, since its digest names the
model and is known only at its end: a tensor that changed between the two readings is refused.
Measured that day on the development machine, on a file of 2.3 GiB of made-up weights, twelve
blocks, computed by the card:

| | Read whole | By parts, direct lane |
|---|---|---|
| In a process allowed 768 MiB | killed by the system | 53 s |
| In a process allowed what it asks | 19 s | not measured |
| Most memory resident in the process | 6.8 GiB | 452 MiB |

It is slower: the file is read four times there, once to be identified and three times as parts,
with a digest each time. Reading whole stays the default. The bytes still pass through host
memory, one part at a time, and the Vulkan backend keeps up to 64 MiB and a tensor more on their
way to the card. A plan does not count any of this yet.

*(added on 2026-12-26)* **A session shared between two backends can be kept as a plan.** `--bricks` with
`--save-plan FILE` writes it: its blocks are the three bricks, and each executor has some that follow
each other. The bytes that move are not written down by hand: the model is assembled on two backends
that compute nothing, and what each is given and asked back is what the plan states; a scenario compares it with
what a card counts. `--model-plan FILE` computes by it. It was asked for and not chosen, as a backend named on the
command line is, and the session says so. Bricks that alternate, as the card, AVX2, then the card, stay without a plan: it would have three parts.

## Alternatives Considered
- **One backend per run**, as ADR-006 first said. A model larger than a card's memory then does
  not run, and a unified-memory machine is treated as a small card.
- **A table of known hardware.** It does not cover an unknown machine and ages with the drivers.
- **Planning from data sheets.** They do not show a narrow slot, a shared port, a sleeping disk or
  a driver's cost per submission.
- **Leaving it to virtual memory**: map everything and let the system page. Every miss is then
  suffered, with no control over read-ahead or parallelism.
- **A topology library such as hwloc.** One more dependency, which does not know the views of
  Vulkan drivers; the grouping of views is the part that matters and it is small.
- **Placing operation by operation.** It hides the cost of the round trips between two executors.
- **Linking vendor runtimes.** The program would no longer start without them.
- **Designing placement later.** A tensor that does not know which domain owns it cannot be given
  one without touching every operation.

## Consequences
### Positive
- A model that does not fit one memory can still be run, and the workshop can show what a
  placement costs, which is itself a subject of experiment.
- Unified-memory machines and several cards are described by the same model as a single card.
- Probes and plans are data that can be recorded on one machine and examined on another.
- A new executor or read lane is added without changing the bricks.

### Negative
- Much more structure than a single backend needs. A small model on one executor pays for it in
  interfaces, though not in work at run time.
- Probes take time at first start and must be measured again when the hardware or a driver
  changes.
- Lifetimes are harder: a transfer or a read still in flight when its consumer goes away. They are
  tested with a simulated lane and a simulated inventory, which have to be written.
- A plan is one more thing a result depends on, and one more thing to state with it.

### Risks
- **Structure ahead of need.** Rule 8 is the control: interfaces first, implementations with the
  model that needs them.
- **Lessons that do not transfer.** LocalMind's workload reads sparsely; a dense video encoder
  reads everything. Each of its conclusions is a measurement to make again here, not a fact.
- **A plan that looks better and is not.** Estimates from link and executor measures are checked
  against the measured time of the whole step before a plan is preferred.

## Verification
This record is applied when:
- the grouping of views is a pure function tested on recorded cases: one card shown by two
  drivers, two identical cards, an integrated and a discrete adapter, a unified-memory machine;
- a plan that exceeds a memory domain, or relies on an unmeasured link, is refused with the
  reason;
- read lanes are tested for their lifetimes with a simulated lane, and give the bytes of the
  reference lane;
- `worldbolt --probe` prints the inventory and the measured links of the machine it runs on;
- a result printed by the workshop names its plan.
