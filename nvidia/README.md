# VIctory xmem on NVIDIA

On AMD, xmem's unified memory is a patch to RADV (`patches/mesa.patch`): the
card driver shows its memory at the title's own addresses, to the processor
and to the card at once, through `VkMemoryAliasInfoRADV`. NVIDIA's driver
cannot be patched, so `um-layer/` is a Vulkan layer that gives `crate::um`
the same calls with what the driver already has. Nothing in Mesa is built.

## How the layer does it

| RADV patch | NVIDIA layer |
|---|---|
| A pool is a BO, exported as a dma-buf | A pool is a `VkDeviceMemory` of victory's own device, exported as a dma-buf |
| `mmap` of the dma-buf at the title's address | RAM pools: NVIDIA maps a dma-buf whole only (offset 0), so the buffer is mapped and the piece moved to the title's address with `mremap`. Card (VRAM) pools: a second handle on the memory (opaque fd), mapped by the driver over just that piece and the piece moved; the handle stays while the place does, and is reused after |
| A GPU VA arena kept equal to the title's space with `AMDGPU_VA_OP_REPLACE` | The buffer vkd3d-proton makes for `OpenExistingHeapFromAddress1` is made sparse; its 64 KiB pages are bound to the pools (imported into vkd3d's device from the same dma-buf) |
| Page tables written before each submission | Binds go out on a queue of the layer's own before vkd3d's next submission, which waits for them on a timeline semaphore |
| `keep`: unmaps leave the card's view as it was; `HIDDEN` maps are shown when revealed | The same |

What was measured on an RTX 4070, drivers 580 and 615 (`nvidia/um-layer/test_layer.c`
checks all of it):

- A dma-buf of any memory type maps more than once and stays one memory with
  the card's writes; a piece of a mapping moves elsewhere with `mremap`.
- RAM (`HOST_CACHED`) mapped this way is cached (18 GB/s reads, as `malloc`);
  the card's BAR is write-combined (8 GB/s writes), as on AMD.
- Sparse buffers report only device-local memory as bindable, but the driver
  binds RAM (allocated or host-imported) into them and the card reads and
  writes it. The layer relies on that.
- A bind costs ~25–40 µs; contiguous pages go in one bind.
- With resizable BAR on (615), a dma-buf mapping of card memory shows the wrong
  pages past the first physically contiguous run (from ~1.4 MiB into a 16 MiB
  allocation); `vkMapMemory`'s mapping is right, and a piece moved out of it stays
  right while that mapping stands (it is revoked at `vkUnmapMemory`). Hence the
  per-place handles. Making one costs ~2.7 ms; RAM is unaffected.
- The card's own view (sparse binds of dma-buf or opaque-fd imports) is right
  for both kinds of memory.
- NVIDIA's descriptor heaps hold 2^20 descriptors (`maxResourceHeapSize` 32 MiB
  of 32-byte descriptors): host view heaps get 1,041,451 views instead of 2^21,
  and `crate::records` sizes its views-by-record slots to what is left.
- Ubuntu 24.04's Vulkan loader (1.3.275) gives a layer no `vkMapMemory2`; the
  layer maps with `vkMapMemory` then (Wine called the missing pointer and
  crashed in `vkMapMemory`).

- Wine's winevulkan takes the host-allocation handle type off the buffer
  vkd3d-proton makes for `OpenExistingHeapFromAddress1`, so the layer makes
  every buffer of 1 GiB or more on that device sparse (the windows are 3.75 GiB);
  one bound to real memory is bound whole.

In the game (RTX 4070, driver 615, resizable BAR, ~2.5 minutes from start into
the first scenes, pipelines made at first use):

- 3,053 MB of title memory in the card's memory, 8,986 MB in RAM, 30 pools shown
  at ~50,000 places; 1,694 title buffers and windows read and written in place.
- Binds: 247,000 pages in 840 calls, 0.9 s in all, most of it the first flush
  (79,100 pages, 232 ms). 2,358 of 63,883 submissions (3.7 %) found binds not yet
  done and waited for them.
- No page split between two pools and none unaligned, at 65,000 places.
- Frame times were not measured: pipelines made at first use dominate them.

The card's view is kept in 64 KiB pages where RADV keeps 4 KiB ones: a page the
title fills from two pools at offsets that do not line up shows the larger
part (counted as `split`/`unaligned` in the layer's log line).

## What it needs

- The NVIDIA driver with `VK_EXT_descriptor_heap` (590 or later; 615 tested):
  without it vkd3d-proton gives view heaps of exactly 1,000,000.
- Resizable BAR on (BIOS: Above 4G Decoding and Re-Size BAR), for title memory
  in the card's own memory. Without it, title memory stays in RAM and the card
  reads it over PCIe.

## Shaders and pipelines

NVIDIA runs waves of 32 lanes, the console 64. A console wave is then two host
waves, which meet where they exchange lane masks and lane values and around
shared memory. Where those places sit inside branches that only some lanes
take, a group barrier cannot stand (the threads that went the other way never
come), so 60 compute programs kept waves of 64, which the host refuses
(`Required WaveSize range [64, 64]`): their dispatches were left out of every
frame, ~25 a frame. Among them the shadow masks (hair's too: dark squares on
heads), the reflections' tiles and denoising, the ray-traced sun shadows' tiles,
tree culling, the face network (`compute_graph_ops`), water volumes, particles
and lens flares.

Now, last of all, such a program has those branches taken by the whole wave,
and the two host waves of each console wave meet only each other: each wave's
first lane adds one to a counter in shared memory and the wave waits until its
partner has too, with a bound, so a pair that never met would cost that
dispatch its result rather than hang the card (the group-barrier form of this
did: runs 121-124). This is dfmbrollins/victory-linux-nvidia's "pair
meetings". Of the 63 pipelines left out before, 59 are made now; one program
(`CS_AlphTransmissionPrefilterMip`) still needs waves of 64, and three
ray-traced sun shadow pipelines took NVIDIA's compiler over the 45 s `warm`
allows (`VICTORY_WARM_LONGEST_S`). `VICTORY_PAIR_MEET=0` turns it off (clear
the shader cache then: it is not part of its key).

Two of the programs that run now, the decal heaps' defragmenters
(`CS_DefragHeap_ComputeRelocations`), took 15-21 ms of the card's time a
frame (`VICTORY_RT_STAMPS=1`, diagnostics build): the window scene of the
prologue ran at 12.5 frames a second with them and at 16-17 without, where it
ran before. They are left out on NVIDIA (`VICTORY_LEAVE_OUT`), as the other
NVIDIA forks leave them out; they never ran here before either. NVIDIA makes pipelines far more slowly than
RADV (median 0.4 s, p90 10 s): `warm` prepares the title's ~94,000 for hours
the first time. `VICTORY_PREPARE=0` starts without preparing.

What a prepared pipeline holds is NVIDIA's own pipeline cache data, and what
became of it (RTX 4070, driver 615):

- vkd3d-proton dropped the driver's data when a pipeline was made from its blob,
  so a pipeline the driver compiled anyway was compiled again every run.
  `patches/vkd3d.patch` keeps the data when the driver compiled (it holds more
  than the blob gave it), and `play` saves such blobs again: graphics pipelines
  then come from their blobs in ~20 ms.
- The requests are the same in `warm` and `play`, byte for byte (shaders,
  descriptor mappings, all state: `VICTORY_UM_PIPEDUMP`).
- Some 600 compute pipelines (1-18 s each, ~2,200 s in all) are compiled
  again in every process: the driver makes them from its cache data in no time
  within one process, but not in the next, even from the data of that one
  pipeline alone (`VICTORY_UM_PIPECHECK=3`). No setting of the driver changes
  it. They are not saved again (that only added each making to the blob, up to
  6 MB a blob).

So the first minutes of a run have those being made, and frames do not wait
for them as they do on AMD:

- a frame's dispatches wait 100 ms in all for their pipelines (8 s on AMD),
  its draws 50 ms (500 ms on AMD); with AMD's, the world ran at 0.2 frames a
  second for its first ~5 minutes, and at ~2 for minutes more;
- pipelines whose latest making took a second or more never take the last 3
  workers, which are kept for those draws wait for;
- a dispatch or draw without its pipeline is left out of that frame.

The world then runs at 15-18 frames a second from ~30 s after the menu
(2560x1440), with things missing for a frame here and there
while the compute pipelines are made.

## Memory on a 12 GB card

Within two minutes of the world the card was full (RTX 4070, driver 615, the
layer's memory line, `VICTORY_UM_LOG=1`): 3,053 MB of title memory, 5,276 MB
of vkd3d-proton's blocks (3,712 MB of them the texture pool, 58 blocks of
64 MB, of which some 1.8 GB were holes between textures in use), 1,630 MB of
render targets and other images of their own, and the driver's. No block of
the pool was ever given back: one goes only when every texture in it has.

NVIDIA's budget (`VK_EXT_memory_budget`) is what is in use plus what is free,
so it falls as use grows. Once the card was full, the driver made room for
anything new by moving memory of ours out to RAM, ~100 MB at a time (the card's
heap less by as much as the RAM heap more, right after a new render target):
memory the card writes every frame, as from then on it wrote 2-7 GB/s over
PCIe instead of ~0.5, drew 75 W instead of 115, and the frame rate fell within
seconds from 16-18 to 5-7, for good. That came 11 to 50 minutes into the
world, with the ray tracing builder or without.

So on NVIDIA the texture pool has at most 1,536 MB (`VICTORY_TEXTURE_POOL_MB`);
past it a texture is an allocation of its own, which comes back when it is let
go. The card then held 9,514 MB with 300-350 MB of the budget free (700 MB of
the card), and the world ran at 17-19 frames a second for the hour it was
measured. The texture panel showed 2.2 GB of textures where it showed 4.3, and
nothing missing to be seen.

A lower budget alone (`VICTORY_VRAM_BUDGET_MB=9728`) changed nothing: the pool
still grew to 60 blocks while the world loaded.

`run.sh` turns the title's ray tracing structure builder on; its structures
are built in title memory (`VICTORY_BVH_IN_PLACE=1`), and the memory panel's
"RT" is render targets.

## Stalls while the title streams

Where the prologue moves from one scene to the next, the frame rate fell to
0.5-2 a second for up to a minute, with the card idle. Every submission waits
for the layer's binds before it (so that the card sees what the title mapped),
and those binds came out up to 5 s after their sending. The title maps
thousands of 64 KiB pages a second there, and nearly every one (209,531 of
211,104 in a run of the route below) where it had released another before:
a bind over a page of title memory in RAM, which NVIDIA's driver has to undo
first.

What NVIDIA's driver takes (RTX 4070, driver 615; a range of 64 KiB pages in
one `vkQueueBindSparse`, the card idle; more under load):

| | first bind | bind over a bound range | unbind |
|---|---|---|---|
| card memory | 0.022 ms | 0.030 ms | 0.014 ms |
| RAM | 0.024 ms | 0.17-0.23 ms | 0.15-0.20 ms |

The cost is a range's, not a page's: 1,024 pages of RAM as one range are
rebound in 1.4 ms, as 1,024 ranges in 179 ms. The title's pages are scattered,
so a flush's pages join into few ranges (4,773 pages in 4,119). It does not
depend on the memory type (cached, coherent or neither), on a second binding
of the memory kept elsewhere, or on the queue family the binds go on (the
transfer family's queue cannot be used at all: windows were bound whole).

So pages of title memory in RAM that the title released at least 500 ms ago
and has not mapped since are taken off the card by the layer on a queue of its
own, after everything submitted until then (`VICTORY_UM_RELEASE_MS`; 0 turns
it off). Nothing waits for those unbinds but a bind of the same page and the
freeing of a pool, and what the title maps there next is a first bind for the
driver. The card no longer sees a page the title released, as on the console;
card memory keeps its binding. In the route's cutscene (two runs each):

| | frames a second (mean) | worst 5 s | 5 s below 8 | longest bind |
|---|---|---|---|---|
| before | 13.7, 14.2 | 1.2, 0.6 | 4, 3 | 3.6 s, 5.1 s |
| released pages unbound ahead | 13.2, 13.2 | 7.7, 9.7 | 3, 0 | 0.35 s, 0.5 s |

RAM rebinds went from 116,000 to 25,000 a run (the rest were released less
than 500 ms before they were mapped again: 40 % under a second).

`tools/route.sh` plays the same few minutes every time (the account picker,
the window scene, the dormitory cutscene to the cell corridor), with
screenshots, and `tools/route_stats.py` sums a run up.

## Settings

They go after the mode (`./run.sh play VICTORY_UM_LOG=2`) or in `run.conf`:
`run.sh` clears `VICTORY_*` from the environment.

| Setting | Effect |
|---|---|
| `VICTORY_GPU=nvidia` | Force the NVIDIA path (picked from the PCI devices otherwise) |
| `VICTORY_UM_CARD_KEEP_MB=6144` | Card memory left to the host's own resources (default: half the card on NVIDIA, 12 GiB on AMD) |
| `VICTORY_UM_RELEASE_MS=500` | How long a page of title memory in RAM must have been released before the layer takes it off the card ahead of time (`0`: never, the card keeps what it was shown until something else is bound there) |
| `VICTORY_UM_BIND_FAMILY=<n>` | The queue family the layer's binds go on (default: the first with sparse binding, NVIDIA's graphics family) |
| `VICTORY_UM_LOG=2` | The layer says more (`0` quiet, `1` two lines every 10 s: binds, submissions that waited for them, the longest flush, split and unaligned pages, card memory handles; the driver's budget and use of each heap and what was allocated through the layer, by kind; since the line before, the longest a bind took from its sending until a submission saw it done, how many took 100 ms or more, and the most sendings not yet done) |
| `VICTORY_UM_LAYER_DISABLE=1` | Load without the layer |
| `VICTORY_PREPARE=0` | Start without preparing the known pipelines |
| `VICTORY_DISPATCH_WAIT_MS=8000` | What a frame's dispatches wait for their pipelines in all (default: 100 on NVIDIA, 8000 on AMD) |
| `VICTORY_DRAW_WAIT_MS=500` | The same for draws (default: 50 on NVIDIA, 500 on AMD) |
| `VICTORY_WARM_LONGEST_S=300` | `warm`: how long one pipeline may take before it counts as one the compiler hangs on (default 45) |
| `VICTORY_LEAVE_OUT=<hash>,...` | Programs left out of every frame, by their shaders' 16-digit hashes (default on NVIDIA: the two decal-heap defragmenters; empty: none) |
| `VICTORY_PAIR_MEET=0` | Programs whose two host waves can only meet inside branches keep waves of 64, which NVIDIA refuses (default: they meet in pairs) |
| `VICTORY_PIPELINE_WORKERS=10` | Threads making pipelines (default: two thirds of the processors) |
| `VICTORY_BVH_BUILDER=0` | Ray tracing structures not built (`run.sh` builds them) |
| `VICTORY_TEXTURE_POOL_MB=1536` | The most the texture pool holds (default 1536 on NVIDIA, no limit elsewhere; `0`: no limit) |
| `VICTORY_VRAM_BUDGET_MB=9216` | A ceiling on the card's budget everything sized from it works to |
| `VICTORY_UM_PIPEDUMP=<dir>` | The layer writes each pipeline request (its parts hashed) and each device to `<dir>`, to compare two runs |
| `VICTORY_UM_PIPECHECK=1`, `2`, `3` | The layer makes a compute pipeline that took over a second again: from its cache's data (`1`); from the data an earlier run kept in the dump folder, kept with the cache (`2`) or alone (`3`) |

## Testing the layer alone

```sh
./setup.sh layer
cc -I deps/vkd3d/khronos/Vulkan-Headers/include nvidia/um-layer/test_layer.c -lvulkan -o /tmp/test_layer
VK_LAYER_PATH=deps/um-layer VK_INSTANCE_LAYERS=VK_LAYER_VICTORY_unified_memory /tmp/test_layer
```
