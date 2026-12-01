# VIctory xmem for NVIDIA

[VIctory](https://github.com/Marvisak/VIctory) on Linux with an NVIDIA RTX
card, built on [VIctory-xmem](https://github.com/lobomfz/VIctory-xmem). The
title's memory is the card driver's own memory, shown at the title's own
addresses to the processor and to the card at once, the way the console shares
it, so nothing is copied back and forth every frame.

No game files in here. Bring your own dump.

## How it gets past the memory wall

The console has one memory; a PC has two, with PCIe in between. Almost every
other build keeps a copy for the card and keeps both in step on the processor
every frame, which holds them at 12-18 fps whatever the card. xmem removes
that copy on AMD by patching the open Mesa driver.

NVIDIA's Vulkan driver cannot be patched, but its kernel side is open and
Linux's memory tools work with it. With NVIDIA's open kernel modules the
driver's memory (RAM, and the card's own through resizable BAR) is exported as
a Linux dma-buf; a Vulkan layer (`nvidia/um-layer/`) maps it at the title's
addresses with `mremap` and binds the same pages into the card's view through
sparse buffers. Copying title memory then costs 1-2 ms a frame. Windows has no
public way to put driver memory at an address of the title's choosing, which
is why this is Linux only. Details and measurements:
[nvidia/README.md](nvidia/README.md).

## Status (2026-12-01)

About 14-17 fps at 2560x1440 (Series X profile, ray tracing on), steady for
hours, on the one machine tested: Ryzen 7 5800X, 32 GB, RTX 4070 12 GB,
Ubuntu 24.04, NVIDIA 615.71.09 with the open kernel modules. The processor is
the limit now.

## Needs

- An NVIDIA RTX card, driver 590 or later with the open kernel modules (615
  tested; avoid 620.70.x, which can freeze the desktop on failed GPU mappings:
  [NVIDIA PR #1542](https://github.com/NVIDIA/open-gpu-kernel-modules/pull/1542)).
- Resizable BAR on (BIOS: Above 4G Decoding and Re-Size BAR).

## Run

```sh
./setup.sh
echo 'GAME=/path/to/your/dump' > run.conf
./run.sh shaders
./run.sh play
```

`setup.sh` fetches and builds vkd3d-proton, the NVIDIA layer, a wineserver for
your Wine, the Windows SDK and VIctory itself. It names any tool it misses.
Saves, caches and logs stay in `local/`.

The first `play` prepares every pipeline from your dump before the game opens:
on NVIDIA this takes hours the first time. If you interrupt it, run `play`
again and it resumes. Close the game through its window rather than killing
it, so the driver keeps its shader cache.

Settings go after the mode, or in `run.conf`:

| Setting | Effect |
|---------|--------|
| `CONSOLE=series-s` | Series S profile |
| `VICTORY_OUTPUT=2560x1440` | Render size |
| `VICTORY_FULLSCREEN=1` | Borderless full screen |
| `VICTORY_FULLSCREEN_RES=2560x1440` | Its size, if not the screen's |
| `VICTORY_BVH_BUILDER=0` | No ray tracing |
| `MUTE=1` | No sound |

The NVIDIA settings are in [nvidia/README.md](nvidia/README.md#settings).

## Patches

`patches/` holds what changes in vkd3d-proton and Wine (and Mesa, for the AMD
path this came from). Edit under `deps/<name>`, rebuild with
`./setup.sh <name>`, save with `tools/patch.sh <name>`.

## Credits

[VIctory-xmem](https://github.com/lobomfz/VIctory-xmem) by lobomfz, the
unified memory this builds on;
[victory-linux-nvidia](https://github.com/dfmbrollins/victory-linux-nvidia) by
dfmbrollins, for pair meetings and other NVIDIA fixes;
[VIctory](https://github.com/Marvisak/VIctory) by Marvisak and contributors,
through [avatarmanz](https://github.com/avatarmanz/VIctory-7900XTX),
[fxceless](https://github.com/fxceless/victory-fork),
[DexNom](https://github.com/DexNom/VIctory),
[Belobug](https://github.com/Belobug/VIctory-Belobug-AMD),
[FQY55kai](https://github.com/FQY55kai/ZJOU-VICTORY),
[myokex](https://github.com/myokex/victory-amd),
[triippywhale](https://github.com/triippywhale/VIctory-7900XTX),
[trustno1-coder](https://github.com/trustno1-coder/VIctory-NVIDIA),
[PastiiJay](https://github.com/PastiiJay/klbf-lab), Geckomacabre,
cxy0072019-sketch and gassy.

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).
