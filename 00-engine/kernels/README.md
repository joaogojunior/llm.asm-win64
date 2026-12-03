# `00-engine/kernels/` — GPU ISA Kernel Packs

All hand-assembled GPU machine-code backends live here, organized by target GPU ISA so new architectures drop in cleanly without touching host runtime or bare-metal boot code.

| ISA Folder | Target Hardware | Engines Included | Status |
|---|---|---|---|
| `sm86/` | NVIDIA Ampere (`RTX 3060`–`3090 Ti`, `A40`, `A4000`–`A6000`) | `dense/` (Qwen3), `qwen35-moe/` (Qwen3.5 MoE + DeltaNet), `multi-arch/` (Llama 3 / Qwen2.5 / Qwen3), `quant-lab/` | **Production** (beats `llama.cpp` CUDA 28/28 tests) |
| `sm89/` | NVIDIA Ada Lovelace (`RTX 4070`–`4090`, `L40S`) | — | **Help Wanted** (encoding base already in `tools/sass-toolchain/`) |
| `sm120/` | NVIDIA Blackwell (`RTX 5080`–`5090`) | — | **Help Wanted** |
| `rdna3/` | AMD RDNA 3 (`RX 7900 XTX` / `gfx1100`) | — | **Help Wanted** |

See [`../PORTING_GPU.md`](../PORTING_GPU.md) for how to contribute a new ISA kernel pack.
