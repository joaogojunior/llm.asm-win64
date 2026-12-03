# Target profile: NVIDIA Ada Lovelace AD10x (SM89)
# Target SKUs: RTX 4090 (2684), 4080 Super (2702), 4080 (2704), 4070 Ti (2782), L40S (26B9)
# Status: LINUX-STATIC VERIFIED on L40S (AD102GL [10de:26b9]); bare-metal UEFI driver HELP WANTED.
# Notes:
#   - SM89 is 100% binary-compatible with the SM86 SASS kernel pack (verified with nvdisasm -b SM89).
#   - Linux-static binaries auto-detect Ada (0xC9C0 / SM89) vs Ampere (0xC7C0 / SM86) and R610 vs R595 at runtime.
#   - See 00-engine/PORTING_SM89.md and 00-engine/PORTING_GPU.md for details.

TARGET_NAME       := nvidia-ad10x
GPU_VENDOR        := nvidia
GPU_ISA           := sm89
GPU_KERNEL_DIR    := sm86
SASS_ARCH         := SM89
GPU_DRIVER        := nvidia_ad10x
GSP_FIRMWARE      ?= /lib/firmware/nvidia/610.43.02/gsp_ga10x.bin
BAREMETAL_DEFINES := -DQWEN35_ENGINE -DGPU_TARGET_AD10X
