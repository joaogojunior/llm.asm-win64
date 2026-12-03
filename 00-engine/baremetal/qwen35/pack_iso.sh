#!/usr/bin/env bash
set -euo pipefail
GGUF="$1"
OUT_ISO="$2"
EFI_BIN="${3:-build/BOOTX64_QWEN35.EFI}"
GSP_BIN="${4:-build/GSP.DAT}"

if [[ ! -f "$GGUF" ]]; then
    echo "Missing GGUF: $GGUF" >&2
    exit 1
fi

TMPDIR_ISO="$(mktemp -d "${TMPDIR:-/tmp}/qwen35iso.XXXXXX")"
trap 'rm -rf "$TMPDIR_ISO"' EXIT

mkdir -p "$TMPDIR_ISO/optical"
truncate -s 100M "$TMPDIR_ISO/optical/esp.img"
mkfs.fat -F 32 -n QWEN35EFI "$TMPDIR_ISO/optical/esp.img" >/dev/null
mmd -i "$TMPDIR_ISO/optical/esp.img" ::/EFI ::/EFI/BOOT
mcopy -i "$TMPDIR_ISO/optical/esp.img" "$EFI_BIN" ::/EFI/BOOT/BOOTX64.EFI
mcopy -i "$TMPDIR_ISO/optical/esp.img" "$GSP_BIN" ::/GSP.DAT

xorriso -as mkisofs -quiet -V QWEN35BM -e esp.img -no-emul-boot -o "$OUT_ISO" "$TMPDIR_ISO/optical"

SUPER_OFF=$((104 * 1024 * 1024))
CUR_SZ=$(stat -c%s "$OUT_ISO")
if (( CUR_SZ > SUPER_OFF )); then
    echo "ISO base ($CUR_SZ) exceeds 104 MiB superblock offset!" >&2
    exit 1
fi

truncate -s "$SUPER_OFF" "$OUT_ISO"
GGUF_SZ=$(stat -c%s "$GGUF")
python3 -c "
import struct, sys
sb = struct.pack('<8sQQ', b'ASMLGGUF', $GGUF_SZ, $((SUPER_OFF + 4096)))
sys.stdout.buffer.write(sb + b'\x00' * (4096 - len(sb)))
" >> "$OUT_ISO"

cat "$GGUF" >> "$OUT_ISO"

# Pad to 2048-byte CD-ROM sector boundary (+64 KiB safety tail for aligned ReadBlocks)
FINAL_SZ=$(stat -c%s "$OUT_ISO")
PAD_SZ=$(( ((FINAL_SZ + 65535) / 65536) * 65536 ))
truncate -s "$PAD_SZ" "$OUT_ISO"
ls -lh "$OUT_ISO"
