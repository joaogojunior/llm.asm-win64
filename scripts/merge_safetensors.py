#!/usr/bin/env python3
"""Merge sharded .safetensors files into one file.

scripts/export_weights.py reads a single model.safetensors. Qwen3-1.7B and
larger ship as several shards, so merge them first:

    python3 scripts/merge_safetensors.py OUT.safetensors SHARD1 SHARD2 ...

Tensors are copied byte-for-byte in chunks (low RAM); the header is rebuilt with
fresh data offsets. On success, the output file is replaced atomically. An
output symlink is followed to its target.
"""
import json
import os
from pathlib import Path
import stat
import struct
import sys
import tempfile

CHUNK = 1 << 24


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    out_path, shards = sys.argv[1], sys.argv[2:]
    target = out_path
    try:
        existing = os.stat(out_path)
    except FileNotFoundError:
        existing = None
    if existing is not None:
        if not stat.S_ISREG(existing.st_mode):
            print("output must be a regular file", file=sys.stderr)
            return 2
        if any(os.path.samestat(existing, os.stat(shard)) for shard in shards):
            print("output must not be an input shard", file=sys.stderr)
            return 2
        # Replacing a directory entry does not check write access to the file.
        os.close(os.open(out_path, os.O_WRONLY | getattr(os, "O_NONBLOCK", 0)))
        target = os.path.realpath(out_path)
    else:
        while os.path.islink(target):
            target = os.path.join(os.path.dirname(target), os.readlink(target))

    # Resolve the real parent before tempfile can normalize away a symlink/..
    # combination. strict=True also rejects a missing directory before "..".
    parent, name = os.path.split(target)
    out_dir = Path(parent or ".").resolve(strict=True)
    target = os.path.join(out_dir, name)

    tensors = []  # (name, meta, shard_path, shard_data_base)
    tensor_sources = {}
    for path in shards:
        with open(path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(n))
        for name, meta in header.items():
            if name != "__metadata__":
                if name in tensor_sources:
                    print(f"duplicate tensor {name!r} in {tensor_sources[name]!r} and {path!r}",
                          file=sys.stderr)
                    return 2
                tensor_sources[name] = path
                tensors.append((name, meta, path, 8 + n))

    out_header, off = {}, 0
    for name, meta, _, _ in tensors:
        start, end = meta["data_offsets"]
        out_header[name] = {
            "dtype": meta["dtype"],
            "shape": meta["shape"],
            "data_offsets": [off, off + end - start],
        }
        off += end - start
    hb = json.dumps(out_header).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)

    with tempfile.TemporaryDirectory(dir=out_dir) as tmp_dir:
        tmp_path = os.path.join(tmp_dir, "merged")
        with open(tmp_path, "wb") as out:
            out.write(struct.pack("<Q", len(hb)))
            out.write(hb)
            for _, meta, path, base in tensors:
                start, end = meta["data_offsets"]
                with open(path, "rb") as f:
                    f.seek(base + start)
                    left = end - start
                    while left:
                        buf = f.read(min(left, CHUNK))
                        if not buf:
                            raise EOFError(f"truncated shard: {path}")
                        out.write(buf)
                        left -= len(buf)
            if existing is not None:
                os.chmod(tmp_path, existing.st_mode & 0o777)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp_path, target)
    print(f"merged {len(tensors)} tensors, {off} bytes -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
