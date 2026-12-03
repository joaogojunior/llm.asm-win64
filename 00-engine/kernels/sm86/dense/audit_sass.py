"""Check the linked SM86 instruction stream and its scoreboard controls."""
import argparse
from collections import deque
from pathlib import Path
import re
import subprocess
import tempfile


def output(*args):
    return subprocess.check_output(args, text=True)


def kernel_entries(obj):
    symbols = output("nm", "-ng", "--defined-only", obj)
    return [(int(pc, 16), name) for pc, name in
            re.findall(r"^([\da-fA-F]+) R (k_\w+)$", symbols, re.M)]


def check_scoreboards(instructions, raw, start, end):
    # A barrier is live if an XU producer can reach this instruction without
    # an intervening wait. Merge incoming paths, including loop backedges.
    incoming = {start: 0}
    pending = deque([start])
    collisions = set()
    while pending:
        pc = pending.popleft()
        op = instructions[pc]
        high = int.from_bytes(raw[pc + 8:pc + 16], "little")
        write = (high >> 46) & 7
        wait = (high >> 52) & 63
        live = incoming[pc] & ~wait
        if write < 6:
            bit = 1 << write
            if live & bit:
                collisions.add((pc, write))
            if re.search(r"\b(?:F2I|I2FP?|F2FP?|MUFU)\.", op):
                live |= bit
        branch = re.search(r"\bBRA\s+(0x[\da-f]+)", op)
        successors = [int(branch[1], 16)] if branch else []
        if op.startswith("@") or (not branch and not op.startswith("EXIT")):
            successors.append(pc + 16)
        for target in successors:
            if start <= target < end and (target not in incoming or live & ~incoming[target]):
                incoming[target] = incoming.get(target, 0) | live
                pending.append(target)
    return sorted(collisions)


def audit(obj, executable):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "rodata.bin"
        output("objcopy", "-O", "binary", "-j", ".rodata", obj, path)
        raw = path.read_bytes()
        assembly = output("nvdisasm", "-b", "SM86", path)
        output("objcopy", "-O", "binary", "-j", ".rodata", executable, path)
        if path.read_bytes().count(raw) != 1:
            raise ValueError("linked image does not contain the complete kernel section")
    instructions = {int(pc, 16): op.strip() for pc, op in
                    re.findall(r"/\*([0-9a-f]+)\*/\s*([^;\n]+);", assembly)}
    entries = kernel_entries(obj)
    if set(instructions) != set(range(0, len(raw), 16)) or not entries or entries[0][0]:
        raise ValueError("incomplete SM86 disassembly or kernel symbol table")
    for pc in instructions:
        high = int.from_bytes(raw[pc + 8:pc + 16], "little")
        if ((high >> 41) & 15) >= 12 and (high >> 45) & 1:
            raise ValueError(f"illegal stall/yield at {pc:#x}")
    ends = [pc for pc, _ in entries[1:]] + [len(raw)]
    for (start, name), end in zip(entries, ends):
        collisions = check_scoreboards(instructions, raw, start, end)
        if collisions:
            raise ValueError(f"{name} has XU write-barrier reuses at {collisions}")
    print(f"{executable}: {len(entries)} kernels, {len(instructions)} SM86 slots, "
          f"{len(raw)} bytes, zero illegal stall/yield slots and zero XU write-barrier reuses")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("object", type=Path)
    parser.add_argument("executable", type=Path)
    args = parser.parse_args()
    audit(args.object, args.executable)
