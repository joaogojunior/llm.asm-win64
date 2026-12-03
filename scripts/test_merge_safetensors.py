import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("merge_safetensors.py")


def make_shard(path, name, data):
    header = json.dumps({name: {"dtype": "U8", "shape": [len(data)],
                                "data_offsets": [0, len(data)]}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + data)


class MergeSafetensorsTests(unittest.TestCase):
    def test_rejects_output_aliases_without_changing_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            shard = Path(tmp) / "shard.safetensors"
            make_shard(shard, "x", b"abc")
            original = shard.read_bytes()
            symlink = Path(tmp) / "symlink"
            symlink.symlink_to(shard)
            hardlink = Path(tmp) / "hardlink"
            os.link(shard, hardlink)
            for output in (shard, symlink, hardlink):
                with self.subTest(output=output):
                    result = subprocess.run([sys.executable, SCRIPT, output, shard],
                                            capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("output must not be an input shard", result.stderr)
                    self.assertEqual(shard.read_bytes(), original)

    def test_merges_distinct_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, second, output = (Path(tmp) / name for name in ("a", "b", "out"))
            make_shard(first, "x", b"abc")
            make_shard(second, "y", b"de")
            subprocess.run([sys.executable, SCRIPT, output, first, second], check=True,
                           capture_output=True)
            merged = output.read_bytes()
            length = struct.unpack("<Q", merged[:8])[0]
            header = json.loads(merged[8:8 + length])
            self.assertEqual(header["x"]["data_offsets"], [0, 3])
            self.assertEqual(header["y"]["data_offsets"], [3, 5])
            self.assertEqual(merged[8 + length:], b"abcde")


if __name__ == "__main__":
    unittest.main()
