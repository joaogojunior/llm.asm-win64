import json, struct
p = "models/qwen3-1.7b-bf16"
s1, s2 = f"{p}/model-00001-of-00002.safetensors", f"{p}/model-00002-of-00002.safetensors"
def rd(fn):
    f = open(fn, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    return f, json.loads(f.read(n)), 8 + n
f1, h1, o1 = rd(s1)
f2, h2, o2 = rd(s2)
hdr, off, plan = {}, 0, []
for f, h, o in ((f1, h1, o1), (f2, h2, o2)):
    for k, v in h.items():
        if k == "__metadata__": continue
        a, b = v["data_offsets"]
        sz = b - a
        hdr[k] = {"dtype": v["dtype"], "shape": v["shape"], "data_offsets": [off, off + sz]}
        plan.append((f, o + a, sz))
        off += sz
jb = json.dumps(hdr, separators=(",", ":")).encode()
jb += b" " * ((8 - len(jb) % 8) % 8)
with open(f"{p}/model.safetensors", "wb") as out:
    out.write(struct.pack("<Q", len(jb)) + jb)
    for f, pos, sz in plan:
        f.seek(pos)
        out.write(f.read(sz))
print("OK! model.safetensors unificado.")