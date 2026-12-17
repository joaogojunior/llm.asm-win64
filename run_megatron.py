import struct
import ctypes
import os
import sys
import time
from auto_split import WorkerCapsPacket, read_asmbin_info, benchmark_local_gops

DTYPE_MAP = {"fp32": 0, "fp16": 1, "q8": 2}

def run_megatron_session(
    worker_ip="192.168.1.8",
    model_path="models/qwen3-0.6b-q4_0.asmbin",
    dtype_name="fp16",
    max_payload=1500,
    n_decode=32,
    local_threads=4,
    verbose=True,
):
    dtype_code = DTYPE_MAP.get(dtype_name.lower(), 1)
    info = read_asmbin_info(model_path)

    core = ctypes.WinDLL("./llm_core.dll")
    net  = ctypes.WinDLL("./net_proxy.dll")

    core.llm_init.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64]
    core.llm_init.restype  = ctypes.c_int64
    core.llm_shutdown.argtypes = []

    net.udp_proxy_init.argtypes = [ctypes.c_char_p, ctypes.c_uint16, ctypes.c_uint16]
    net.udp_proxy_init.restype  = ctypes.c_int
    net.udp_proxy_set_dtype.argtypes = [ctypes.c_uint8]
    net.udp_proxy_handshake.argtypes = [ctypes.POINTER(WorkerCapsPacket), ctypes.POINTER(ctypes.c_uint32)]
    net.udp_proxy_handshake.restype  = ctypes.c_int
    net.udp_proxy_load_model.argtypes = [ctypes.c_char_p]
    net.udp_proxy_load_model.restype  = ctypes.c_int
    net.udp_proxy_megatron_step.argtypes = [
        ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint16, ctypes.c_uint16
    ]
    net.udp_proxy_megatron_step.restype = ctypes.c_uint32

    if core.llm_init(model_path.encode("utf-8"), 512, local_threads) != 0:
        raise RuntimeError(f"Falha llm_init: {model_path}")

    try:
        if net.udp_proxy_init(worker_ip.encode("utf-8"), 9000, max_payload) != 0:
            raise RuntimeError("Falha udp_proxy_init")
        net.udp_proxy_set_dtype(dtype_code)

        caps = WorkerCapsPacket()
        rtt_us = ctypes.c_uint32()
        if net.udp_proxy_handshake(ctypes.byref(caps), ctypes.byref(rtt_us)) != 0:
            raise RuntimeError(f"Sem resposta de {worker_ip}:9000")

        if net.udp_proxy_load_model(os.path.basename(model_path).encode("utf-8")) != 0:
            raise RuntimeError("Worker falhou ao carregar modelo")

        dim = info["dim"]
        n_kv = struct.unpack_from(chr(60)+"I", open(model_path, "rb").read(64), 24)[0]
        hdim = info["hidden_dim"]
        loc_gops = benchmark_local_gops(core, dim, local_threads, info.get("is_q8", False))
        ratio = caps.bench_gops / max(loc_gops + caps.bench_gops, 1e-6)

        kv_rem = max(1, min(n_kv - 1, round(n_kv * ratio))) if n_kv > 1 else 0
        h_rem = max(256, min(hdim - 256, (int(round(hdim * ratio)) // 256) * 256))
        m_bytes = model_path.encode("utf-8")
        tok = 151644
        tokens = []
        t0 = time.perf_counter()
        for pos in range(n_decode):
            tok = net.udp_proxy_megatron_step(m_bytes, tok, pos, kv_rem, h_rem)
            if tok == 0xFFFFFFFF:
                raise RuntimeError(f"Timeout Megatron pos={pos}")
            tokens.append(tok)
        dt = time.perf_counter() - t0
        tok_s = n_decode / dt if dt > 0 else 0.0

        if verbose:
            print(f"=== Megatron Coluna+Linha ({worker_ip} | {dtype_name.upper()}) ===")
            print(f"Modelo : {model_path} | KV rem={kv_rem}/{n_kv} | MLP rem={h_rem}/{hdim}")
            print(f"Vazao  : {tok_s:.2f} tok/s ({(dt/n_decode)*1000:.2f} ms/tok) | Tokens={tokens[:10]}")
        return {"dec_tok_s": tok_s, "kv_rem": kv_rem, "h_rem": h_rem, "tokens": tokens}
    finally:
        core.llm_shutdown()

if __name__ == "__main__":
    ip = sys.argv[1] if len(sys.argv) > 1 else "192.168.1.8"
    mdl = sys.argv[2] if len(sys.argv) > 2 else "models/qwen3-0.6b-q4_0.asmbin"
    dt = sys.argv[3] if len(sys.argv) > 3 else "fp16"
    mtu = int(sys.argv[4]) if len(sys.argv) > 4 else 1500
    run_megatron_session(ip, mdl, dt, mtu)
