import ctypes
import os
import time
import sys
from auto_split import WorkerCapsPacket, read_asmbin_info, benchmark_local_gops, compute_optimal_splits

DTYPE_MAP = {"fp32": 0, "fp16": 1, "q8": 2}

def run_pipeline_session(
    worker_ip: str = "192.168.1.8",
    model_path: str = "models/qwen3-0.6b-q4_0.asmbin",
    split_layer: int | str = "auto",
    dtype_name: str = "fp16",
    max_payload: int = 8192,
    n_decode: int = 15,
    max_ctx: int = 512,
    local_threads: int = 4,
    verbose: bool = True,
) -> dict:
    dtype_key = dtype_name.lower()
    dtype_code = DTYPE_MAP.get(dtype_key, 1)
    model_info = read_asmbin_info(model_path)
    model_fname = os.path.basename(model_path).encode("utf-8")

    core = ctypes.WinDLL("./llm_core.dll")
    net  = ctypes.WinDLL("./net_proxy.dll")

    core.llm_init.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64]
    core.llm_init.restype  = ctypes.c_int64
    core.llm_forward.argtypes = [ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint32]
    core.llm_get_buf_x.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
    core.llm_get_buf_x.restype  = ctypes.POINTER(ctypes.c_float)
    core.llm_set_n_layers.argtypes = [ctypes.c_uint64]
    core.llm_shutdown.argtypes = []

    net.udp_proxy_init.argtypes = [ctypes.c_char_p, ctypes.c_uint16, ctypes.c_uint16]
    net.udp_proxy_init.restype  = ctypes.c_int
    net.udp_proxy_handshake.argtypes = [ctypes.POINTER(WorkerCapsPacket), ctypes.POINTER(ctypes.c_uint32)]
    net.udp_proxy_handshake.restype  = ctypes.c_int
    net.udp_proxy_load_model.argtypes = [ctypes.c_char_p]
    net.udp_proxy_load_model.restype  = ctypes.c_int
    net.udp_proxy_pipeline.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint16,
        ctypes.POINTER(ctypes.c_float), ctypes.c_uint16, ctypes.c_uint8
    ]
    net.udp_proxy_pipeline.restype = ctypes.c_uint32

    if core.llm_init(model_path.encode("utf-8"), max_ctx, local_threads) != 0:
        raise RuntimeError(f"Falha ao inicializar llm_core.dll com {model_path}")

    try:
        if net.udp_proxy_init(worker_ip.encode("utf-8"), 9000, max_payload) != 0:
            raise RuntimeError("Falha ao inicializar socket UDP")

        caps = WorkerCapsPacket()
        rtt_us = ctypes.c_uint32()
        if net.udp_proxy_handshake(ctypes.byref(caps), ctypes.byref(rtt_us)) != 0:
            raise RuntimeError(f"Worker remoto {worker_ip}:9000 nao respondeu ao handshake")

        rc_load = net.udp_proxy_load_model(model_fname)
        if rc_load != 0:
            raise RuntimeError(f"Worker remoto falhou ao carregar models/{model_fname.decode()} (status={rc_load})")

        dim = ctypes.c_uint64()
        orig_nl = ctypes.c_uint64()
        buf_x = core.llm_get_buf_x(ctypes.byref(dim), ctypes.byref(orig_nl))

        local_gops = benchmark_local_gops(core, dim.value, local_threads, model_info.get("is_q8", False))
        plan = compute_optimal_splits(local_gops, caps.bench_gops, rtt_us.value, caps.ram_avail_mb, model_info)

        chosen_split = plan["pipe_split_layer"] if str(split_layer).lower() == "auto" else int(split_layer)
        core.llm_set_n_layers(chosen_split)

        tok = 151644
        tokens = []
        t0 = time.perf_counter()
        for pos in range(n_decode):
            core.llm_forward(tok, pos, 0)
            tok = net.udp_proxy_pipeline(pos + 1, pos, chosen_split, buf_x, dim.value, dtype_code)
            if tok == 0xFFFFFFFF:
                raise RuntimeError(f"Timeout de rede no Pipeline (pos={pos}, split_layer={chosen_split})")
            tokens.append(tok)
        dt = time.perf_counter() - t0

        core.llm_set_n_layers(orig_nl.value)

        dec_tok_s = n_decode / dt if n_decode > 0 else 0.0
        dec_ms = (dt / n_decode) * 1000.0 if n_decode > 0 else 0.0
        pkt_sz = {0: 16 + dim.value * 4, 1: 16 + dim.value * 2, 2: 16 + dim.value + (dim.value >> 3)}[dtype_code]

        if verbose:
            print(f"\n=== Pipeline Remoto ({worker_ip}) ===")
            print(f"Modelo    : {model_path} ({orig_nl.value}L, dim={dim.value})")
            print(f"Vazão     : Mestre={plan['local_gops']} GOPS | Remoto={plan['remote_gops']} GOPS | RTT={rtt_us.value} us")
            print(f"Pipeline  : {dtype_key.upper()} (pkt={pkt_sz}B | MTU={max_payload}B) | Mestre 0..{chosen_split-1} | Remoto {chosen_split}..{orig_nl.value-1} + LM_HEAD")
            print(f"Tokens    : {tokens}")
            print(f"Velocidade: {dec_tok_s:.2f} tok/s ({dec_ms:.2f} ms/tok)")

        return {
            "dec_tok_s": dec_tok_s,
            "dec_ms": dec_ms,
            "split_layer": chosen_split,
            "n_layers": orig_nl.value,
            "dtype": dtype_key,
            "tokens": tokens,
            "plan": plan,
            "rtt_us": rtt_us.value,
        }
    finally:
        core.llm_shutdown()

if __name__ == "__main__":
    ip    = sys.argv[1] if len(sys.argv) > 1 else "192.168.1.8"
    mdl   = sys.argv[2] if len(sys.argv) > 2 else "models/qwen3-0.6b-q4_0.asmbin"
    split = sys.argv[3] if len(sys.argv) > 3 else "auto"
    dtype = sys.argv[4] if len(sys.argv) > 4 else "fp16"
    mtu   = int(sys.argv[5]) if len(sys.argv) > 5 else 8192
    run_pipeline_session(worker_ip=ip, model_path=mdl, split_layer=split, dtype_name=dtype, max_payload=mtu, verbose=True)
