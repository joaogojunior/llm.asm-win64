import ctypes
import os
import time
import sys
from auto_split import WorkerCapsPacket, read_asmbin_info, benchmark_local_gops, compute_optimal_splits


def run_tp_session(
    worker_ip: str = "192.168.1.8",
    model_path: str = "models/qwen3-0.6b-q4_0.asmbin",
    max_payload: int = 8192,
    manual_pct: float | None = None,
    local_threads: int = 2,
    n_prefill: int = 0,
    n_decode: int = 10,
    max_ctx: int = 512,
    verbose: bool = True,
) -> dict:
    model_info = read_asmbin_info(model_path)
    model_fname = os.path.basename(model_path).encode("utf-8")

    core = ctypes.WinDLL("./llm_core.dll")
    net  = ctypes.WinDLL("./net_proxy.dll")

    core.llm_init.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64]
    core.llm_init.restype  = ctypes.c_int64
    core.llm_set_remote_worker.argtypes = [ctypes.c_uint64, ctypes.c_void_p]
    core.llm_set_thread_weights.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint64]
    core.llm_prefill.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint64, ctypes.c_uint64]
    core.llm_prefill.restype  = ctypes.POINTER(ctypes.c_float)
    core.llm_forward.argtypes = [ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint32]
    core.llm_forward.restype  = ctypes.POINTER(ctypes.c_float)
    core.llm_sample_greedy.argtypes = []
    core.llm_sample_greedy.restype  = ctypes.c_uint64
    core.llm_shutdown.argtypes = []

    net.udp_proxy_init.argtypes = [ctypes.c_char_p, ctypes.c_uint16, ctypes.c_uint16]
    net.udp_proxy_init.restype  = ctypes.c_int
    net.udp_proxy_handshake.argtypes = [ctypes.POINTER(WorkerCapsPacket), ctypes.POINTER(ctypes.c_uint32)]
    net.udp_proxy_handshake.restype  = ctypes.c_int
    net.udp_proxy_load_model.argtypes = [ctypes.c_char_p]
    net.udp_proxy_load_model.restype  = ctypes.c_int

    total_threads = local_threads + 1
    if core.llm_init(model_path.encode("utf-8"), max_ctx, total_threads) != 0:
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

        local_gops = benchmark_local_gops(core, model_info["dim"], local_threads, model_info.get("is_q8", False))
        plan = compute_optimal_splits(local_gops, caps.bench_gops, rtt_us.value, caps.ram_avail_mb, model_info)

        if manual_pct is not None:
            w_remote = max(1, int(round(manual_pct * 10)))
            w_each_local = max(1, (1000 - w_remote) // local_threads)
        else:
            w_each_local = max(1, plan["tp_w_local"] // local_threads)
            w_remote     = plan["tp_w_remote"]

        weights_arr = (ctypes.c_uint32 * total_threads)(*([w_each_local] * local_threads + [w_remote]))
        total_w     = w_each_local * local_threads + w_remote
        pct_local   = (w_each_local * local_threads * 100.0) / total_w
        pct_remote  = (w_remote * 100.0) / total_w

        if verbose:
            print(f"\n=== Nó Remoto Conectado ({worker_ip}) ===")
            print(f"Modelo   : {model_path} ({model_info['n_layers']}L, dim={model_info['dim']})")
            print(f"CPU      : {caps.cpu_brand.decode(errors='ignore').strip()} ({'AVX2' if caps.has_avx2 else 'SSE2'})")
            print(f"Threads  : {caps.active_threads} ativas / {caps.logical_threads} suportadas")
            print(f"Memória  : {caps.ram_avail_mb} MB livres / {caps.ram_total_mb} MB totais")
            print(f"Vazão    : Mestre={plan['local_gops']} GOPS | Remoto={plan['remote_gops']} GOPS | RTT={rtt_us.value} us")
            print(f"Split TP : Mestre ({local_threads}T)={pct_local:.1f}% | Remoto={pct_remote:.1f}% (MTU payload={max_payload}B)")

        proxy_fn_ptr = ctypes.cast(net.udp_proxy_matmul, ctypes.c_void_p).value
        core.llm_set_remote_worker(local_threads, proxy_fn_ptr)
        core.llm_set_thread_weights(weights_arr, total_threads)

        pf_tok_s = 0.0
        pos_offset = 0
        if n_prefill > 0:
            toks_pf = (ctypes.c_uint32 * n_prefill)(*([100] * n_prefill))
            t_pf = time.perf_counter()
            core.llm_prefill(toks_pf, n_prefill, 0)
            dt_pf = time.perf_counter() - t_pf
            pf_tok_s = n_prefill / dt_pf
            pos_offset = n_prefill

        tokens = []
        tok = 151644
        t0 = time.perf_counter()
        for i in range(n_decode):
            logits = core.llm_forward(tok, pos_offset + i, 1)
            tok = core.llm_sample_greedy()
            tokens.append(tok)
        elapsed = time.perf_counter() - t0
        dec_tok_s = n_decode / elapsed if n_decode > 0 else 0.0
        dec_ms = (elapsed / n_decode) * 1000.0 if n_decode > 0 else 0.0

        if verbose:
            print(f"\n=== Resultado ({n_decode} tokens) ===")
            print(f"Tokens     : {tokens}")
            print(f"Velocidade : {dec_tok_s:.2f} tok/s ({dec_ms:.2f} ms/tok)")

        return {
            "pf_tok_s": pf_tok_s,
            "dec_tok_s": dec_tok_s,
            "dec_ms": dec_ms,
            "pct_remote": round(pct_remote, 1),
            "tokens": tokens,
            "plan": plan,
            "rtt_us": rtt_us.value,
            "cpu_brand": caps.cpu_brand.decode(errors="ignore").strip(),
            "remote_ram_mb": caps.ram_avail_mb,
        }
    finally:
        core.llm_shutdown()


if __name__ == "__main__":
    ip  = sys.argv[1] if len(sys.argv) > 1 else "192.168.1.8"
    mdl = sys.argv[2] if len(sys.argv) > 2 else "models/qwen3-0.6b-q4_0.asmbin"
    mtu = int(sys.argv[3]) if len(sys.argv) > 3 else 8192
    pct = float(sys.argv[4]) if len(sys.argv) > 4 else None
    run_tp_session(worker_ip=ip, model_path=mdl, max_payload=mtu, manual_pct=pct, verbose=True)
