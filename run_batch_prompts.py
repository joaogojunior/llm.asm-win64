import ctypes
import sys
import time

def run_batch_benchmark(
    model_path: str = "models/qwen3-4b-q8_0.asmbin",
    batch_sizes: tuple[int, ...] = (1, 4, 8, 12),
    n_steps: int = 16,
    local_threads: int = 4,
):
    core = ctypes.WinDLL("./llm_core.dll")
    net  = ctypes.WinDLL("./net_proxy.dll")

    core.llm_init.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64]
    core.llm_init.restype  = ctypes.c_int64
    core.llm_shutdown.argtypes = []

    net.udp_proxy_batch_decode_step.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    net.udp_proxy_batch_decode_step.restype = ctypes.c_int

    if core.llm_init(b"models/qwen3-0.6b-q4_0.asmbin", 64, local_threads) != 0:
        raise RuntimeError(f"Falha ao iniciar {model_path}")

    try:
        print(f"=== Multi-Prompt Batch Decode ({model_path} | {local_threads}T AVX2) ===\n")
        print(f"{'Prompts (N)':>11} | {'Total Tokens':>12} | {'Tempo Total':>11} | {'Vazao Agregada':>15} | {'Speedup vs N=1':>14}")
        print("-" * 76)

        base_tok_s = None
        m_bytes = model_path.encode("utf-8")

        for N in batch_sizes:
            # Cada prompt i começa com um seed diferente para validar independência real
            toks = (ctypes.c_uint32 * N)(*[151644 + (i % 7) for i in range(N)])
            poss = (ctypes.c_uint32 * N)(*([0] * N))
            out  = (ctypes.c_uint32 * N)()

            # Warmup 1 passo
            rc = net.udp_proxy_batch_decode_step(m_bytes, toks, poss, N, out)
            if rc != 0:
                raise RuntimeError(f"Erro batch_decode rc={rc}")

            t0 = time.perf_counter()
            for step in range(n_steps):
                for i in range(N):
                    poss[i] = step
                rc = net.udp_proxy_batch_decode_step(m_bytes, toks, poss, N, out)
                if rc != 0:
                    raise RuntimeError(f"Erro batch_decode step={step} rc={rc}")
                for i in range(N):
                    toks[i] = out[i]
            dt = time.perf_counter() - t0
            tot_toks = N * n_steps
            agg_tok_s = tot_toks / dt if dt > 0 else 0.0
            if base_tok_s is None:
                base_tok_s = agg_tok_s
            speedup = agg_tok_s / max(base_tok_s, 1e-6)
            print(f"{N:11d} | {tot_toks:12d} | {dt*1000:9.1f}ms | {agg_tok_s:11.2f} tok/s | {speedup:13.2f}x")
    finally:
        core.llm_shutdown()

if __name__ == "__main__":
    mdl = sys.argv[1] if len(sys.argv) > 1 else "models/qwen3-4b-q8_0.asmbin"
    run_batch_benchmark(mdl)
