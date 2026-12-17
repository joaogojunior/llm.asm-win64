import ctypes
import glob
import os
import sys
import time
from run_cluster import run_tp_session
from run_pipeline import run_pipeline_session
from run_megatron import run_megatron_session

WORKER_IP   = sys.argv[1] if len(sys.argv) > 1 else "192.168.1.8"
MAX_PAYLOAD = min(1500, int(sys.argv[2])) if len(sys.argv) > 2 else 1500

def bench_standalone(model_path: str, max_ctx: int = 512, threads: int = 4) -> tuple[float, float] | None:
    core = ctypes.WinDLL("./llm_core.dll")
    core.llm_init.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64]
    core.llm_init.restype  = ctypes.c_int64
    core.llm_prefill.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint64, ctypes.c_uint64]
    core.llm_prefill.restype  = ctypes.POINTER(ctypes.c_float)
    core.llm_forward.argtypes = [ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint32]
    core.llm_forward.restype  = ctypes.POINTER(ctypes.c_float)
    core.llm_shutdown.argtypes = []

    if core.llm_init(model_path.encode("utf-8"), max_ctx, threads) != 0:
        return None
    try:
        toks_128 = (ctypes.c_uint32 * 128)(*([100] * 128))
        t0 = time.perf_counter()
        core.llm_prefill(toks_128, 128, 0)
        pf128 = 128.0 / (time.perf_counter() - t0)

        t1 = time.perf_counter()
        for i in range(32):
            core.llm_forward(100 + i, 128 + i, 1)
        dec32 = 32.0 / (time.perf_counter() - t1)
        return pf128, dec32
    finally:
        core.llm_shutdown()

def main():
    modelos = sorted(glob.glob("models/*.asmbin"))
    if not modelos:
        print("Nenhum arquivo .asmbin encontrado em ./models")
        return

    print(f"=== Benchmark Comparativo Cluster ({WORKER_IP} | MTU={MAX_PAYLOAD}B) ===\n")
    header = (
        f"{'Modelo':<28} | {'Size':>7} | {'Std PF128':>9} | {'Std Dec32':>9} | "
        f"{'Rem Dec32':>9} | {'Pipe Dec32':>14} | {'TP PF128':>8} | {'TP Dec32':>8} | {'Meg Dec32':>9}"
    )
    print(header)
    print("-" * len(header))

    for m in modelos:
        fname = os.path.basename(m)
        size_mb = os.path.getsize(m) / (1024 * 1024)

        # 1. Standalone (4T local)
        std_res = bench_standalone(m)
        std_pf, std_dec = std_res if std_res else (0.0, 0.0)

        # 2. Nó Remoto Sozinho (split_layer=0: todas as camadas + LM_HEAD no Worker)
        try:
            rem_res = run_pipeline_session(
                worker_ip=WORKER_IP,
                model_path=m,
                split_layer=0,
                dtype_name="fp16",
                max_payload=MAX_PAYLOAD,
                n_decode=8 if size_mb > 1500 else 32,
                verbose=False,
            )
            rem_str = f"{rem_res['dec_tok_s']:6.2f}/s"
        except Exception as e:
            rem_str = f"err:{str(e)[:5]}"

        # 3. Pipeline Parallel
        try:
            pipe_res = run_pipeline_session(
                worker_ip=WORKER_IP,
                model_path=m,
                split_layer="auto",
                dtype_name="fp16",
                max_payload=MAX_PAYLOAD,
                n_decode=32,
                verbose=False,
            )
            pipe_str = f"{pipe_res['dec_tok_s']:6.2f}/s L{pipe_res['split_layer']}"
        except Exception as e:
            pipe_str = f"err:{str(e)[:10]}"

        # 4. Tensor Parallel
        try:
            tp_res = run_tp_session(
                worker_ip=WORKER_IP,
                model_path=m,
                max_payload=MAX_PAYLOAD,
                n_prefill=128,
                n_decode=32,
                verbose=False,
            )
            tp_pf_str  = f"{tp_res['pf_tok_s']:6.2f}/s"
            tp_dec_str = f"{tp_res['dec_tok_s']:6.2f}/s"
        except Exception:
            tp_pf_str  = "erro"
            tp_dec_str = "erro"

        # 5. Megatron Coluna + Linha
        try:
            meg_res = run_megatron_session(
                worker_ip=WORKER_IP,
                model_path=m,
                dtype_name="fp16",
                max_payload=MAX_PAYLOAD,
                n_decode=32,
                verbose=False,
            )
            meg_str = f"{meg_res['dec_tok_s']:6.2f}/s"
        except Exception as e:
            meg_str = f"err:{str(e)[:5]}"

        print(
            f"{fname:<28} | {size_mb:5.1f}MB | {std_pf:7.2f}/s | {std_dec:7.2f}/s | "
            f"{rem_str:>9} | {pipe_str:>14} | {tp_pf_str:>8} | {tp_dec_str:>8} | {meg_str:>9}"
        )

if __name__ == "__main__":
    main()
