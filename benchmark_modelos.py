import ctypes
import glob
import os
import time


def carregar_dll(dll_path: str = "./build_win64/llm_core.dll") -> ctypes.CDLL:
  lib = ctypes.CDLL(dll_path)

  lib.llm_init.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64]
  lib.llm_init.restype = ctypes.c_int64

  lib.llm_prefill.argtypes = [
      ctypes.POINTER(ctypes.c_uint32),
      ctypes.c_uint64,
      ctypes.c_uint64,
  ]
  lib.llm_prefill.restype = ctypes.POINTER(ctypes.c_float)

  lib.llm_forward.argtypes = [
      ctypes.c_uint32,
      ctypes.c_uint64,
      ctypes.c_uint32,
  ]
  lib.llm_forward.restype = ctypes.POINTER(ctypes.c_float)

  lib.llm_save_kv.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
  lib.llm_save_kv.restype = ctypes.c_uint64

  lib.llm_load_kv.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
  lib.llm_load_kv.restype = ctypes.c_uint64

  lib.llm_shutdown.argtypes = []
  lib.llm_shutdown.restype = None

  return lib


def testar_modelo(
    lib: ctypes.CDLL,
    model_path: str,
    max_ctx: int = 2048,
    threads: int = 4,
) -> None:
  tamanho_mb = os.path.getsize(model_path) / (1024 * 1024)
  print(f"\n=== {model_path} ({tamanho_mb:.1f} MB) ===")

  rc = lib.llm_init(model_path.encode("utf-8"), max_ctx, threads)
  if rc < 0:
    print(f"ERRO ao inicializar modelo (llm_init retornou {rc})")
    return

  try:
    # 1. Prefill curto (128 tokens)
    toks_128 = (ctypes.c_uint32 * 128)(*([100] * 128))
    t0 = time.perf_counter()
    lib.llm_prefill(toks_128, 128, 0)
    dt_pf128 = time.perf_counter() - t0

    # 2. Validação do Snapshot KV-Cache (save + load)
    kv_bytes = lib.llm_save_kv(None, 128)
    kv_buf = ctypes.create_string_buffer(kv_bytes)
    lib.llm_save_kv(kv_buf, 128)
    lib.llm_load_kv(kv_buf, 128)

    # 3. Decode auto-regressivo (32 tokens a partir da posição 128)
    t1 = time.perf_counter()
    for i in range(32):
      lib.llm_forward(100 + i, 128 + i, 1)
    dt_dec32 = time.perf_counter() - t1

    # 4. Prefill longo (350 tokens — tamanho típico de prompt com ferramentas)
    toks_350 = (ctypes.c_uint32 * 350)(*([100] * 350))
    t2 = time.perf_counter()
    lib.llm_prefill(toks_350, 350, 0)
    dt_pf350 = time.perf_counter() - t2

    print(
        f"  Prefill 128t : {128 / dt_pf128:6.2f} tok/s ({dt_pf128:.2f}s)"
        f" | KV snap: {kv_bytes / (1024 * 1024):.1f} MB"
    )
    print(f"  Decode   32t : {32 / dt_dec32:6.2f} tok/s ({dt_dec32:.2f}s)")
    print(f"  Prefill 350t : {350 / dt_pf350:6.2f} tok/s ({dt_pf350:.2f}s)")
  finally:
    lib.llm_shutdown()


def main() -> None:
  modelos = sorted(glob.glob("models/*.asmbin"))
  if not modelos:
    print("Nenhum arquivo .asmbin encontrado em ./models")
    return

  lib = carregar_dll("./build_win64/llm_core.dll")
  print(f"Iniciando benchmark em {len(modelos)} modelo(s)...")
  for m in modelos:
    testar_modelo(lib, m, max_ctx=2048, threads=4)


if __name__ == "__main__":
  main()
