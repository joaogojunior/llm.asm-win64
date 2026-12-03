import ctypes
from pathlib import Path
import time
import numpy as np
import server_agente_standalone as s

TOK_ENDOFTEXT = 151643
TOK_IM_END = 151645


def carregar_dll(dll_path: str, model_path: str, max_ctx: int = 2048):
  lib = ctypes.CDLL(dll_path)
  lib.llm_init.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64]
  lib.llm_init.restype = ctypes.c_int
  rc = lib.llm_init(model_path.encode("utf-8"), max_ctx, 2)
  assert rc == 0, f"Erro llm_init({model_path}): {rc}"

  lib.llm_forward.argtypes = [ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint32]
  lib.llm_forward.restype = ctypes.POINTER(ctypes.c_float)
  lib.llm_sample_greedy.restype = ctypes.c_uint64
  lib.llm_decode_token.argtypes = [
      ctypes.c_uint32,
      ctypes.c_char_p,
      ctypes.c_uint64,
  ]
  lib.llm_decode_token.restype = ctypes.c_int64
  lib.llm_forward_batch4_logits.argtypes = [
      ctypes.c_void_p,
      ctypes.c_uint64,
      ctypes.c_void_p,
  ]
  return lib


def decode_tid(lib, tid: int) -> str:
  buf = ctypes.create_string_buffer(256)
  n = lib.llm_decode_token(tid, buf, 256)
  return buf.raw[: max(0, n)].decode("utf-8", errors="replace")


def main():
  t_lib = carregar_dll(
      "./build_win64/llm_core.dll", "models/qwen3-1.7b-q4_0.asmbin"
  )
  d_lib = carregar_dll(
      "./build_win64/llm_core_draft.dll", "models/qwen3-0.6b-q4_0.asmbin"
  )

  # Usa o encode_chatml exato do servidor sem carregar modelo extra
  helper = s.AsmLLMEngine.__new__(s.AsmLLMEngine)
  helper.lib = t_lib
  prompt = (
      "<|im_start|>user\nExplique em 3 frases curtas o que e Python e para que"
      " serve.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
  )
  toks = helper.encode_chatml(prompt)
  print(f"Prompt: {len(toks)} tokens\n")

  # --- 1. REFERENCIA: 1.7B-Q4_0 PURO ---
  for i, tid in enumerate(toks):
    t_lib.llm_forward(tid, i, 1 if i == len(toks) - 1 else 0)

  pos = len(toks)
  nxt = int(t_lib.llm_sample_greedy())
  ref_out = []
  t0 = time.perf_counter()
  for _ in range(60):
    if nxt in (TOK_ENDOFTEXT, TOK_IM_END):
      break
    ref_out.append(decode_tid(t_lib, nxt))
    t_lib.llm_forward(nxt, pos, 1)
    nxt = int(t_lib.llm_sample_greedy())
    pos += 1
  dt_ref = time.perf_counter() - t0
  texto_ref = "".join(ref_out)
  print(
      f"[1.7B PURO] {len(ref_out)} toks em {dt_ref:.2f}s"
      f" ({len(ref_out)/dt_ref:.2f} tok/s)"
  )
  print("Texto ref :", texto_ref, "\n")

  # --- 2. SPECULATIVE DECODING: 0.6B-Q4_0 -> 1.7B-Q4_0 ---
  for i, tid in enumerate(toks):
    t_lib.llm_forward(tid, i, 1 if i == len(toks) - 1 else 0)
    d_lib.llm_forward(tid, i, 1 if i == len(toks) - 1 else 0)

  pos = len(toks)
  nxt = int(t_lib.llm_sample_greedy())
  bufs = [np.zeros(151936, dtype=np.float32) for _ in range(4)]
  ptrs = (ctypes.c_uint64 * 4)(*[b.ctypes.data for b in bufs])

  spec_out = []
  aceitos_tot, tent_tot = 0, 0
  t1 = time.perf_counter()

  while len(spec_out) < 60:
    if nxt in (TOK_ENDOFTEXT, TOK_IM_END):
      break
    spec_out.append(decode_tid(t_lib, nxt))

    # Draft (0.6B) avanca nxt na posicao `pos` e propoe d0, d1, d2 em pos+1, pos+2, pos+3
    d_lib.llm_forward(nxt, pos, 1)
    d0 = int(d_lib.llm_sample_greedy())
    d_lib.llm_forward(d0, pos + 1, 1)
    d1 = int(d_lib.llm_sample_greedy())
    d_lib.llm_forward(d1, pos + 2, 1)
    d2 = int(d_lib.llm_sample_greedy())

    # Target (1.7B) verifica [nxt, d0, d1, d2] nas posicoes [pos, pos+1, pos+2, pos+3]
    arr4 = (ctypes.c_uint32 * 4)(nxt, d0, d1, d2)
    t_lib.llm_forward_batch4_logits(arr4, pos, ptrs)
    preds = [int(np.argmax(bufs[k])) for k in range(4)]

    acc = 0
    tent_tot += 3
    for k, cand in enumerate((d0, d1, d2)):
      if preds[k] == cand:
        acc += 1
        if cand in (TOK_ENDOFTEXT, TOK_IM_END):
          nxt = cand
          break
        if len(spec_out) < 60:
          spec_out.append(decode_tid(t_lib, cand))
      else:
        nxt = preds[k]
        break
    else:
      # Todos os 3 candidatos aceitos -> token bonus de preds
      nxt = preds[-1]

    aceitos_tot += acc
    pos += acc + 1

  dt_spec = time.perf_counter() - t1
  texto_spec = "".join(spec_out)
  taxa = (aceitos_tot / tent_tot * 100.0) if tent_tot else 0.0
  print(
      f"[SPECULATIVE] {len(spec_out)} toks em {dt_spec:.2f}s"
      f" ({len(spec_out)/dt_spec:.2f} tok/s | Aceitacao: {taxa:.1f}%)"
  )
  print("Texto spec:", texto_spec)
  print("Identico ao 1.7B puro?:", texto_ref == texto_spec)


if __name__ == "__main__":
  main()
