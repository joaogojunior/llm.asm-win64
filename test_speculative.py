import ctypes
import time
import numpy as np
import server_agente_standalone as s

TOK_ENDOFTEXT = 151643
TOK_IM_END = 151645

def carregar_dll(dll_path: str, model_path: str, max_ctx: int = 2048):
  lib = ctypes.CDLL(dll_path)
  lib.llm_init.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64]
  lib.llm_init.restype = ctypes.c_int
  rc = lib.llm_init(model_path.encode("utf-8"), max_ctx, 4)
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
  lib.llm_forward_batchN_logits.argtypes = [
      ctypes.c_void_p,
      ctypes.c_uint64,
      ctypes.c_uint64,
      ctypes.c_void_p,
  ]
  return lib

def decode_tid(lib, tid: int) -> str:
  buf = ctypes.create_string_buffer(256)
  n = lib.llm_decode_token(tid, buf, 256)
  return buf.raw[: max(0, n)].decode("utf-8", errors="replace")

def buscar_ngram(historico: list[int], k_max: int = 7) -> list[int]:
  # Procura match dos ultimos 3 tokens (ou 2 tokens) no historico para rascunho em 0ms
  for n in (3, 2):
    if len(historico) <= n + 1:
      continue
    padrao = historico[-n:]
    limite = len(historico) - n
    for i in range(limite - 1, -1, -1):
      if historico[i : i + n] == padrao:
        inicio = i + n
        fim = min(len(historico), inicio + k_max)
        if fim > inicio:
          return historico[inicio:fim]
  return []

def rodar_benchmark(
    t_lib, d_lib, helper, titulo: str, prompt: str, max_gen: int = 56
):
  print(f"================ {titulo} ================")
  toks = helper.encode_chatml(prompt)
  print(f"Prompt: {len(toks)} tokens\n")

  # --- 1. REFERENCIA: 4B-Q8_0 PURO (4 threads) ---
  for i, tid in enumerate(toks):
    t_lib.llm_forward(tid, i, 1 if i == len(toks) - 1 else 0)

  pos = len(toks)
  nxt = int(t_lib.llm_sample_greedy())
  ref_out = []
  t0 = time.perf_counter()
  for _ in range(max_gen):
    if nxt in (TOK_ENDOFTEXT, TOK_IM_END):
      break
    ref_out.append(decode_tid(t_lib, nxt))
    t_lib.llm_forward(nxt, pos, 1)
    nxt = int(t_lib.llm_sample_greedy())
    pos += 1
  dt_ref = time.perf_counter() - t0
  texto_ref = "".join(ref_out)
  print(
      f"[4B-Q8 PURO 4T] {len(ref_out)} toks em {dt_ref:.2f}s"
      f" ({len(ref_out)/dt_ref:.2f} tok/s)"
  )
  print("Texto ref    :", texto_ref, "\n")

  # --- 2. SPECULATIVE N-GRAM + DRAFT 0.6B-Q4_0 (BATCH=8, 4 threads) ---
  for i, tid in enumerate(toks):
    t_lib.llm_forward(tid, i, 1 if i == len(toks) - 1 else 0)
    d_lib.llm_forward(tid, i, 1 if i == len(toks) - 1 else 0)

  pos = len(toks)
  nxt = int(t_lib.llm_sample_greedy())
  historico = list(toks)
  bufs = np.zeros((8, 151936), dtype=np.float32)
  ptrs = (ctypes.c_uint64 * 8)(*[bufs[k].ctypes.data for k in range(8)])

  spec_out = []
  aceitos_tot, tent_tot, ngram_hits = 0, 0, 0
  k_dinamico = 4
  t1 = time.perf_counter()

  while len(spec_out) < max_gen:
    if nxt in (TOK_ENDOFTEXT, TOK_IM_END):
      break
    spec_out.append(decode_tid(t_lib, nxt))
    historico.append(nxt)

    # 1) Tenta N-gram lookup de 0ms no contexto antes de rodar 0.6B
    cands = buscar_ngram(historico, k_max=7)
    if cands:
      ngram_hits += 1
      # Avanca draft apenas com nxt para manter KV sincronizado caso precise depois
      d_lib.llm_forward(nxt, pos, 0)
    else:
      # 2) Draft 0.6B-Q4_0 propoe k_dinamico tokens
      cands = []
      cur_d = nxt
      for j in range(k_dinamico):
        d_lib.llm_forward(cur_d, pos + j, 1)
        cur_d = int(d_lib.llm_sample_greedy())
        cands.append(cur_d)
        if cur_d in (TOK_ENDOFTEXT, TOK_IM_END):
          break

    # 3) Target 4B-Q8_0 verifica [nxt] + cands em UMA passada batched
    lote = [nxt] + cands
    n_lote = len(lote)
    arr = (ctypes.c_uint32 * n_lote)(*lote)
    t_lib.llm_forward_batchN_logits(arr, n_lote, pos, ptrs)
    preds = [int(np.argmax(bufs[k])) for k in range(n_lote)]

    acc = 0
    tent_tot += len(cands)
    for k, cand in enumerate(cands):
      if preds[k] == cand:
        acc += 1
        if cand in (TOK_ENDOFTEXT, TOK_IM_END):
          nxt = cand
          break
        if len(spec_out) < max_gen:
          spec_out.append(decode_tid(t_lib, cand))
          historico.append(cand)
          # Mantem draft sincronizado nos tokens aceitos via N-gram
          if ngram_hits > 0:
            d_lib.llm_forward(cand, pos + k + 1, 0)
      else:
        nxt = preds[k]
        break
    else:
      nxt = preds[-1]

    # Ajusta lookahead dinamicamente conforme aceitacao
    if acc == len(cands) and k_dinamico < 7:
      k_dinamico += 1
    elif acc == 0 and k_dinamico > 3:
      k_dinamico -= 1

    aceitos_tot += acc
    pos += acc + 1

  dt_spec = time.perf_counter() - t1
  texto_spec = "".join(spec_out)
  taxa = (aceitos_tot / tent_tot * 100.0) if tent_tot else 0.0
  speedup = (dt_ref / dt_spec) if dt_spec > 0 else 0.0
  print(
      f"[SPEC NGRAM+8 ] {len(spec_out)} toks em {dt_spec:.2f}s"
      f" ({len(spec_out)/dt_spec:.2f} tok/s | Aceitacao: {taxa:.1f}% |"
      f" NgramHits: {ngram_hits} | Speedup: {speedup:.2f}x)"
  )
  print("Texto spec   :", texto_spec)
  print("Identico ao 4B-Q8 puro?:", texto_ref == texto_spec, "\n")

def main():
  t_lib = carregar_dll(
      "./build_win64/llm_core.dll", "models/qwen3-4b-q8_0.asmbin"
  )
  d_lib = carregar_dll(
      "./build_win64/llm_core_draft.dll", "models/qwen3-0.6b-q4_0.asmbin"
  )

  helper = s.AsmLLMEngine.__new__(s.AsmLLMEngine)
  helper.lib = t_lib

  prompt_extracao = (
      "<|im_start|>user\nRepita exatamente a lista de arquivos abaixo sem"
      " alterar uma unica letra:\n"
      "- qwen3-0.6b-q4_0.asmbin: 345477312 bytes\n"
      "- qwen3-1.7b-q4_0.asmbin: 978223296 bytes\n"
      "- qwen3-4b-q8_0.asmbin: 4284422336 bytes<|im_end|>\n"
      "<|im_start|>assistant\n<think>\n</think>\n"
  )
  prompt_code = (
      "<|im_start|>user\nEscreva uma funcao Python chamada fatorial(n) usando"
      " recursao e mostre um exemplo de uso com n=5.<|im_end|>\n"
      "<|im_start|>assistant\n<think>\n</think>\n"
  )

  rodar_benchmark(
      t_lib,
      d_lib,
      helper,
      "TESTE 1: EXTRACAO CONTEXTO (N-GRAM + BATCH=8)",
      prompt_extracao,
      max_gen=56,
  )
  rodar_benchmark(
      t_lib,
      d_lib,
      helper,
      "TESTE 2: CODIGO PYTHON (N-GRAM + BATCH=8)",
      prompt_code,
      max_gen=56,
  )

if __name__ == "__main__":
  main()
