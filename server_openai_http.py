import argparse
import ctypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import threading
import time
import uuid
import os
from cluster_batch_engine import ClusterMultiBatchCoordinator

engine: FastAsmLLMEngine | None = None
coordinator: ClusterMultiBatchCoordinator | None = None

BASE_DIR = Path(__file__).resolve().parent
DLL_PATH = BASE_DIR / "llm_core.dll"

MODELOS_DISPONIVEIS = {
    # Aliases curtos
    "0.6b": BASE_DIR / "models" / "qwen3-0.6b-q4_0.asmbin",
    "0.6b-q4k": BASE_DIR / "models" / "qwen3-0.6b-q4_k.asmbin",
    "0.6b-q8": BASE_DIR / "models" / "qwen3-0.6b-q8_0.asmbin",
    "1.7b": BASE_DIR / "models" / "qwen3-1.7b-q4_0.asmbin",
    "1.7b-q4k": BASE_DIR / "models" / "qwen3-1.7b-q4_k.asmbin",
    "1.7b-q8": BASE_DIR / "models" / "qwen3-1.7b-q8_0.asmbin",
    "4b": BASE_DIR / "models" / "qwen3-4b-q4_0.asmbin",
    "4b-q4k": BASE_DIR / "models" / "qwen3-4b-q4_k.asmbin",
    "4b-q8": BASE_DIR / "models" / "qwen3-4b-q8_0.asmbin",
    # IDs completos para clientes OpenAI / OpenCode
    "qwen3-0.6b-q4_0-asm": BASE_DIR / "models" / "qwen3-0.6b-q4_0.asmbin",
    "qwen3-0.6b-q4_k-asm": BASE_DIR / "models" / "qwen3-0.6b-q4_k.asmbin",
    "qwen3-0.6b-q8_0-asm": BASE_DIR / "models" / "qwen3-0.6b-q8_0.asmbin",
    "qwen3-1.7b-q4_0-asm": BASE_DIR / "models" / "qwen3-1.7b-q4_0.asmbin",
    "qwen3-1.7b-q4_k-asm": BASE_DIR / "models" / "qwen3-1.7b-q4_k.asmbin",
    "qwen3-1.7b-q8_0-asm": BASE_DIR / "models" / "qwen3-1.7b-q8_0.asmbin",
    "qwen3-4b-q4_0-asm": BASE_DIR / "models" / "qwen3-4b-q4_0.asmbin",
    "qwen3-4b-q4_k-asm": BASE_DIR / "models" / "qwen3-4b-q4_k.asmbin",
    "qwen3-4b-q8_0-asm": BASE_DIR / "models" / "qwen3-4b-q8_0.asmbin",
    # Retrocompatibilidade com nomes anteriores
    "qwen3-1.7b-asm": BASE_DIR / "models" / "qwen3-1.7b-q4_0.asmbin",
    "qwen3-0.6b-asm": BASE_DIR / "models" / "qwen3-0.6b-q4_0.asmbin",
    "qwen3-1.7b-q8-asm": BASE_DIR / "models" / "qwen3-1.7b-q8_0.asmbin",
    "qwen3-0.6b-q8-asm": BASE_DIR / "models" / "qwen3-0.6b-q8_0.asmbin",
    "qwen3-4b-asm": BASE_DIR / "models" / "qwen3-4b-q4_k.asmbin",
}

TOK_IM_START = 151644
TOK_IM_END = 151645
TOK_ENDOFTEXT = 151643
SPECIAL_MAP = {
    "<|im_start|>": TOK_IM_START,
    "<|im_end|>": TOK_IM_END,
    "<|endoftext|>": TOK_ENDOFTEXT,
}
VERBOSE_CONSOLE = True


class FastAsmLLMEngine:

  def __init__(
      self,
      dll_path: Path,
      model_path: Path,
      max_ctx: int = 8192,
      threads: int = 4,
  ):
    self.dll_path = Path(dll_path)
    self.model_path = Path(model_path)
    self.max_ctx = int(max_ctx)
    self.threads = int(threads)
    self.lock = threading.Lock()
    self.kv_cache = []
    self.draft_lib = None
    self.draft_kv_cache = []
    self.spec_bufs = None
    self.spec_ptrs = None
    self._carregar_dll()
    self._inicializar_modelo(self.model_path, self.max_ctx)
    self.ultimo_resultado_tool = ""

  def _carregar_dll(self):
    self.lib = ctypes.WinDLL(str(self.dll_path))
    self.lib.llm_init.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    self.lib.llm_init.restype = ctypes.c_int

    self.lib.llm_shutdown.argtypes = []
    self.lib.llm_shutdown.restype = None

    self.lib.llm_encode_bpe.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint64,
    ]
    self.lib.llm_encode_bpe.restype = ctypes.c_uint64

    self.lib.llm_decode_token.argtypes = [
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_uint64,
    ]
    self.lib.llm_decode_token.restype = ctypes.c_int64

    self.lib.llm_forward.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_uint32,
    ]
    self.lib.llm_forward.restype = ctypes.POINTER(ctypes.c_float)

    self.lib.llm_prefill.argtypes = [
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    self.lib.llm_prefill.restype = ctypes.POINTER(ctypes.c_float)

    self.lib.llm_sample_greedy.restype = ctypes.c_uint64

    if hasattr(self.lib, "llm_forward_batchN_logits"):
      self.lib.llm_forward_batchN_logits.argtypes = [
          ctypes.c_void_p,
          ctypes.c_uint64,
          ctypes.c_uint64,
          ctypes.c_void_p,
      ]
      self.lib.llm_forward_batchN_logits.restype = None

  def _inicializar_modelo(self, model_path: Path, max_ctx: int):
    if getattr(self, "inicializado", False):
      self.lib.llm_shutdown()
      self.inicializado = False
      k32 = ctypes.WinDLL("kernel32", use_last_error=True)
      k32.FreeLibrary.argtypes = [ctypes.c_void_p]
      k32.FreeLibrary.restype = ctypes.c_int
      k32.FreeLibrary(ctypes.c_void_p(self.lib._handle))
      self._carregar_dll()

    rc = self.lib.llm_init(
        str(model_path).encode("utf-8"), int(max_ctx), self.threads
    )
    if rc != 0:
      raise RuntimeError(f"Falha ao inicializar {model_path} (codigo {rc})")
    self.inicializado = True
    self.model_path = Path(model_path)
    self.max_ctx = int(max_ctx)
    self.vocab_size = 151936
    self.kv_cache = []
    self.ultimo_resultado_tool = ""
    print(
        f"[ASM-HTTP] Modelo ativo: {self.model_path.name} |"
        f" max_ctx={self.max_ctx} | threads={self.threads}",
        flush=True,
    )

  def garantir_configuracao(
      self, model_req: str | None = None, ctx_req: int | None = None
  ):
    novo_modelo = self.model_path
    if model_req:
      chave = model_req.strip().lower()
      if chave in MODELOS_DISPONIVEIS:
        candidato = MODELOS_DISPONIVEIS[chave]
      else:
        nome_arq = chave if chave.endswith(".asmbin") else f"{chave}.asmbin"
        candidato = BASE_DIR / "models" / nome_arq
      if candidato.exists():
        novo_modelo = candidato

    novo_ctx = self.max_ctx
    if ctx_req is not None:
      novo_ctx = max(512, min(8192, int(ctx_req)))

    if novo_modelo != self.model_path or novo_ctx != self.max_ctx:
      print(
          f"\n[ASM-HTTP] Trocando configuracao: modelo={novo_modelo.name} |"
          f" max_ctx={novo_ctx}...",
          flush=True,
      )
      self._inicializar_modelo(novo_modelo, novo_ctx)

  def encode_chatml(self, texto: str) -> list[int]:
    tokens = []
    partes = re.split(r"(<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>)", texto)
    for p in partes:
      if not p:
        continue
      if p in SPECIAL_MAP:
        tokens.append(SPECIAL_MAP[p])
      else:
        b = p.encode("utf-8")
        cap = len(b) + 16
        arr = (ctypes.c_uint32 * cap)()
        n = self.lib.llm_encode_bpe(b, len(b), arr, cap)
        tokens.extend(arr[:n])
    return tokens

  def decode_token(self, tid: int) -> str:
    buf = ctypes.create_string_buffer(256)
    n = self.lib.llm_decode_token(tid, buf, 256)
    if n <= 0:
      return ""
    return buf.raw[:n].decode("utf-8", errors="replace")

  def _garantir_draft(self) -> bool:
    if self.model_path.name.lower() != "qwen3-4b-q8_0.asmbin":
      return False
    if not hasattr(self.lib, "llm_forward_batchN_logits"):
      return False
    if self.draft_lib is not None:
      return True

    draft_dll = self.dll_path.parent / "llm_core_draft.dll"
    draft_model = BASE_DIR / "models" / "qwen3-0.6b-q4_0.asmbin"
    if not draft_dll.exists() or not draft_model.exists():
      return False

    dlib = ctypes.CDLL(str(draft_dll))
    dlib.llm_init.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    dlib.llm_init.restype = ctypes.c_int
    rc = dlib.llm_init(
        str(draft_model).encode("utf-8"), self.max_ctx, self.threads
    )
    if rc != 0:
      return False

    dlib.llm_forward.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_uint32,
    ]
    dlib.llm_forward.restype = ctypes.POINTER(ctypes.c_float)
    dlib.llm_prefill.argtypes = [
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    dlib.llm_prefill.restype = ctypes.POINTER(ctypes.c_float)
    dlib.llm_sample_greedy.restype = ctypes.c_uint64

    self.draft_lib = dlib
    self.draft_kv_cache = []
    self.spec_bufs = [(ctypes.c_float * self.vocab_size)() for _ in range(8)]
    self.spec_ptrs = (ctypes.c_uint64 * 8)(
        *[ctypes.addressof(self.spec_bufs[k]) for k in range(8)]
    )
    print(
        "[ASM-HTTP] Speculative Draft ativo: qwen3-0.6b-q4_0.asmbin (N-gram +"
        " Batch=8)",
        flush=True,
    )
    return True

  @staticmethod
  def _buscar_ngram(historico: list[int], k_max: int = 7) -> list[int]:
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

  def _decode_especulativo(
      self,
      toks_prompt: list[int],
      pos: int,
      max_tokens: int,
      on_token=None,
  ) -> list[str]:
    # Sincroniza KV-cache do draft (0.6B-Q4_0) com o prefixo atual
    pref_d = 0
    lim_d = min(len(self.draft_kv_cache), max(0, len(toks_prompt) - 1))
    while (
        pref_d < lim_d
        and self.draft_kv_cache[pref_d] == toks_prompt[pref_d]
    ):
      pref_d += 1
    self.draft_kv_cache = self.draft_kv_cache[:pref_d]
    novos_d = toks_prompt[pref_d:]
    if novos_d:
      arr_d = (ctypes.c_uint32 * len(novos_d))(*novos_d)
      self.draft_lib.llm_prefill(arr_d, len(novos_d), pref_d)
      self.draft_kv_cache.extend(novos_d)

    nxt = int(self.lib.llm_sample_greedy())
    historico = list(toks_prompt)
    saida = []
    k_dinamico = 4

    while len(saida) < max_tokens and pos < self.max_ctx:
      if nxt in (TOK_ENDOFTEXT, TOK_IM_END):
        break

      pedaco = self.decode_token(nxt)
      saida.append(pedaco)
      historico.append(nxt)
      if VERBOSE_CONSOLE:
        print(pedaco, end="", flush=True)
      if on_token is not None:
        on_token(pedaco)

      ultimos = "".join(saida[-8:])
      if "</tool_call>" in ultimos or "</tool_response>" in ultimos:
        # Sincroniza posicao final antes de sair
        self.lib.llm_forward(nxt, pos, 0)
        self.kv_cache.append(nxt)
        self.draft_lib.llm_forward(nxt, pos, 0)
        self.draft_kv_cache.append(nxt)
        break

      if pos + 1 >= self.max_ctx:
        break

      # 1) N-gram lookup de 0ms no contexto
      cands = self._buscar_ngram(historico, k_max=7)
      usou_ngram = bool(cands)
      if usou_ngram:
        self.draft_lib.llm_forward(nxt, pos, 0)
        if len(self.draft_kv_cache) == pos:
          self.draft_kv_cache.append(nxt)
        else:
          self.draft_kv_cache = self.draft_kv_cache[:pos] + [nxt]
      else:
        # 2) Draft 0.6B-Q4_0 propoe k_dinamico tokens
        cands = []
        cur_d = nxt
        max_k = min(k_dinamico, self.max_ctx - pos - 1, 7)
        for j in range(max_k):
          self.draft_lib.llm_forward(cur_d, pos + j, 1)
          if len(self.draft_kv_cache) == pos + j:
            self.draft_kv_cache.append(cur_d)
          else:
            self.draft_kv_cache = self.draft_kv_cache[: pos + j] + [cur_d]
          cur_d = int(self.draft_lib.llm_sample_greedy())
          cands.append(cur_d)
          if cur_d in (TOK_ENDOFTEXT, TOK_IM_END):
            break

      if not cands:
        self.lib.llm_forward(nxt, pos, 1)
        self.kv_cache.append(nxt)
        nxt = int(self.lib.llm_sample_greedy())
        pos += 1
        continue

      # 3) Target 4B-Q8_0 verifica [nxt] + cands em uma passada batched
      lote = [nxt] + cands
      n_lote = len(lote)
      arr = (ctypes.c_uint32 * n_lote)(*lote)
      self.lib.llm_forward_batchN_logits(arr, n_lote, pos, self.spec_ptrs)
      preds = [
          max(range(self.vocab_size), key=self.spec_bufs[k].__getitem__)
          for k in range(n_lote)
      ]

      self.kv_cache.append(nxt)
      acc = 0
      parar = False
      for k, cand in enumerate(cands):
        if preds[k] == cand:
          acc += 1
          self.kv_cache.append(cand)
          if usou_ngram:
            self.draft_lib.llm_forward(cand, pos + k + 1, 0)
            self.draft_kv_cache = self.draft_kv_cache[: pos + k + 1] + [cand]
          if cand in (TOK_ENDOFTEXT, TOK_IM_END):
            nxt = cand
            parar = True
            break
          if len(saida) < max_tokens:
            p_acc = self.decode_token(cand)
            saida.append(p_acc)
            historico.append(cand)
            if VERBOSE_CONSOLE:
              print(p_acc, end="", flush=True)
            if on_token is not None:
              on_token(p_acc)
            ult = "".join(saida[-8:])
            if "</tool_call>" in ult or "</tool_response>" in ult:
              parar = True
              break
        else:
          nxt = preds[k]
          break
      else:
        nxt = preds[-1]

      # Mantem draft_kv_cache alinhado ate pos + acc
      self.draft_kv_cache = self.draft_kv_cache[: pos + acc + 1]

      if acc == len(cands) and k_dinamico < 7:
        k_dinamico += 1
      elif acc == 0 and k_dinamico > 3:
        k_dinamico -= 1

      pos += acc + 1
      if parar:
        break

    return saida


  def gerar_com_prefix_cache(
      self,
      prompt: str,
      max_tokens: int = 4096,
      temp: float = 0.0,
      on_token=None,
  ) -> str:
    toks = self.encode_chatml(prompt)
    reserva_saida = min(int(max_tokens), 4096)
    limite_prompt = max(256, self.max_ctx - reserva_saida - 16)
    if len(toks) > limite_prompt:
      # Preserva os primeiros 256 tokens (system) + cauda recente
      toks = toks[:256] + toks[-(limite_prompt - 256) :]
      self.kv_cache = self.kv_cache[:256]

    prefixo_comum = 0
    lim = min(len(self.kv_cache), max(0, len(toks) - 1))
    while (
        prefixo_comum < lim and self.kv_cache[prefixo_comum] == toks[prefixo_comum]
    ):
      prefixo_comum += 1

    self.kv_cache = self.kv_cache[:prefixo_comum]
    novos = toks[prefixo_comum:]

    if VERBOSE_CONSOLE:
      print(
          f"\n[ASM-HTTP] Prompt: {len(toks)} toks (Cache hit: {prefixo_comum} |"
          f" Prefill novo: {len(novos)} toks)...",
          flush=True,
      )

    t0_pf = time.perf_counter()
    pos = prefixo_comum
    last_ptr = None
    end_pf = min(len(toks), self.max_ctx)
    total_novos = max(0, end_pf - pos)
    self.prefill_pct = 0 if total_novos > 0 else 100
    BLOCO = 32

    while pos < end_pf:
      chunk_len = min(BLOCO, end_pf - pos)
      arr_pf = (ctypes.c_uint32 * chunk_len)(*toks[pos : pos + chunk_len])
      last_ptr = self.lib.llm_prefill(arr_pf, chunk_len, pos)
      self.kv_cache.extend(toks[pos : pos + chunk_len])
      pos += chunk_len
      feitos = pos - prefixo_comum
      self.prefill_pct = int((feitos / max(total_novos, 1)) * 100)
      if VERBOSE_CONSOLE and total_novos > BLOCO and feitos < total_novos:
        print(
            f"  [Prefill batch32] {feitos}/{total_novos} toks"
            f" ({time.perf_counter() - t0_pf:.1f}s)...",
            flush=True,
        )

    self.prefill_pct = 100
    dt_p = time.perf_counter() - t0_pf
    
    if VERBOSE_CONSOLE and novos:
      print(
          f"[ASM-HTTP] Prefill concluido em {dt_p:.2f}s"
          f" ({len(novos)/max(dt_p, 1e-6):.2f} tok/s). Gerando:",
          flush=True,
      )

    if temp <= 0.05 and last_ptr is not None and self._garantir_draft():
      t1 = time.perf_counter()
      saida = self._decode_especulativo(toks, pos, max_tokens, on_token=on_token)
      dt_d = time.perf_counter() - t1
      if VERBOSE_CONSOLE:
        print(
            f"\n[ASM-HTTP] Fim decode (Speculative): {len(saida)} toks em"
            f" {dt_d:.2f}s ({len(saida)/max(dt_d, 1e-6):.2f} tok/s)",
            flush=True,
        )
      return "".join(saida)

    saida = []
    self._tids_loop = []
    self.abortou_por_loop = False
    self.abortou_por_conta = False

    t1 = time.perf_counter()
    for _ in range(max_tokens):
      if pos >= self.max_ctx:
        break
      if temp <= 0.05 or last_ptr is None:
        tid = int(self.lib.llm_sample_greedy())
      else:
        import math
        import random

        inv_t = 1.0 / max(temp, 1e-4)
        raw_logits = [last_ptr[i] * inv_t for i in range(self.vocab_size)]
        max_l = max(raw_logits)
        probs = [math.exp(v - max_l) for v in raw_logits]
        tid = random.choices(range(self.vocab_size), weights=probs, k=1)[0]

      if tid in (TOK_ENDOFTEXT, TOK_IM_END):
        break

      pedaco = self.decode_token(tid)
      saida.append(pedaco)
      if not hasattr(self, "_tids_loop"):
        self._tids_loop = []
      self._tids_loop.append(tid)
      if VERBOSE_CONSOLE:
        print(pedaco, end="", flush=True)
      if on_token is not None:
        on_token(pedaco)

      # Detecta loop de blocos medios (4..11 toks x4) ou frases inteiras (12..64 toks x3)
      loop_detectado = False
      n_g = len(self._tids_loop)
      for k in range(4, 65):
        reps = 4 if k < 12 else 3
        if n_g >= reps * k:
          b1 = self._tids_loop[-k:]
          if all(
              self._tids_loop[-(r + 1) * k : -r * k] == b1
              for r in range(1, reps)
          ):
            loop_detectado = True
            break
      if loop_detectado:
        self.abortou_por_loop = True
        if VERBOSE_CONSOLE:
          print(
              "\n[ASM-HTTP] Loop repetitivo detectado — abortando decode.",
              flush=True,
          )
        break

      # Detecta conta aritmetica passo-a-passo dentro de <think> (2+ igualdades)
      if pedaco in ("\n", ".", " ") and len(saida) >= 20:
        txt_atual = "".join(saida)
        if "</think>" not in txt_atual and "<tool_call>" not in txt_atual:
          eqs = re.findall(
              r"\b\d[\d,\.]*\s*[\+\-\*\/]\s*\d[\d,\.]*\s*=\s*\d",
              txt_atual,
          )
          if len(eqs) >= 2:
            self.abortou_por_conta = True
            if VERBOSE_CONSOLE:
              print(
                  "\n[ASM-HTTP] Conta passo-a-passo detectada no <think> —"
                  " convertendo para <tool_call>...",
                  flush=True,
              )
            break

      ultimos = "".join(saida[-8:])
      if "</tool_call>" in ultimos or "</tool_response>" in ultimos:
        break

      if pos >= self.max_ctx - 1:
        break
      last_ptr = self.lib.llm_forward(tid, pos, 1)
      self.kv_cache.append(tid)
      pos += 1

    self._tids_loop = []
    dt_d = time.perf_counter() - t1
    if VERBOSE_CONSOLE:
      print(
          f"\n[ASM-HTTP] Fim decode: {len(saida)} toks em {dt_d:.2f}s"
          f" ({len(saida)/max(dt_d, 1e-6):.2f} tok/s)",
          flush=True,
      )
    return "".join(saida)

from cluster_batch_engine import ClusterMultiBatchCoordinator

engine: FastAsmLLMEngine | None = None
coordinator: ClusterMultiBatchCoordinator | None = None


def _extrair_texto(content) -> str:
  if isinstance(content, str):
    return content
  if isinstance(content, list):
    return " ".join(
        p.get("text", "") for p in content if isinstance(p, dict)
    ).strip()
  return str(content or "")


def _delegar_para_8081(tarefa: str) -> str:
  import urllib.request

  payload = json.dumps(
      {
          "model": "qwen3-0.6b-q8-agente",
          "messages": [{"role": "user", "content": tarefa}],
          "temperature": 0.0,
          "max_tokens": 1024,
          "stream": False,
      },
      ensure_ascii=False,
  ).encode("utf-8")
  url_81 = f"http://127.0.0.1:{8081}/v1/chat/completions"
  req = urllib.request.Request(
      url_81,
      data=payload,
      headers={"Content-Type": "application/json"},
      method="POST",
  )
  with urllib.request.urlopen(req, timeout=240) as resp:
    data = json.loads(resp.read().decode("utf-8"))
  return data["choices"][0]["message"]["content"]


def formatar_mensagens_chatml(
    messages: list[dict], tools: list[dict] | None, permitir_reasoning: bool = True
) -> str:
  nome_tool = "executar_tarefa_local"
  for t in tools or []:
    fn_name = t.get("function", t).get("name", "")
    if "executar_tarefa_local" in fn_name:
      nome_tool = fn_name
      break

  schema_delegacao = json.dumps(
      {
          "name": nome_tool,
          "description": (
              "Delega uma tarefa de inspecao, comando ou calculo exato"
              " (listar pastas, verificar tamanhos, ler arquivos, consultar"
              " sistema ou calcular somas/expressoes) ao agente local."
          ),
          "parameters": {
              "type": "object",
              "properties": {
                  "tarefa": {
                      "type": "string",
                      "description": (
                          "Tarefa completa e explicita. Se envolver calculo"
                          " sobre valores ja conhecidos, inclua os numeros"
                          " exatos na expressao (ex: calcular A + B)."
                      ),
                  }
              },
              "required": ["tarefa"],
          },
      },
      ensure_ascii=False,
  )

#  sys_base = (
#      "Voce e o Qwen3, um assistente de IA local rodando em ambiente Windows.\n"
#      f"<tools>\n{schema_delegacao}\n</tools>\n"
#      "### Diretrizes de Raciocinio (<think>)\n"
#      "- Antes de chamar uma ferramenta: pense em no maximo 1 frase curta,"
#      " literal e objetiva. Nunca altere extensoes ou nomes fornecidos pelo"
#      " usuario.\n"
#      "- Ao analisar dados ja recebidos: raciocine o necessario para comparar"
#      " todos os valores ate a ultima linha e responder com precisao.\n"
#      "- Quando a tarefa pedir uma conta aritmetica sobre numeros ja fornecidos:"
#      " PROIBIDO fazer contas mentais ou step by step; apenas extraia os valores"
#      " inteiros exatos e delegue"
#      f' para {nome_tool} detalhando "calcular EXPRESSAO_MATEMATICA".'
#      ' Para consultas de hardware, memoria, rede ou sistema, nunca use a palavra "calcular" —'
#      ' use "obter" ou "executar".\n'
#      "### Fases de Operacao\n"
#      "1. **Resposta Direta (sem ferramenta):** Para duvidas conceituais,"
#      " pedidos de ajuda ('como posso...', 'qual comando...', 'me ajuda...'),"
#      " explicacoes de codigo ou leitura de dados ja visiveis em [Saida do"
#      " ultimo comando executado], responda diretamente em portugues de"
#      " maneira clara e conversacional.\n"
#      "2. **Delegacao (com ferramenta):** Apenas quando o usuario pedir"
#      " explicitamente para executar uma acao, obter um dado real da maquina"
#      " ou calcular uma expressao numerica, emita imediatamente apos o <think>"
#      " curto (se envolver comandos longos como systeminfo, ipconfig, set ou"
#      " tasklist, inclua obrigatoriamente na tarefa o termo de filtro em"
#      " portugues PT-BR, ex: 'filtrando por TERMO_FILTRO':\n"
#      f'<tool_call>\n{{"name": "{nome_tool}", "arguments": {{"tarefa":'
#      ' "descricao objetiva do que obter ou calcular (so cite um comando'
#      ' especifico como systeminfo ou powershell se o usuario citar), adicione filtros'
#      ' convenientes para o comando e parametros necessarios"}}}}\n</tool_call>\n'
#      "3. **Sintese (<tool_response>):** Com os dados retornados, responda em"
#      " portugues. Se a execução retornar erro, NUNCA repita o mesmo comando;"
#      " reformule a chamada uma vez e se persistir, informe o motivo sem"
#      " inventar valores. Se o retorno vier vazio ('sem saida'), nao invente"
#      " nem estime valores, apenas informe que a saida veio vazia."
#  )

  ult_user_low = ""
  for m in reversed(messages):
    if m.get("role") == "user":
      ult_user_low = _extrair_texto(m.get("content")).lower()
      break

  eh_pergunta_conceitual = any(
      g in ult_user_low
      for g in (
          "quais sao",
          "quais são",
          "quais os comando",
          "qual o comando",
          "qual comando",
          "nao e pra executar",
          "não é pra executar",
          "nao execute",
          "não execute",
          "sem executar",
          "apenas list",
          "apenas mostr",
          "me explique",
          "como funciona",
      )
  ) and not any(
      a in ult_user_low
      for a in ("execute ", "rode ", "descubra ", "descobre ", "verifique ")
  )

  if eh_pergunta_conceitual:
    sys_base = (
        "Voce e o Qwen3, um assistente de IA local rodando em ambiente Windows.\n"
        "Responda diretamente em portugues de maneira clara, objetiva e"
        " completa.\n"
        "Nao emita blocos <tool_call> nem execute comandos; apenas explique ou"
        " liste os comandos solicitados pelo usuario."
    )
  else:
    sys_base = (
        "Voce e o Qwen3, um assistente de IA local em Windows PT-BR.\n"
        f"<tools>\n{schema_delegacao}\n</tools>\n"
        "### Ferramentas do Agente Executor (8081) — Use Prioritariamente\n"
        "- **check_file_exists(file_path):** listar diretorio inteiro ou"
        " verificar arquivo exato (nunca use curingas nem extensao solta).\n"
        "- **read_file(file_path):** ler conteudo de arquivos de texto/codigo.\n"
        "- **run_command(command):** consultas no Windows PT-BR (WMIC,"
        " PowerShell, systeminfo, ipconfig), comandos Unix via `wsl` ou"
        " scripts Python. Em comandos potencialmente longos (systeminfo,"
        " ipconfig, tasklist, set), filtre com `| findstr /i`"
        " ou `| Select-Object` usando termos adequados.\n"
        "- **run_command('calcular EXPRESSAO_MATEMATICA'):** contas aritmeticas"
        " com numeros ja conhecidos no contexto.\n"
        "### Diretrizes de Raciocinio (<think>)\n"
        "- Escolha a ferramenta ou comando adequado dentro de <think>, feche"
        " </think> e emita <tool_call>.\n"
        "- Ao analisar dados recebidos, compare todos os valores ate a ultima"
        " linha antes de responder.\n"
        "### Fases de Operacao\n"
        "1. **Resposta Direta (sem <tool_call>):** Para perguntas conceituais"
        " ('quais sao...', 'qual o comando...', 'como posso...'), explicacoes"
        " ou pedidos com 'nao execute' / 'apenas liste', responda direto em"
        " portugues.\n"
        "2. **Delegacao:**\n"
        f'<tool_call>\n{{"name": "{nome_tool}", "arguments": {{"tarefa":'
        ' "ferramenta prioritaria ou comando exato"}}}}\n</tool_call>\n'
        "3. **Sintese (<tool_response>):** Responda em portugues com base nos"
        " dados retornados. Se houver erro, nunca repita o mesmo comando"
        " (tente uma alternativa valida ou informe o motivo); se a saida vier"
        " vazia, apenas informe sem inventar valores."
    )

  sys_cliente = [
      _extrair_texto(m.get("content")).strip()
      for m in messages
      if m.get("role") == "system" and _extrair_texto(m.get("content")).strip()
  ]
  if sys_cliente:
    sys_base += "\n\n### Instrucoes do Modo Ativo\n" + "\n".join(sys_cliente)

  partes = [f"<|im_start|>system\n{sys_base}<|im_end|>\n"]
  ja_tem_tool_no_turno = any(m.get("role") == "tool" for m in messages)

  # Monta historico limpo dos turnos anteriores (ate 6 mensagens recentes) + pergunta atual
  mensagens_limpas = []
  for m in messages:
    role = m.get("role", "")
    if role not in ("user", "assistant"):
      continue
    if role == "assistant" and m.get("tool_calls") and not _extrair_texto(m.get("content")).strip():
      continue
    raw_txt = _extrair_texto(m.get("content"))
    txt = re.sub(
        r"<(system-reminder|environment|project-context|instructions|attached_files|tools|think|tool_call|tool_response)>.*?</\1>",
        "",
        raw_txt,
        flags=re.DOTALL,
    ).strip()
    if (
        not txt
        or txt.lower().startswith("@agente")
        or "continue from where you left off" in txt.lower()
    ):
      continue
    mensagens_limpas.append((role, txt))

  historico_previo = mensagens_limpas[:-1][-6:]
  for role_h, txt_h in historico_previo:
    if role_h == "user":
      partes.append(f"<|im_start|>user\n{txt_h}<|im_end|>\n")
    else:
      partes.append(
          f"<|im_start|>assistant\n<think>\n</think>\n{txt_h}<|im_end|>\n"
      )

  ultima_pergunta = (
      mensagens_limpas[-1][1]
      if mensagens_limpas and mensagens_limpas[-1][0] == "user"
      else ""
  )

  ultimo_dado = getattr(engine, "ultimo_resultado_tool", "")
  low_perg = ultima_pergunta.lower()
  ref_anterior = any(
      k in low_perg
      for k in (
          "mesma saida",
          "mesma saída",
          "ultimo comando",
          "último comando",
          "resultado anterior",
          "esse resultado",
          "desses arquivos",
          "esses arquivos",
          "lista acima",
          "dados acima",
          "anteriores",
      )
  )
  if ultimo_dado and not ja_tem_tool_no_turno and ref_anterior:
    trecho = ultimo_dado if len(ultimo_dado) <= 3000 else ultimo_dado[:3000]
    ultima_pergunta += (
        f"\n\n[Saida do ultimo comando executado]\n{trecho}"
    )
  if ultima_pergunta:
    partes.append(f"<|im_start|>user\n{ultima_pergunta}<|im_end|>\n")

  # Se estiver na 2a passada do turno, anexa apenas o tool_call e o tool_response atuais
  if ja_tem_tool_no_turno:
    for m in messages:
      role = m.get("role", "")
      if role == "assistant" and m.get("tool_calls"):
        tc_blocks = []
        for tc in m["tool_calls"]:
          fn = tc.get("function", {})
          args = fn.get("arguments", "{}")
          if isinstance(args, str):
            try:
              args = json.loads(args)
            except Exception:
              pass
          tc_blocks.append(
              f'<tool_call>\n{json.dumps({"name": fn.get("name"), "arguments": args}, ensure_ascii=False)}\n</tool_call>'
          )
        partes.append(
            f"<|im_start|>assistant\n<think>\n</think>\n{''.join(tc_blocks)}<|im_end|>\n"
        )
      elif role == "tool":
        content = _extrair_texto(m.get("content")).strip()
        partes.append(
            f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n"
        )

  if ja_tem_tool_no_turno:
    ultimo_tool_txt = ""
    for m in reversed(messages):
      if m.get("role") == "tool":
        ultimo_tool_txt = _extrair_texto(m.get("content")).lower()
        break
    teve_erro_tool = any(
        k in ultimo_tool_txt
        for k in (
            "erro",
            "error",
            "inválid",
            "invalid",
            "não é reconhecido",
            "not recognized",
            "sem saida",
            "exce",
            "falh",
        )
    )
    if teve_erro_tool and permitir_reasoning:
      partes.append("<|im_start|>assistant\n<think>\n")
    else:
      partes.append("<|im_start|>assistant\n<think>\n</think>\n")
  elif permitir_reasoning:
    partes.append("<|im_start|>assistant\n<think>\n")
  else:
    partes.append("<|im_start|>assistant\n<think>\n</think>\n")
  return "".join(partes)

def extrair_reasoning_e_tool_calls(
    texto_bruto: str, com_abertura_think: bool = True
) -> tuple[str | None, str | None, list[dict]]:
  completo = ("<think>\n" + texto_bruto) if com_abertura_think else texto_bruto

  reasoning = None
  m_think = re.search(r"<think>(.*?)</think>", completo, flags=re.DOTALL)
  if m_think:
    reasoning = m_think.group(1).strip() or None
    corpo = re.sub(
        r"<think>.*?</think>", "", completo, flags=re.DOTALL
    ).strip()
  elif "<think>" in completo and "</think>" not in completo:
    reasoning = completo.replace("<think>", "").strip()
    corpo = reasoning
  else:
    corpo = completo.strip()

  matches = re.findall(
      r'(\{"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{.*?\}\s*\})',
      corpo,
      re.DOTALL,
  )
  if not matches:
    corpo_limpo = re.sub(r"</?tool_call>", "", corpo).strip()
    return reasoning, (corpo_limpo or None), []

  tool_calls = []
  for raw_json in matches[:1]:
    try:
      obj = json.loads(raw_json, strict=False)
    except json.JSONDecodeError:
      saneado = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", raw_json)
      try:
        obj = json.loads(saneado, strict=False)
      except json.JSONDecodeError:
        continue

    tool_calls.append({
        "id": f"call_{uuid.uuid4().hex[:8]}",
        "type": "function",
        "function": {
            "name": obj.get("name", ""),
            "arguments": json.dumps(
                obj.get("arguments", {}), ensure_ascii=False
            ),
        },
    })

  texto_limpo = re.sub(
      r"<tool_call>.*?</tool_call>", "", corpo, flags=re.DOTALL
  )
  texto_limpo = re.sub(r"</?tool_call>", "", texto_limpo).strip()
  return reasoning, (texto_limpo or None), tool_calls


class OpenAIHandler(BaseHTTPRequestHandler):

  def _send_json(self, code: int, payload: dict):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    self.send_response(code)
    self.send_header("Content-Type", "application/json; charset=utf-8")
    self.send_header("Content-Length", str(len(body)))
    self.end_headers()
    self.wfile.write(body)

  def do_GET(self):
    if self.path.endswith("/models"):
      mapa_ids = [
          ("1.7b", "qwen3-1.7b-asm"),
          ("0.6b", "qwen3-0.6b-asm"),
          ("1.7b-q8", "qwen3-1.7b-q8-asm"),
          ("0.6b-q8", "qwen3-0.6b-q8-asm"),
      ]
      modelos = [
          {"id": mid, "object": "model"}
          for chave, mid in mapa_ids
          if MODELOS_DISPONIVEIS[chave].exists()
      ]
      self._send_json(200, {"object": "list", "data": modelos})
    else:
      self._send_json(404, {"error": "Not found"})

  def do_POST(self):
    if not self.path.endswith("/chat/completions"):
      self._send_json(404, {"error": "Not found"})
      return

    length = int(self.headers.get("Content-Length", 0))
    req = json.loads(self.rfile.read(length).decode("utf-8"))

    raw_messages = req.get("messages", [])
    messages = []
    pular_prox_assist = False
    for idx_m, m in enumerate(raw_messages):
      eh_ultima = idx_m == len(raw_messages) - 1
      if (
          not eh_ultima
          and m.get("role") == "user"
          and _extrair_texto(m.get("content")).strip().lower().startswith("@agente")
      ):
        pular_prox_assist = True
        continue
      if pular_prox_assist and m.get("role") == "assistant":
        pular_prox_assist = False
        continue
      pular_prox_assist = False
      messages.append(m)
    
    tools = req.get("tools")
    model_req = req.get("model", "qwen3-1.7b-asm")
    max_tokens = min(
        6144,
        int(req.get("max_tokens") or req.get("max_completion_tokens") or 4096),
    )  
    raw_temp = req.get("temperature")
    temp = float(raw_temp) if raw_temp is not None else 0.0
    stream = bool(req.get("stream", False))

    opts = req.get("options") if isinstance(req.get("options"), dict) else {}
    ctx_req = (
        req.get("num_ctx")
        or req.get("max_context")
        or req.get("context_length")
        or opts.get("num_ctx")
    )

    sys_txt = " ".join(
        _extrair_texto(m.get("content"))
        for m in messages
        if m.get("role") == "system"
    ).lower()
    ultima_msg = _extrair_texto(messages[-1].get("content")) if messages else ""
    low = (sys_txt + " " + ultima_msg).lower()

    eh_bg = False
    resposta_bg = ""
    if any(
        k in low
        for k in (
            "generate a title",
            "title generator",
            "write a concise title",
            "title for this conversation",
            "summarize the conversation",
            "suggest follow-up",
            "next steps",
            "no quotes",
        )
    ):
      eh_bg = True
      resposta_bg = "Sessao Local ASM"
    elif any(
        k in low
        for k in (
            "provide a detailed prompt",
            "compaction",
            "## objective",
            "work state",
            "relevant files",
        )
    ):
      eh_bg = True
      resposta_bg = (
          "## Objective\nAssist user locally.\n\n## Requirements\n- Respond in"
          " Portuguese.\n\n## Decisions\n- None.\n\n## Work"
          " State\n### Completed\n- None.\n### Active\n- Chatting with"
          " user.\n### Blocked\n- None.\n\n## Next Move\n1. Answer user"
          " directly.\n\n## Relevant Files\n- None.\n\n## Important"
          " Context\n- Local ASM server active."
      )

    gatilhos_8081 = ("@agente",)
    if not eh_bg and any(g in ultima_msg.lower() for g in gatilhos_8081):
      eh_bg = True
      try:
        prompt_81 = re.sub(
            r"@agente\b", "", ultima_msg, flags=re.IGNORECASE
        ).strip()
        if getattr(engine, "ultimo_resultado_tool", ""):
          prompt_81 += (
              "\n\nContexto anterior da sessao:\n"
              f"{engine.ultimo_resultado_tool}"
          )
        resposta_bg = _delegar_para_8081(prompt_81)
      except Exception as e81:
        resposta_bg = (
            f"Erro ao delegar para o agente local na porta 8081: {e81}"
        )
    
    if len(messages) <= 2:
      engine.ultimo_resultado_tool = ""
    
    try:
      if stream:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        chunk_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        write_lock = threading.Lock()

        def _enviar_delta(delta_dict: dict, finish_reason=None):
          ev = {
              "id": chunk_id,
              "object": "chat.completion.chunk",
              "created": int(time.time()),
              "model": model_req,
              "choices": [{
                  "index": 0,
                  "delta": delta_dict,
                  "finish_reason": finish_reason,
              }],
          }
          with write_lock:
            self.wfile.write(
                f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8")
            )
            self.wfile.flush()

        if eh_bg:
          _enviar_delta({"role": "assistant", "content": resposta_bg})
          _enviar_delta({}, finish_reason="stop")
          with write_lock:
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
          return

        _enviar_delta({"role": "assistant"})
        done_evt = threading.Event()
        estado = {
            "em_think": True,
            "em_tool": False,
            "emitiu_content": False,
            "buf_recente": "",
            "texto_total": [],
        }

        def _limpar_tags_xml(txt: str) -> str:
          txt = re.sub(
              r"<(?:tool_call|tool_response)>.*?</(?:tool_call|tool_response)>",
              "",
              txt,
              flags=re.DOTALL,
          )
          return re.sub(
              r"</?(?:think|thinking|thought|tool_call|tool_response)>", "", txt
          )

        def _emitir_conteudo_seguro(forcar_fim: bool = False):
          buf = _limpar_tags_xml(estado["buf_recente"])
          if not forcar_fim:
            if "<tool_response>" in buf and "</tool_response>" not in buf:
              estado["buf_recente"] = buf
              return
            if "<" in buf:
              idx_lt = buf.rfind("<")
              if ">" not in buf[idx_lt:] and (len(buf) - idx_lt) < 25:
                pronto, estado["buf_recente"] = buf[:idx_lt], buf[idx_lt:]
                if pronto:
                  if pronto.strip():
                    estado["emitiu_content"] = True
                  _enviar_delta({"content": pronto})
                return
          if "<tool_response>" in buf:
            buf = buf.split("<tool_response>", 1)[0]
          estado["buf_recente"] = ""
          if buf:
            if buf.strip():
              estado["emitiu_content"] = True
            _enviar_delta({"content": buf})

        def _extrair_fallback_do_think(bruto: str) -> str:
          sem_tools = re.sub(
              r"<(?:tool_call|tool_response)>.*?</(?:tool_call|tool_response)>",
              "",
              bruto,
              flags=re.DOTALL,
          )
          limpo = _limpar_tags_xml(sem_tools).strip()
          linhas = [
              l.strip()
              for l in limpo.splitlines()
              if l.strip()
              and not l.strip().startswith("{")
              and '"executar_tarefa_local"' not in l
              and '"arguments"' not in l
          ]
          return linhas[-1] if linhas else ""

        def _on_token(pedaco: str):
          estado["texto_total"].append(pedaco)
          estado["buf_recente"] += pedaco

          if estado["em_think"]:
            for tag_fim in ("</think>", "</thinking>", "</thought>"):
              if tag_fim in estado["buf_recente"]:
                antes, depois = estado["buf_recente"].split(tag_fim, 1)
                if antes.strip():
                  _enviar_delta({"reasoning_content": antes})
                estado["em_think"] = False
                estado["buf_recente"] = depois
                if "<tool_call>" in depois:
                  estado["em_tool"] = True
                  estado["buf_recente"] = ""
                else:
                  _emitir_conteudo_seguro(forcar_fim=False)
                return
            if len(estado["buf_recente"]) > 14:
              envio = estado["buf_recente"][:-14]
              estado["buf_recente"] = estado["buf_recente"][-14:]
              _enviar_delta({"reasoning_content": envio})
            return

          if estado["em_tool"]:
            return

          if "<tool_call>" in estado["buf_recente"]:
            antes, _ = estado["buf_recente"].split("<tool_call>", 1)
            estado["buf_recente"] = antes
            _emitir_conteudo_seguro(forcar_fim=True)
            estado["em_tool"] = True
            return

          _emitir_conteudo_seguro(forcar_fim=False)
        def _worker():
          try:
            prompt = formatar_mensagens_chatml(
                messages, tools, permitir_reasoning=True
            )
            coordinator.submit_request(
                model_req=model_req,
                ctx_req=ctx_req,
                prompt=prompt,
                max_tokens=max_tokens,
                temp=temp,
                on_token=_on_token,
            )
          except Exception as exc:
            estado["emitiu_content"] = True
            _enviar_delta({"content": f"\nErro no motor ASM: {exc}"})
          finally:
            done_evt.set()

        threading.Thread(target=_worker, daemon=True).start()
        while not done_evt.wait(timeout=2.0):
          pct = getattr(engine, "prefill_pct", 0)
          with write_lock:
            self.wfile.write(f": ping {pct}%\n\n".encode("utf-8"))
            self.wfile.flush()

        bruto_completo = "".join(estado["texto_total"])
        if getattr(engine, "abortou_por_conta", False):
          engine.abortou_por_conta = False
          prompt_base = formatar_mensagens_chatml(
              messages, tools, permitir_reasoning=True
          )
          prefixo_conta = (
              prompt_base
              + bruto_completo
              + '\n</think>\n<tool_call>\n{"name": "executar_tarefa_local",'
              ' "arguments": {"tarefa": "calcular '
          )
          estado["em_think"] = False
          estado["em_tool"] = True
          estado["buf_recente"] = ""
          with engine.lock:
            sufixo_json = engine.gerar_com_prefix_cache(
                prefixo_conta,
                max_tokens=160,
                temp=0.0,
                on_token=None,
            )
          bruto_completo = (
              bruto_completo
              + '\n</think>\n<tool_call>\n{"name": "executar_tarefa_local",'
              ' "arguments": {"tarefa": "calcular '
              + sufixo_json
          )
        _, _, tool_calls = extrair_reasoning_e_tool_calls(
            bruto_completo, com_abertura_think=True
        )
        if not tool_calls and estado["buf_recente"] and not estado["em_tool"]:
          if estado["em_think"]:
            sobra = _limpar_tags_xml(estado["buf_recente"])
            if sobra:
              _enviar_delta({"reasoning_content": sobra})
            estado["buf_recente"] = ""
          else:
            _emitir_conteudo_seguro(forcar_fim=True)

        mcp_ativo_no_cliente = any(
            "executar_tarefa_local" in t.get("function", t).get("name", "")
            for t in (tools or [])
        )
        if tool_calls:
          msgs_turno = list(messages)
          calls_pendentes = tool_calls[:1]
          tarefas_executadas = set()
          resultado_81 = ""

          # mensgem inicial mais 1 tentativas
          for tentativa in range(2):
            fn_chamada = calls_pendentes[0]["function"].get("name", "")
            args_dict = json.loads(calls_pendentes[0]["function"]["arguments"])
            tarefa_str = (
                args_dict.get("tarefa")
                or args_dict.get("command")
                or (
                    f"usar {fn_chamada} em {args_dict.get('file_path')}"
                    if args_dict.get("file_path")
                    else ""
                )
                or ""
            ).strip()
            if not tarefa_str:
              for m in reversed(messages):
                if m.get("role") == "user":
                  tarefa_str = _extrair_texto(m.get("content")).strip()
                  break

            if tarefa_str.lower() in tarefas_executadas:
              break
            tarefas_executadas.add(tarefa_str.lower())

            _enviar_delta({
                "reasoning_content": (
                    "\n[Orquestrador 8080 -> Agente 8081"
                    f" ({tentativa + 1}): {tarefa_str}]\n"
                )
            })
            resultado_81 = _delegar_para_8081(tarefa_str)
            engine.ultimo_resultado_tool = resultado_81
            _enviar_delta({
                "reasoning_content": (
                    f"[Retorno Agente 8081]:\n{resultado_81}\n\n"
                )
            })

            res_low = resultado_81.lower()
            falhou_exec = any(
                k in res_low
                for k in (
                    "erro",
                    "error",
                    "inválid",
                    "invalid",
                    "não é reconhecido",
                    "not recognized",
                    "sem saida",
                    "exce",
                    "falh",
                    "saida truncada em 3500 chars",
                )
            )
            truncou_saida = "saida truncada em 3500 chars" in res_low

            if truncou_saida:
              conteudo_tool_turno = (
                  f"{resultado_81}\n\n[SAIDA TRUNCADA — PERDA DE DADOS]: A"
                  " saida ultrapassou 3500 caracteres e foi cortada. Se o"
                  " dado solicitado nao aparecer acima, tente novamente UMA vez"
                  " adicionando um filtro '| findstr /i \"TERMO\"' apropriado"
                  " em PT-BR."
              )
            elif falhou_exec:
              conteudo_tool_turno = (
                  f"{resultado_81}\n\n[FALHA NA EXECUCAO]: A tarefa"
                  f" '{tarefa_str}' falhou. PROIBIDO repetir esta mesma"
                  " tarefa; use outro comando valido ou explique o erro ao"
                  " usuario."
              )
            else:
              conteudo_tool_turno = resultado_81

            msgs_turno.extend([
                {"role": "assistant", "tool_calls": calls_pendentes},
                {"role": "tool", "content": conteudo_tool_turno},
            ])
            prompt_seguinte = formatar_mensagens_chatml(
                msgs_turno, tools, permitir_reasoning=True
            )
            estado["em_think"] = True
            estado["em_tool"] = False
            estado["emitiu_content"] = False
            estado["buf_recente"] = ""
            estado["texto_total"] = []

            with engine.lock:
              engine.gerar_com_prefix_cache(
                  prompt_seguinte,
                  max_tokens=max_tokens,
                  temp=temp,
                  on_token=_on_token,
              )

            bruto_turno = "".join(estado["texto_total"])
            _, _, novas_calls = extrair_reasoning_e_tool_calls(
                bruto_turno, com_abertura_think=True
            )
            bloqueou_duplicada = False
            if novas_calls and tentativa == 0 and falhou_exec:
              fn_nova = novas_calls[0]["function"].get("name", "")
              args_nova = json.loads(novas_calls[0]["function"]["arguments"])
              nova_tarefa = (
                  (
                      args_nova.get("tarefa")
                      or args_nova.get("command")
                      or (
                          f"usar {fn_nova} em {args_nova.get('file_path')}"
                          if args_nova.get("file_path")
                          else ""
                      )
                      or ""
                  )
                  .strip()
                  .lower()
              )
              if nova_tarefa and nova_tarefa not in tarefas_executadas:
                calls_pendentes = novas_calls[:1]
                continue
              if nova_tarefa in tarefas_executadas:
                bloqueou_duplicada = True
            break

          estado["buf_recente"] = ""
          if not estado["emitiu_content"]:
            if bloqueou_duplicada:
              _enviar_delta({
                  "content": (
                      f"A execucao falhou ({resultado_81}) e a tentativa de"
                      f" repetir a mesma chamada ('{tarefa_str}') foi"
                      " bloqueada."
                  )
              })
            else:
              fb = _extrair_fallback_do_think("".join(estado["texto_total"]))
              if fb:
                _enviar_delta({"content": fb})
              elif resultado_81:
                _enviar_delta({"content": resultado_81})
          _enviar_delta({}, finish_reason="stop")

        with write_lock:
          self.wfile.write(b"data: [DONE]\n\n")
          self.wfile.flush()
        return

      # Modo nao-streaming (stream=False)
      if eh_bg:
        self._send_json(
            200,
            {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model_req,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": resposta_bg},
                    "finish_reason": "stop",
                }],
            },
        )
        return

      prompt = formatar_mensagens_chatml(
          messages, tools, permitir_reasoning=True
      )
      bruto = coordinator.submit_request(
          model_req=model_req,
          ctx_req=ctx_req,
          prompt=prompt,
          max_tokens=max_tokens,
          temp=temp,
      )

      reasoning, conteudo, tool_calls = extrair_reasoning_e_tool_calls(
          bruto, com_abertura_think=True
      )

      if tool_calls and not mcp_ativo_no_cliente:
        msgs_turno = list(messages)
        calls_pendentes = tool_calls[:1]
        tarefas_executadas = set()
        traces = [reasoning] if reasoning else []

        for tentativa in range(2):
          args_dict = json.loads(calls_pendentes[0]["function"]["arguments"])
          tarefa_str = args_dict.get("tarefa", "").strip()
          if not tarefa_str or tarefa_str.lower() in tarefas_executadas:
            break
          tarefas_executadas.add(tarefa_str.lower())

          traces.append(
              f"[Orquestrador 8080 -> Agente 8081 ({tentativa + 1}):"
              f" {tarefa_str}]"
          )
          resultado_81 = _delegar_para_8081(tarefa_str)
          engine.ultimo_resultado_tool = resultado_81
          traces.append(f"[Retorno Agente 8081]:\n{resultado_81}")

          msgs_turno.extend([
              {"role": "assistant", "tool_calls": calls_pendentes},
              {"role": "tool", "content": resultado_81},
          ])
          prompt_seguinte = formatar_mensagens_chatml(
              msgs_turno, tools, permitir_reasoning=True
          )
          with engine.lock:
            bruto_turno = engine.gerar_com_prefix_cache(
                prompt_seguinte, max_tokens=max_tokens, temp=temp
            )

          r_seg, c_seg, novas_calls = extrair_reasoning_e_tool_calls(
              bruto_turno, com_abertura_think=True
          )
          if r_seg:
            traces.append(r_seg)
          conteudo = c_seg or resultado_81

          if novas_calls and tentativa == 0:
            nova_tarefa = (
                json.loads(novas_calls[0]["function"]["arguments"])
                .get("tarefa", "")
                .strip()
                .lower()
            )
            if nova_tarefa and nova_tarefa not in tarefas_executadas:
              calls_pendentes = novas_calls[:1]
              continue
          break

        reasoning = "\n\n".join(traces)
        tool_calls = []

      msg_resp = {"role": "assistant", "content": conteudo}
      if reasoning:
        msg_resp["reasoning_content"] = reasoning
      if tool_calls:
        msg_resp["tool_calls"] = tool_calls

      self._send_json(
          200,
          {
              "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
              "object": "chat.completion",
              "created": int(time.time()),
              "model": model_req,
              "choices": [{
                  "index": 0,
                  "message": msg_resp,
                  "finish_reason": "tool_calls" if tool_calls else "stop",
              }],
          },
      )
    except (ConnectionResetError, BrokenPipeError):
      print(
          "[HTTP] Cliente encerrou a conexao antes do fim da resposta.",
          flush=True,
      )


if __name__ == "__main__":
  parser = argparse.ArgumentParser(
      description="Servidor OpenAI Compativel (Assembly AVX2 Q4_0 / Q8_0)"
  )
  parser.add_argument(
      "--model",
      choices=["0.6b", "0.6b-q4k", "0.6b-q8", "1.7b", "1.7b-q4k", "1.7b-q8", "4b", "4b-q4k", "4b-q8"],
      default="1.7b-q8",
      help="Modelo inicial: 1.7b-q8 (padrao), 0.6b, 1.7b ou 0.6b-q8",
  )
  parser.add_argument(
      "--ctx",
      type=int,
      default=8192,
      help="Tamanho do contexto inicial (padrao: 8192)",
  )
  parser.add_argument(
      "--port",
      type=int,
      default=8080,
      help="Porta HTTP (padrao: 8080)",
  )
  parser.add_argument("--mode", choices=["standalone", "tp", "pipeline", "megatron", "remote"], default="standalone", help="Modo de execucao")
  parser.add_argument("--worker", default="192.168.1.8", help="IP do Worker remoto")
  parser.add_argument("--mtu", type=int, default=1500, help="MTU UDP")
  parser.add_argument("--dtype", choices=["fp16", "fp32", "q8", "delta-q4"], default="fp16", help="Precisao de transporte de rede")
  parser.add_argument("--split", default="auto", help="Camada de corte no Pipeline (auto ou 0..N)")
  parser.add_argument("--remote-pct", default="auto", help="Percentual remoto no TP/Megatron (auto ou 0..95)")
  parser.add_argument(
      "--threads",
      type=int,
      default=min(4, os.cpu_count() or 2),
      help="Threads CPU (padrao: automatico ate 4)",
  )
  args = parser.parse_args()

  init_threads = (args.threads + 1) if args.mode == "tp" else args.threads
  engine = FastAsmLLMEngine(
      DLL_PATH,
      MODELOS_DISPONIVEIS[args.model],
      max_ctx=args.ctx,
      threads=init_threads,
  )
  coordinator = ClusterMultiBatchCoordinator(
      engine,
      mode=args.mode,
      worker_ip=args.worker,
      mtu=args.mtu,
      dtype=args.dtype,
      split_override=args.split,
      remote_pct=args.remote_pct,
  )
  coordinator.configure_backend(MODELOS_DISPONIVEIS[args.model])
  server = ThreadingHTTPServer(("0.0.0.0", args.port), OpenAIHandler)
  print(
      f"Servidor OpenAI ASM ({args.model.upper()}) rodando em"
      f" http://127.0.0.1:{args.port}",
      flush=True,
  )
  server.serve_forever()
