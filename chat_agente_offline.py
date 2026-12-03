import ctypes
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time

BASE_DIR = Path(__file__).resolve().parent
DLL_PATH = BASE_DIR / "build_win64" / "llm_core.dll"
MODEL_PATH = BASE_DIR / "models" / "qwen3-1.7b-q8_0.asmbin"

SPECIAL_TOKENS = {
    "<|endoftext|>": 151643,
    "<|im_start|>": 151644,
    "<|im_end|>": 151645,
    "<tool_call>": 151657,
    "</tool_call>": 151658,
    "<think>": 151667,
    "</think>": 151668,
}


class AsmLLMEngine:

  def __init__(
      self,
      dll_path: Path,
      model_path: Path,
      max_ctx: int = 2048,
      threads: int = 2,
  ):
    self.lock = threading.RLock()
    self.lib = ctypes.CDLL(str(dll_path))

    self.lib.llm_init.argtypes = (
        ctypes.c_char_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
    )
    self.lib.llm_init.restype = ctypes.c_int64

    self.lib.llm_encode_bpe.argtypes = (
        ctypes.c_char_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint64,
    )
    self.lib.llm_encode_bpe.restype = ctypes.c_uint64

    self.lib.llm_decode_token.argtypes = (
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_uint64,
    )
    self.lib.llm_decode_token.restype = ctypes.c_int64

    self.lib.llm_forward.argtypes = (
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_uint32,
    )
    self.lib.llm_forward.restype = ctypes.POINTER(ctypes.c_float)

    self.lib.llm_sample_greedy.argtypes = ()
    self.lib.llm_sample_greedy.restype = ctypes.c_uint64

    self.lib.llm_sample_top_p.argtypes = (
        ctypes.c_float,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_uint64),
    )
    self.lib.llm_sample_top_p.restype = ctypes.c_uint64

    self.lib.llm_get_eos.argtypes = (
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    )

    rc = self.lib.llm_init(str(model_path).encode("utf-8"), max_ctx, threads)
    if rc < 0:
      raise RuntimeError(f"Falha ao carregar modelo .asmbin (rc={rc})")

    e1, e2 = ctypes.c_uint64(), ctypes.c_uint64()
    self.lib.llm_get_eos(ctypes.byref(e1), ctypes.byref(e2))
    self.eos_ids = {e1.value, e2.value}
    self.rng = ctypes.c_uint64(42)
    self.pos = 0
    self.max_ctx = max_ctx

  def encode_chatml(self, texto: str) -> list[int]:
    pattern = "(" + "|".join(re.escape(k) for k in SPECIAL_TOKENS) + ")"
    partes = re.split(pattern, texto)
    tokens = []
    for p in partes:
      if not p:
        continue
      if p in SPECIAL_TOKENS:
        tokens.append(SPECIAL_TOKENS[p])
      else:
        raw = p.encode("utf-8")
        buf = (ctypes.c_uint32 * (len(raw) + 16))()
        n = self.lib.llm_encode_bpe(raw, len(raw), buf, len(buf))
        tokens.extend(buf[:n])
    return tokens

  def decode_token(self, tid: int) -> str:
    buf = ctypes.create_string_buffer(256)
    n = self.lib.llm_decode_token(tid, buf, 256)
    return buf.raw[:n].decode("utf-8", errors="replace")

  def gerar_stream(
      self,
      delta_chatml: str,
      max_tokens: int = 256,
      temp: float = 0.2,
      reset_kv: bool = False,
      imprimir: bool = True,
  ) -> tuple[str, float]:
    """Processa apenas os tokens novos (delta_chatml) mantendo o KV-Cache ativo."""
    with self.lock:
      if reset_kv:
        self.pos = 0

      toks = self.encode_chatml(delta_chatml)
      if not toks:
        return "", 0.0

      # Se faltar espaço no contexto, reinicia o KV-Cache automaticamente
      if self.pos + len(toks) + 32 >= self.max_ctx:
        print("\n[ctx cheio -> reiniciando KV-Cache]", flush=True)
        self.pos = 0

      for i, tid in enumerate(toks):
        is_last = 1 if i == len(toks) - 1 else 0
        self.lib.llm_forward(tid, self.pos, is_last)
        self.pos += 1

      t0 = time.perf_counter()
      saida = []
      for _ in range(max_tokens):
        if self.pos >= self.max_ctx:
          break
        next_tid = (
            self.lib.llm_sample_greedy()
            if temp <= 0.0
            else self.lib.llm_sample_top_p(temp, 0.95, ctypes.byref(self.rng))
        )
        if next_tid in self.eos_ids:
          self.lib.llm_forward(next_tid, self.pos, 0)
          self.pos += 1
          break

        pedaco = self.decode_token(next_tid)
        saida.append(pedaco)
        if imprimir:
          print(pedaco, end="", flush=True)

        self.lib.llm_forward(next_tid, self.pos, 1)
        self.pos += 1

      dt = time.perf_counter() - t0
      tps = len(saida) / dt if dt > 0 else 0.0
      return "".join(saida), tps


# ============================================================================
# Ferramentas Locais do Agente
# ============================================================================
FERRAMENTAS = {
    "check_file_exists": lambda file_path: f"Existe: {os.path.exists(file_path)}",
    "read_file": lambda file_path: (
        Path(file_path).read_text(encoding="utf-8", errors="replace")[:1500]
        if Path(file_path).exists()
        else f"Erro: arquivo '{file_path}' nao encontrado."
    ),
    "run_command": lambda command: (
        subprocess.run(
            command, shell=True, capture_output=True, text=True, timeout=15
        ).stdout.strip()[:1000]
        or "(sem saida)"
    ),
}

SYSTEM_PROMPT = (
    "<|im_start|>system\n"
    "Voce e um assistente local no Windows. Voce SO pode usar as ferramentas abaixo:\n"
    "- check_file_exists(file_path)\n"
    "- read_file(file_path)\n"
    "- run_command(command)\n"
    "Quando precisar usar uma ferramenta, responda APENAS com:\n"
    '<tool_call>\n{"name": "run_command", "arguments": {"command": "hostname"}}\n</tool_call>'
    "<|im_end|>\n"
)


def iniciar_chat_offline():
  engine = AsmLLMEngine(DLL_PATH, MODEL_PATH, max_ctx=2048, threads=2)
  sessao_iniciada = False

  print("Qwen3-1.7B ASM Offline Agent (comandos: /clear, /quit)")
  while True:
    try:
      entrada = input(f"\n[ctx={engine.pos}/{engine.max_ctx}] voce> ").strip()
    except (EOFError, KeyboardInterrupt):
      break

    if not entrada:
      continue
    if entrada in ("/quit", "/exit", "exit"):
      break
    if entrada in ("/clear", "/new", "/reset"):
      engine.pos = 0
      sessao_iniciada = False
      print("[historico limpo]")
      continue

    # Turno 1: injeta system prompt apenas na primeira mensagem da sessao
    prefixo = SYSTEM_PROMPT if not sessao_iniciada else ""
    sessao_iniciada = True
    delta_user = (
        f"{prefixo}<|im_start|>user\n{entrada}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n"
    )

    print("asm-llm> ", end="", flush=True)
    resp, tps = engine.gerar_stream(
        delta_user, max_tokens=256, temp=0.2, reset_kv=False, imprimir=True
    )

    # Verifica se o modelo chamou uma ou mais ferramentas
    while True:
      blocos = re.findall(
          r'(\{"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{.*?\}\s*\})',
          resp,
          re.DOTALL,
      )
      if not blocos:
        break

      resultados = []
      for raw in blocos:
        try:
          call = json.loads(raw)
          nome = call.get("name", "")
          args = call.get("arguments", {})
          print(f"\n  [tool] {nome}({args})", flush=True)
          if nome in FERRAMENTAS:
            res = str(FERRAMENTAS[nome](**args))
          else:
            res = f"Erro: ferramenta '{nome}' invalida. Use: {list(FERRAMENTAS.keys())}"
          print(f"  [res]  {res}", flush=True)
          resultados.append(f"<tool_response>\n{res}\n</tool_response>")
        except Exception as e:
          resultados.append(f"<tool_response>\nErro: {e}\n</tool_response>")

      # Fecha o turno anterior no KV-Cache e injeta o resultado da ferramenta
      delta_tool = (
          "\n<|im_start|>user\n"
          + "\n".join(resultados)
          + "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
      )
      print("asm-llm> ", end="", flush=True)
      resp, tps = engine.gerar_stream(
          delta_tool, max_tokens=256, temp=0.2, reset_kv=False, imprimir=True
      )

    print(f"\n  ({tps:.2f} tok/s)")


if __name__ == "__main__":
  iniciar_chat_offline()
