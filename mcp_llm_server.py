import ctypes
import json
import os
import re
import subprocess
import threading
from pathlib import Path
from mcp.server.mcpserver import MCPServer

DLL_PATH = Path("./build_win64/llm_core.dll").resolve()
MODEL_PATH = Path("./models/qwen3-1.7b-q8_0.asmbin").resolve()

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
      threads: int = 6,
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

  def gerar(
      self,
      prompt_chatml: str,
      max_tokens: int = 256,
      temp: float = 0.2,
      reset_kv: bool = True,
  ) -> str:
    with self.lock:
      if reset_kv:
        self.pos = 0

      toks = self.encode_chatml(prompt_chatml)
      if not toks:
        return ""

      for i, tid in enumerate(toks):
        if self.pos >= self.max_ctx:
          break
        is_last = 1 if i == len(toks) - 1 else 0
        self.lib.llm_forward(tid, self.pos, is_last)
        self.pos += 1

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

        saida.append(self.decode_token(next_tid))
        self.lib.llm_forward(next_tid, self.pos, 1)
        self.pos += 1

      return "".join(saida)


def executar_ferramenta_local(nome: str, args: dict) -> str:
  if nome == "check_file_exists":
    caminho = str(args.get("file_path", ""))
    return f"Existe: {os.path.exists(caminho)}"
  if nome == "run_command":
    cmd = str(args.get("command", ""))
    proc = subprocess.run(
        cmd, shell=True, capture_output=True, text=True, timeout=10
    )
    return (proc.stdout + "\n" + proc.stderr).strip()[:1000]
  return f"Ferramenta desconhecida: {nome}"


mcp = MCPServer("Qwen3-ASM-Local-Agent")
engine = AsmLLMEngine(DLL_PATH, MODEL_PATH, max_ctx=2048, threads=6)


@mcp.tool()
def perguntar_qwen3_asm(pergunta: str, max_tokens: int = 256) -> str:
  """Gera uma resposta direta usando o motor Qwen3-1.7B em Assembly x64 puro."""
  with engine.lock:
    prompt = (
        "<|im_start|>system\nResponda de forma direta e objetiva.<|im_end|>\n"
        f"<|im_start|>user\n{pergunta}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n"
    )
    return engine.gerar(prompt, max_tokens=max_tokens, temp=0.2, reset_kv=True)


@mcp.tool()
def agente_local_com_ferramentas(tarefa: str) -> str:
  """Executa uma tarefa usando o Qwen3-1.7B com acesso a check_file_exists e run_command."""
  with engine.lock:
    sys_prompt = (
        "<|im_start|>system\nVoce tem acesso a ferramentas locais. Quando precisar usar uma, responda APENAS com:\n"
        '<tool_call>\n{"name": "nome", "arguments": {"arg": "valor"}}\n</tool_call>\n'
        "<tools>\n"
        '{"name": "check_file_exists", "parameters": {"file_path": "string"}}\n'
        '{"name": "run_command", "parameters": {"command": "string"}}\n'
        "</tools><|im_end|>\n"
        f"<|im_start|>user\n{tarefa}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n"
    )
    resp1 = engine.gerar(sys_prompt, max_tokens=200, temp=0.2, reset_kv=True)
    match = re.search(
        r"<tool_call>\s*(\{.*?\})\s*</tool_call>", resp1, re.DOTALL
    )
    if not match:
      return resp1

    try:
      chamada = json.loads(match.group(1))
    except json.JSONDecodeError:
      return f"Erro ao interpretar chamada de ferramenta: {resp1}"

    resultado_tool = executar_ferramenta_local(
        chamada.get("name", ""), chamada.get("arguments", {})
    )

    turno2 = (
        "\n<|im_start|>user\n<tool_response>\n"
        f"{resultado_tool}\n"
        "</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n"
    )
    return engine.gerar(turno2, max_tokens=256, temp=0.2, reset_kv=False)


if __name__ == "__main__":
  mcp.run()
