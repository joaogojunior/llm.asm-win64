import asyncio
import ctypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time
import uuid
import argparse
import sys

BASE_DIR = Path(__file__).resolve().parent
DLL_PATH = BASE_DIR / "llm_core.dll"

VERBOSE_CONSOLE = (
    True  # True = mostra tok/s, <think> e tokens em tempo real no console
)

SPECIAL_TOKENS = {
    "<|endoftext|>": 151643,
    "<|im_start|>": 151644,
    "<|im_end|>": 151645,
    "<tool_call>": 151657,
    "</tool_call>": 151658,
    "<think>": 151667,
    "</think>": 151668,
}


# ============================================================================
# 1. Motor Assembly com Thread Safety + Prefix Caching no KV-Cache
# ============================================================================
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
    self.max_ctx = max_ctx
    self.cached_tokens: list[int] = []

    self.lib.llm_save_kv.argtypes = (ctypes.c_void_p, ctypes.c_uint64)
    self.lib.llm_save_kv.restype = ctypes.c_uint64

    self.lib.llm_load_kv.argtypes = (ctypes.c_void_p, ctypes.c_uint64)
    self.lib.llm_load_kv.restype = ctypes.c_uint64

    self.sys_snapshot_buf = None
    self.sys_snapshot_tokens: list[int] = []
    
    self.lib.llm_prefill.argtypes = (
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint64,
        ctypes.c_uint64,
    )
    self.lib.llm_prefill.restype = ctypes.POINTER(ctypes.c_float)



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

  def aquecer_snapshot_sistema(self, sys_chatml: str) -> None:
    with self.lock:
      toks = self.encode_chatml(sys_chatml)
      n = len(toks)
      for i, tid in enumerate(toks):
        self.lib.llm_forward(tid, i, 0)
      n_bytes = self.lib.llm_save_kv(None, n)
      self.sys_snapshot_buf = ctypes.create_string_buffer(n_bytes)
      self.lib.llm_save_kv(self.sys_snapshot_buf, n)
      self.sys_snapshot_tokens = list(toks)
      self.cached_tokens = list(toks)

  def gerar_com_prefix_cache(
      self, prompt_completo: str, max_tokens: int = 256, temp: float = 0.0
  ) -> str:
    """Reaproveita o KV-Cache e imprime telemetria em tempo real no console."""
    with self.lock:
      t0_enc = time.perf_counter()
      toks = self.encode_chatml(prompt_completo)
      if not toks:
        return ""

      common_len = 0
      limite = min(len(self.cached_tokens), len(toks))
      while (
          common_len < limite
          and self.cached_tokens[common_len] == toks[common_len]
      ):
        common_len += 1

      sys_len = len(self.sys_snapshot_tokens)
      if (
          self.sys_snapshot_buf is not None
          and common_len < sys_len
          and toks[:sys_len] == self.sys_snapshot_tokens
      ):
        t_rst = time.perf_counter()
        self.lib.llm_load_kv(self.sys_snapshot_buf, sys_len)
        common_len = sys_len
        print(
            f"[SNAPSHOT] KV-Cache restaurado em {(time.perf_counter()-t_rst)*1000:.1f}ms!",
            flush=True,
        )

      if common_len == len(toks) and common_len > 0:
        common_len -= 1

      novos_prefill = len(toks) - common_len
      print(
          f"\n[ASM-CORE] Prompt: {len(toks)} toks (Cache hit: {common_len} | "
          f"Prefill novo: {novos_prefill} toks)...",
          flush=True,
      )

      t0_pf = time.perf_counter()
      pos = common_len
      end_pf = min(len(toks), self.max_ctx)
      total_novos = max(0, end_pf - pos)
      BLOCO = 32

      while pos < end_pf:
        chunk_len = min(BLOCO, end_pf - pos)
        arr_pf = (ctypes.c_uint32 * chunk_len)(*toks[pos : pos + chunk_len])
        self.lib.llm_prefill(arr_pf, chunk_len, pos)
        pos += chunk_len
        feitos = pos - common_len
        if total_novos > BLOCO and feitos < total_novos:
          print(
              f"  [Prefill batch32] {feitos}/{total_novos} toks"
              f" ({time.perf_counter() - t0_pf:.1f}s)...",
              flush=True,
          )

      dt_pf = time.perf_counter() - t0_pf

      pf_tps = novos_prefill / dt_pf if dt_pf > 0 else 0.0
      print(
          f"[ASM-CORE] Prefill concluido em {dt_pf:.2f}s ({pf_tps:.2f} tok/s). Gerando:",
          flush=True,
      )

      novos_cache = list(toks[:pos])
      saida = []
      self.abortou_por_conta = False
      t0_dec = time.perf_counter()
      ultimo_log = t0_dec
      
      for step in range(max_tokens):
        if pos >= self.max_ctx:
          break
        next_tid = (
            self.lib.llm_sample_greedy()
            if temp <= 0.0
            else self.lib.llm_sample_top_p(temp, 0.95, ctypes.byref(self.rng))
        )
        if next_tid in self.eos_ids:
          self.lib.llm_forward(next_tid, pos, 0)
          novos_cache.append(next_tid)
          pos += 1
          break

        pedaco = self.decode_token(next_tid)
        saida.append(pedaco)
        
        if VERBOSE_CONSOLE:
          print(pedaco, end="", flush=True)

        # Detecta conta passo-a-passo dentro de <think> (2+ igualdades)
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
                    "\n[ASM-CORE] Conta passo-a-passo detectada no <think> —"
                    " convertendo para <tool_call>...",
                    flush=True,
                )
              break

        trecho_rec = "".join(saida[-8:])
        if "</tool_call>" in trecho_rec:
          break
        if "````" in trecho_rec or "\n\n\n\n" in trecho_rec:
          break

        agora = time.perf_counter()
        if VERBOSE_CONSOLE and (agora - ultimo_log >= 15.0):
          dt_d = agora - t0_dec
          print(
              f"\n  [Status Decode: {step + 1} toks em {dt_d:.1f}s | {(step + 1)/dt_d:.2f} tok/s] ",
              end="",
              flush=True,
          )
          ultimo_log = agora

        self.lib.llm_forward(next_tid, pos, 1)
        novos_cache.append(next_tid)
        pos += 1

      dt_dec = time.perf_counter() - t0_dec
      dec_tps = len(saida) / dt_dec if dt_dec > 0 else 0.0
      print(
          f"\n[ASM-CORE] Fim decode: {len(saida)} toks em {dt_dec:.2f}s ({dec_tps:.2f} tok/s)\n",
          flush=True,
      )

      self.cached_tokens = novos_cache
      return "".join(saida)


def registrar_ferramenta(nome: str, descricao: str, parametros: dict, fn):
  FERRAMENTAS_REGISTRY[nome] = {
      "schema": {
          "name": nome,
          "description": descricao,
          "parameters": parametros,
      },
      "fn": fn,
  }


def _normalizar_caminho(p: str) -> str:
  p = p.strip().strip('"').strip("'")
  while "\\\\" in p:
    p = p.replace("\\\\", "\\")
  return os.path.normpath(p)


def tool_check_file_exists(file_path: str) -> str:
  import glob

  p = _normalizar_caminho(file_path)
  if "*" in p or "?" in p:
    matches = sorted(glob.glob(p))
    if not matches:
      return f"Existe: False ({p})"
    arquivos = []
    pastas = []
    for full in matches:
      nome = os.path.basename(full)
      if os.path.isdir(full):
        pastas.append(nome)
      elif os.path.isfile(full):
        tam = os.path.getsize(full)
        arquivos.append(f"{nome}: {tam} bytes ({tam / (1024*1024):.1f} MB)")
    res = [f"Padrao: {p}"]
    if arquivos:
      res.append("Arquivos:\n- " + "\n- ".join(arquivos))
    if pastas:
      res.append(
          "Subpastas (nao sao arquivos): "
          + ", ".join(f"{d}/" for d in pastas)
      )
    return "\n".join(res)

  if not os.path.exists(p):
    return f"Existe: False ({p})"
  if os.path.isdir(p):
    pastas = []
    arquivos = []
    for nome in sorted(os.listdir(p)):
      full = os.path.join(p, nome)
      if os.path.isdir(full):
        pastas.append(nome)
      else:
        tam = os.path.getsize(full)
        arquivos.append(f"{nome}: {tam} bytes ({tam / (1024*1024):.1f} MB)")
    res = [f"Diretorio: {p}"]
    if arquivos:
      res.append("Arquivos:\n- " + "\n- ".join(arquivos))
    if pastas:
      res.append(
          "Subpastas (nao sao arquivos): "
          + ", ".join(f"{d}/" for d in pastas)
      )
    return "\n".join(res)

  tam = os.path.getsize(p)
  return f"Arquivo: {p} ({tam} bytes / {tam / (1024*1024):.1f} MB)"


def tool_run_command(command: str) -> str:
  cmd_limpo = re.sub(
      r"^\s*cmd(?:\.exe)?\s+/c\s+", "", command.strip(), flags=re.IGNORECASE
  )
  cmd_limpo = re.sub(
      r"^(?:powershell|cmd|bash|shell|executar)\s*:\s*",
      "",
      cmd_limpo,
      flags=re.IGNORECASE,
  ).strip()
  while "\\\\" in cmd_limpo:
    cmd_limpo = cmd_limpo.replace("\\\\", "\\")

  if cmd_limpo.lstrip().lower().startswith("dir "):
    cmd_limpo = cmd_limpo.replace("./", ".\\").replace("/", "\\")

  # Se o modelo emitiu print(...) direto sem python -c, fecha parenteses pendentes e encapsula
  if re.match(r"^\s*print\s*\(", cmd_limpo):
    expr = cmd_limpo
    if expr.count("(") > expr.count(")"):
      expr += ")" * (expr.count("(") - expr.count(")"))
    cmd_executado_real = f'python -c "{expr}"'
    proc = subprocess.run(
        [sys.executable, "-c", expr],
        capture_output=True,
        text=False,
        timeout=15,
    )
  elif re.match(
      r'^\s*(?:python(?:\.exe)?|python3|py)\s+-c\s+(["\'])(.*)\1[\\"\}\s]*$',
      cmd_limpo,
      re.IGNORECASE | re.DOTALL,
  ):
    m_py = re.match(
        r'^\s*(?:python(?:\.exe)?|python3|py)\s+-c\s+(["\'])(.*)\1[\\"\}\s]*$',
        cmd_limpo,
        re.IGNORECASE | re.DOTALL,
    )
    codigo_py = m_py.group(2).replace('\\"', '"').replace("\\'", "'")
    if codigo_py.count("(") > codigo_py.count(")"):
      codigo_py += ")" * (codigo_py.count("(") - codigo_py.count(")"))
    m_ld = re.search(r"os\.listdir\(([^)]+)\)", codigo_py)
    if m_ld and "os.path.join" not in codigo_py:
      dir_arg = m_ld.group(1)
      codigo_py = re.sub(
          r"os\.path\.getsize\(\s*([a-zA-Z_]\w*)\s*\)",
          rf"os.path.getsize(os.path.join({dir_arg}, \1))",
          codigo_py,
      )
    if ";" in codigo_py and re.search(r";\s*(?:for|if|while)\b", codigo_py):
      partes_py = [p.strip() for p in codigo_py.split(";") if p.strip()]
      linhas_py = []
      indent = 0
      for p in partes_py:
        if p.startswith("print(") and indent > 0:
          indent = 0
        while re.match(r"^(?:for|if|while)\b.+?:\s*(?:for|if|while)\b", p):
          cab, resto = p.split(":", 1)
          linhas_py.append("    " * indent + cab.strip() + ":")
          indent += 1
          p = resto.strip()
        if re.match(r"^(?:for|if|while)\b.+?:\s*\S+", p):
          cab, corpo_inline = p.split(":", 1)
          linhas_py.append("    " * indent + cab.strip() + ":")
          indent += 1
          linhas_py.append("    " * indent + corpo_inline.strip())
        elif p.endswith(":"):
          linhas_py.append("    " * indent + p)
          indent += 1
        else:
          linhas_py.append("    " * indent + p)
      codigo_py = "\n".join(linhas_py)
    cmd_executado_real = f'python -c "{codigo_py}"'
    proc = subprocess.run(
        [sys.executable, "-c", codigo_py],
        capture_output=True,
        text=False,
        timeout=15,
    )
  else:
    # Detecta cmdlets ou sintaxe do PowerShell (ex: Get-ChildItem, $env:, | Where-Object, etc.)
    eh_powershell = bool(
        re.search(
            r"(?:^|\s|\|)(?:Get-|Set-|Test-|Select-|Where-|Sort-|ForEach-|Measure-|Out-|New-|Remove-|Copy-|Move-|Invoke-|Start-|Stop-|Write-|Resolve-|Split-|Join-)[A-Za-z]+|\$env:|\$_",
            cmd_limpo,
            re.IGNORECASE,
        )
    )
    if eh_powershell:
      cmd_executado_real = f"powershell.exe -Command {cmd_limpo}"
      proc = subprocess.run(
          [
              "powershell.exe",
              "-NoProfile",
              "-NonInteractive",
              "-Command",
              cmd_limpo,
          ],
          capture_output=True,
          text=False,
          timeout=15,
      )
    else:
      cmd_cmd = re.sub(
          r"\bfindstr\b([^|&>]*?)'([^']+)'",
          r'findstr\1"\2"',
          cmd_limpo,
          flags=re.IGNORECASE,
      )
      cmd_executado_real = f"cmd.exe /c {cmd_cmd}"
      proc = subprocess.run(
          cmd_cmd, shell=True, capture_output=True, text=False, timeout=15
      )

  out = (proc.stdout or b"").decode("cp850", errors="replace")
  err = (proc.stderr or b"").decode("cp850", errors="replace")
  bruto = (out + "\n" + err).strip()

  linhas_limpas = []
  for linha in bruto.splitlines():
    s = linha.strip()
    if not s or s.startswith((
        "O volume na unidade",
        "O Número de Série",
        "Volume in drive",
        "Volume Serial Number",
    )):
      continue
    linhas_limpas.append(re.sub(r"[ \t]{2,}", " ", s))

  res = "\n".join(linhas_limpas)
  if not res:
    res = "(comando executado com sucesso, sem saida)"
  elif len(res) > 3500:
    res = res[:3500] + "\n...[saida truncada em 3500 chars]"
  return f"[Comando executado]: {cmd_executado_real}\n[Saida]:\n{res}"

def tool_read_file(file_path: str) -> str:
  p = Path(_normalizar_caminho(file_path))
  if not p.exists():
    return f"Erro: arquivo '{p}' nao encontrado."
  if p.is_dir():
    return (
        f"Erro: '{p}' e um diretorio, nao um arquivo. Conteudo:\n"
        + tool_check_file_exists(str(p))
    )
  conteudo = p.read_text(encoding="utf-8", errors="replace")
  if len(conteudo) > 3500:
    return conteudo[:3500] + "\n...[arquivo truncado em 3500 chars]"
  return conteudo



# ============================================================================
# 2. Registro de Ferramentas Standalone (Nativas + Ponte MCP Cliente)
# ============================================================================
FERRAMENTAS_REGISTRY = dict()

registrar_ferramenta(
    "run_command",
    (
        "Executa comandos no terminal Windows (cmd ou powershell) e expressoes"
        " matematicas via python -c para calculos exatos."
    ),
    {"command": "string"},
    tool_run_command,
)
registrar_ferramenta(
    "check_file_exists",
    "Verifica se um arquivo ou diretorio existe e lista seu conteudo.",
    {"file_path": "string"},
    tool_check_file_exists,
)
registrar_ferramenta(
    "read_file",
    "Le o conteudo de um arquivo de texto local.",
    {"file_path": "string"},
    tool_read_file,
)


# ============================================================================
# 3. Loop Agente Standalone (Executa Tools Localmente Antes de Responder)
# ============================================================================
TOOLS_DESC = "\n".join(
    json.dumps(info["schema"], ensure_ascii=False)
    for info in FERRAMENTAS_REGISTRY.values()
)

#SYS_CHATML_FIXO = (
#       "<|im_start|>system\n"
#       "Voce e um executor de ferramentas Windows. Sua UNICA tarefa e emitir"
#       "imediatamente <tool_call> em JSON valido.\n"
#       f"<tools>\n{TOOLS_DESC}\n</tools>\n"
#       "Regras:\n"
#       "1. Para listar pasta ou verificar arquivo, passe o caminho exato:\n"
#       '<tool_call>\n{"name": "check_file_exists", "arguments": {"file_path":'
#       ' "caminho_da_pasta"}}\n</tool_call>\n'
#       "2. Para ler arquivo de texto, passe o caminho exato:\n"
#       '<tool_call>\n{"name": "read_file", "arguments": {"file_path":'
#       ' "caminho_do_arquivo"}}\n</tool_call>\n'
#       "3. Para calculos matematicos, apenas componha uma expressao em Python"
#       " usando aspas simples dentro de command e os numeros inteiros fornecidos"
#       " no contexto, emitindo imediatamente com:\n"
#       '<tool_call>\n{"name": "run_command", "arguments": {"command": "python -c'
#       " 'print(EXPRESSAO_MATEMATICA)'\"}}\n</tool_call>\n"
#       "4. Para sistema, rede, variaveis de ambiente ou programas no Windows"
#       " (hostname, ipconfig, echo %VAR%, set, where, etc.), componha o"
#       " comando de terminal e execute:\n"
#       '<tool_call>\n{"name": "run_command", "arguments": {"command":'
#       ' "COMANDO_SHELL"}}\n</tool_call>\n'
#       "5. PROIBIDO responder sem <tool_call> ou apresentar resultados"
#       " inventados ou simulados.\n"
#       "<|im_end|>\n"
#   )

SYS_CHATML_FIXO = (
       "<|im_start|>system\n"
       "Voce e um executor de ferramentas Windows PT-BR. Sua UNICA tarefa e emitir"
       " imediatamente <tool_call> em JSON valido.\n"
       f"<tools>\n{TOOLS_DESC}\n</tools>\n"
       "Regras:\n"
       "1. Para listar uma pasta inteira ou checar um arquivo,"
       " passe o caminho literal:\n"
       '<tool_call>\n{"name": "check_file_exists", "arguments": {"file_path":'
       ' "caminho_da_pasta_ou_arquivo"}}\n</tool_call>\n'
       "2. Para ler arquivo de texto, passe o caminho exato:\n"
       '<tool_call>\n{"name": "read_file", "arguments": {"file_path":'
       ' "caminho_do_arquivo"}}\n</tool_call>\n'
       "3. Para calculos aritmeticos ou pequenos scripts Python, emita"
       " python -c usando expressao unica ou bloco curto com print(...):\n"
       '<tool_call>\n{"name": "run_command", "arguments": {"command": "python -c'
       " 'print(EXPRESSAO_OU_SCRIPT)'\"}}\n</tool_call>\n"
       "4. Para comandos de sistema/hardware/rede no Windows PT-BR ou comandos"
       " unix via wsl: execute o comando fielmente se ja vier especificado, ou"
       " componha um comando Windows/Python real (filtrando saidas longas com"
       " '| findstr /i' ou '| Select-Object'):\n"
       '<tool_call>\n{"name": "run_command", "arguments": {"command":'
       ' "COMANDO_REAL"}}\n</tool_call>\n'
       "5. PROIBIDO responder sem <tool_call> ou apresentar resultados"
       " inventados ou simulados.\n"
       "<|im_end|>\n"
   )


def chamar_ferramenta_mcp_externa(
    comando_servidor: list[str], tool_name: str, arguments: dict
) -> str:
  """Cliente MCP standalone: conecta a um servidor MCP stdio, executa a tool e retorna."""
  from mcp import ClientSession, StdioServerParameters
  from mcp.client.stdio import stdio_client

  async def _run():
    params = StdioServerParameters(
        command=comando_servidor[0], args=comando_servidor[1:]
    )
    async with stdio_client(params) as (read, write):
      async with ClientSession(read, write) as session:
        await session.initialize()
        res = await session.call_tool(tool_name, arguments=arguments)
        return "\n".join(
            getattr(c, "text", str(c)) for c in getattr(res, "content", [])
        )

  return asyncio.run(_run())

engine = None

def _extrair_texto_msg(content) -> str:
  if isinstance(content, str):
    return content
  if isinstance(content, list):
    return "\n".join(
        p.get("text", "") for p in content if isinstance(p, dict)
    )
  return str(content or "")


def eh_requisicao_background_opencode(messages: list[dict]) -> bool:
  """Detecta tarefas automáticas de título/compactação do OpenCode e descarta em 0.00s."""
  texto_total = " ".join(
      _extrair_texto_msg(m.get("content")) for m in messages
  ).lower()
  gatilhos_bg = (
      "generate a title",
      "summarize the conversation",
      "write a concise summary",
      "session compaction",
      "## objective",
      "## work state",
      "title for this conversation",
  )
  return any(g in texto_total for g in gatilhos_bg)


def executar_loop_agente_standalone(
    messages: list[dict],
    max_tokens: int = 1024,
    temp: float = 0.0,
    max_passos: int = 4,
) -> str:
  ultima_tarefa = ""
  for m in reversed(messages):
    if m.get("role") == "user":
      c = m.get("content", "")
      if isinstance(c, list):
        c = "\n".join(p.get("text", "") for p in c if isinstance(p, dict))
      ultima_tarefa = str(c).strip()
      break

  historico_chatml = (
      f"{SYS_CHATML_FIXO}"
      f"<|im_start|>user\n{ultima_tarefa}<|im_end|>\n"
  )

  erro_anterior = "JSON invalido no <tool_call>."
  for tentativa in range(2):
    prompt_completo = (
        f"{historico_chatml}"
        "<|im_start|>assistant\n<think>\n"
    )
    bruto = engine.gerar_com_prefix_cache(
        prompt_completo, max_tokens=max_tokens, temp=temp
    )
    if getattr(engine, "abortou_por_conta", False):
      engine.abortou_por_conta = False
      abertura_py = (
          '\n</think>\n<tool_call>\n{"name": "run_command",'
          ' "arguments": {"command": "python -c \'print('
      )
      sufixo_py = engine.gerar_com_prefix_cache(
          prompt_completo + bruto + abertura_py,
          max_tokens=160,
          temp=0.0,
      )
      bruto = bruto + abertura_py + sufixo_py
    texto_sem_think = bruto.split("</think>")[-1] if "</think>" in bruto else bruto
    texto_sem_think = re.sub(
        r"<think>.*?</think>", "", texto_sem_think, flags=re.DOTALL
    ).strip()

    fn_name = ""
    fn_args = {}
    parse_ok = False
    motivo_erro = ""

    m_inicio = re.search(r'\{\s*"name"\s*:', texto_sem_think)
    if m_inicio:
      trecho_json = texto_sem_think[m_inicio.start() :]
      try:
        call_obj, _ = json.JSONDecoder().raw_decode(trecho_json)
        fn_name = call_obj.get("name", "")
        fn_args = call_obj.get("arguments", {})
        if isinstance(fn_args, dict) and fn_name in FERRAMENTAS_REGISTRY:
          parse_ok = True
        else:
          motivo_erro = (
              f"Ferramenta '{fn_name}' inexistente ou 'arguments' nao e um"
              " objeto JSON."
          )
      except json.JSONDecodeError as je:
        m_name = re.search(r'"name"\s*:\s*"([^"]+)"', trecho_json)
        m_cmd = re.search(
            r'"command"\s*:\s*"(.*)"\s*\}\s*\}\s*(?:</tool_call>|$)',
            trecho_json,
            re.DOTALL,
        )
        if m_name and m_name.group(1) == "run_command" and m_cmd:
          fn_name = "run_command"
          fn_args = {"command": m_cmd.group(1)}
          parse_ok = True
        else:
          motivo_erro = f"JSON malformado ({je.msg})."
    else:
      motivo_erro = (
          "Formato invalido: voce nao emitiu <tool_call> com as chaves"
          ' obrigatorias "name" e "arguments".'
      )

    if parse_ok:
      try:
        print(
            f"\n[AGENTE-EXEC] Executando {fn_name}({fn_args})...",
            flush=True,
        )
        res = str(FERRAMENTAS_REGISTRY[fn_name]["fn"](**fn_args))
        if not res.startswith("[Comando executado]:"):
          res = f"[Ferramenta executada]: {fn_name}({fn_args})\n[Saida]:\n{res}"
        print(f"[AGENTE-EXEC] Resultado:\n{res}", flush=True)
        return res
      except Exception as exc:
        return (
            f"[Ferramenta executada]: {fn_name}({fn_args})\n"
            f"[Erro]: {exc}"
        )

    erro_anterior = motivo_erro
    if tentativa == 0:
      print(
          f"\n[AGENTE-RETRY] Feedback negativo ao modelo: {motivo_erro}",
          flush=True,
      )
      historico_chatml += (
          f"<|im_start|>assistant\n<think>\n</think>\n{texto_sem_think}<|im_end|>\n"
          "<|im_start|>user\n"
          f"ERRO DE VALIDACAO: {motivo_erro} "
          "Corrija agora emitindo APENAS o bloco valido:\n"
          '<tool_call>\n{"name": "run_command", "arguments": {"command":'
          ' "COMANDO"}}\n</tool_call>'
          "<|im_end|>\n"
      )

  return f"Erro ao executar ferramenta: {erro_anterior}"

# ============================================================================
# 4. Servidor HTTP OpenAI-Compatible (Zero Dependencias Externas)
# ============================================================================
class StandaloneAgentHandler(BaseHTTPRequestHandler):

  def _send_json(self, code: int, payload: dict):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    try:
      self.send_response(code)
      self.send_header("Content-Type", "application/json; charset=utf-8")
      self.send_header("Content-Length", str(len(body)))
      self.end_headers()
      self.wfile.write(body)
    except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
      pass

  def do_GET(self):
    if self.path.endswith("/models"):
      self._send_json(
          200,
          {
              "object": "list",
              "data": [{"id": "qwen3-1.7b-agent", "object": "model"}],
          },
      )
    else:
      self._send_json(404, {"error": "Not found"})

  def do_POST(self):
    if not self.path.endswith("/chat/completions"):
      self._send_json(404, {"error": "Not found"})
      return

    length = int(self.headers.get("Content-Length", 0))
    req = json.loads(self.rfile.read(length).decode("utf-8"))

    messages = req.get("messages", [])
    max_tokens = int(
        req.get("max_tokens") or req.get("max_completion_tokens") or 256
    )
    temp = float(req.get("temperature", 0.0))
    stream = bool(req.get("stream", False))
    max_passos = max(1, int(req.get("max_passos", 4)))

    ultima_msg = ""
    if messages and isinstance(messages[-1].get("content"), str):
      ultima_msg = messages[-1]["content"].strip()
    elif messages and isinstance(messages[-1].get("content"), list):
      ultima_msg = " ".join(
          p.get("text", "")
          for p in messages[-1]["content"]
          if isinstance(p, dict)
      ).strip()

    low = ultima_msg.lower()

    if any(
        k in low
        for k in (
            "generate a title",
            "write a concise title",
            "title for this conversation",
            "summarize the conversation",
            "suggest follow-up",
            "next steps",
            "provide a detailed prompt",
            "compaction",
        )
    ):
      resposta_final = (
          "## Goal\nAssist user locally.\n\n## Instructions\n- Respond directly"
          " in Portuguese.\n\n## Discoveries\n- Local environment"
          " ready.\n\n## Accomplished\n- Session initialized.\n\n## Relevant"
          " files / directories\n- Current working directory."
          if ("compaction" in low or "provide a detailed prompt" in low)
          else "Sessao Local ASM"
      )
      eh_rapido = True
    elif len(ultima_msg) > 1200:
      resposta_final = "Pronto."
      eh_rapido = True
    else:
      resposta_final = None
      eh_rapido = False

    try:
      if stream:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        if not eh_rapido:
          resultado = []
          done_evt = threading.Event()

          def _worker():
            try:
              resultado.append(
                  executar_loop_agente_standalone(
                      messages, max_tokens=max_tokens, temp=temp, max_passos=max_passos
                  )
              )
            except Exception as exc:
              resultado.append(f"Erro interno no agente: {exc}")
            finally:
              done_evt.set()

          threading.Thread(target=_worker, daemon=True).start()
          while not done_evt.wait(timeout=5.0):
            # Keep-alive SSE: evita timeout de 120s e retry duplicado do OpenCode!
            self.wfile.write(b": ping\n\n")
            self.wfile.flush()
          resposta_final = resultado[0] if resultado else ""

        cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        ev1 = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": "qwen3-1.7b-agent",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": resposta_final},
                    "finish_reason": None,
                }
            ],
        }
        ev2 = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": "qwen3-1.7b-agent",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        self.wfile.write(
            f"data: {json.dumps(ev1, ensure_ascii=False)}\n\n".encode("utf-8")
        )
        self.wfile.write(
            f"data: {json.dumps(ev2, ensure_ascii=False)}\n\n".encode("utf-8")
        )
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
        return

      if not eh_rapido:
        resposta_final = executar_loop_agente_standalone(
            messages, max_tokens=max_tokens, temp=temp, max_passos=max_passos
        )

      self._send_json(
          200,
          {
              "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
              "object": "chat.completion",
              "created": int(time.time()),
              "model": "qwen3-1.7b-agent",
              "choices": [
                  {
                      "index": 0,
                      "message": {
                          "role": "assistant",
                          "content": resposta_final,
                      },
                      "finish_reason": "stop",
                  }
              ],
          },
      )
    except (ConnectionResetError, BrokenPipeError):
      print(
          "[HTTP] Cliente encerrou a conexao antes do fim da resposta.",
          flush=True,
      )

MODELOS_AGENTE = {
    "1.7b": BASE_DIR / "models" / "qwen3-1.7b-q4_0.asmbin",
    "0.6b": BASE_DIR / "models" / "qwen3-0.6b-q4_0.asmbin",
    "1.7b-q8": BASE_DIR / "models" / "qwen3-1.7b-q8_0.asmbin",
    "0.6b-q8": BASE_DIR / "models" / "qwen3-0.6b-q8_0.asmbin",
}

if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Agente Standalone ASM")
  parser.add_argument(
      "--model",
      choices=["1.7b", "0.6b", "1.7b-q8", "0.6b-q8"],
      default="0.6b-q8",
      help="Modelo: 1.7b (padrao), 0.6b, 1.7b-q8 ou 0.6b-q8",
  )
  parser.add_argument("--ctx", type=int, default=4096)
  parser.add_argument("--port", type=int, default=8080)
  parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 2))
  args = parser.parse_args()

  modelo_escolhido = MODELOS_AGENTE[args.model]
  engine = AsmLLMEngine(
      DLL_PATH, modelo_escolhido, max_ctx=args.ctx, threads=args.threads
  )
  server = ThreadingHTTPServer(("0.0.0.0", args.port), StandaloneAgentHandler)
  print(
      f"Agente Standalone Qwen3 ASM ({modelo_escolhido.name}) ativo em"
      f" http://127.0.0.1:{args.port}",
      flush=True,
  )
  server.serve_forever()
