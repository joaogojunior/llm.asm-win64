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

BASE_DIR = Path(__file__).resolve().parent
DLL_PATH = BASE_DIR / "build_win64" / "llm_core.dll"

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
      self, prompt_completo: str, max_tokens: int = 256, temp: float = 0.2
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

        if "</tool_call>" in "".join(saida[-6:]):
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
  p = _normalizar_caminho(file_path)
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
  while "\\\\" in cmd_limpo:
    cmd_limpo = cmd_limpo.replace("\\\\", "\\")

  if cmd_limpo.lstrip().lower().startswith("dir "):
    cmd_limpo = cmd_limpo.replace("./", ".\\").replace("/", "\\")

  # Se o modelo emitiu print(...) direto sem python -c, fecha parenteses pendentes e encapsula
  if re.match(r"^\s*print\s*\(", cmd_limpo):
    expr = cmd_limpo
    if expr.count("(") > expr.count(")"):
      expr += ")" * (expr.count("(") - expr.count(")"))
    expr = expr.replace('"', '\\"')
    cmd_limpo = f'python -c "{expr}"'
  # No Windows cmd.exe, python -c '...' com aspas simples falha; converte para aspas duplas e fecha parenteses
  elif re.match(
      r"^\s*python(?:\.exe)?\s+-c\s+'(.+)'\s*$", cmd_limpo, re.IGNORECASE
  ):
    m_py = re.match(
        r"^\s*python(?:\.exe)?\s+-c\s+'(.+)'\s*$", cmd_limpo, re.IGNORECASE
    )
    expr = m_py.group(1)
    if expr.count("(") > expr.count(")"):
      expr += ")" * (expr.count("(") - expr.count(")"))
    expr = expr.replace('"', '\\"')
    cmd_limpo = f'python -c "{expr}"'

  # Detecta cmdlets ou sintaxe do PowerShell (ex: Get-ChildItem, $env:, | Where-Object, etc.)
  eh_powershell = bool(
      re.search(
          r"(?:^|\s|\|)(?:Get-|Set-|Test-|Select-|Where-|Sort-|ForEach-|Measure-|Out-|New-|Remove-|Copy-|Move-|Invoke-|Start-|Stop-|Write-|Resolve-|Split-|Join-)[A-Za-z]+|\$env:|\$_",
          cmd_limpo,
          re.IGNORECASE,
      )
  )

  if eh_powershell:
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
    proc = subprocess.run(
        cmd_limpo, shell=True, capture_output=True, text=False, timeout=15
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
    return "(comando executado com sucesso, sem saida)"
  if len(res) > 3500:
    return res[:3500] + "\n...[saida truncada em 3500 chars]"
  return res
 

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

SYS_CHATML_FIXO = (
    "<|im_start|>system\n"
    "Voce e um executor Windows com acesso as ferramentas em <tools>:\n"
    f"<tools>\n{TOOLS_DESC}\n</tools>\n"
    "Regras:\n"
    "1. Execute uma ferramenta usando o formato oficial:\n"
    '<tool_call>\n{"name": "nome_da_ferramenta", "arguments": {"param":'
    ' "valor"}}\n</tool_call>\n'
    "2. Para calculos matematicos ou somas, use run_command com"
    ' python -c "print(expressao)".\n'
    "3. Assim que receber o resultado da ferramenta, pare imediatamente e"
    " responda APENAS com os dados reais obtidos, sem fazer novas chamadas.\n"
    "4. Se a ferramenta retornar erro, falha ou saida vazia, NUNCA invente ou"
    " estime valores: repasse exatamente a mensagem de erro ou informe que"
    " nenhum dado foi retornado.\n"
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
    max_tokens: int = 256,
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

  prompt_completo = (
      f"{SYS_CHATML_FIXO}"
      f"<|im_start|>user\n{ultima_tarefa}<|im_end|>\n"
      "<|im_start|>assistant\n<think>\n</think>\n"
  )

  bruto = engine.gerar_com_prefix_cache(
      prompt_completo, max_tokens=max_tokens, temp=0.0
  )
  texto_sem_think = re.sub(
      r"<think>.*?</think>", "", bruto, flags=re.DOTALL
  ).strip()

  blocos_json = re.findall(
      r'(\{"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{.*?\}\s*\})',
      texto_sem_think,
      re.DOTALL,
  )

  if blocos_json:
    try:
      call_obj = json.loads(blocos_json[0])
      fn_name = call_obj.get("name", "")
      fn_args = call_obj.get("arguments", {})
      if fn_name in FERRAMENTAS_REGISTRY:
        print(
            f"\n[AGENTE-EXEC] Executando {fn_name}({fn_args})...",
            flush=True,
        )
        res = FERRAMENTAS_REGISTRY[fn_name]["fn"](**fn_args)
        print(f"[AGENTE-EXEC] Resultado: {res}", flush=True)
        return str(res)
    except Exception as exc:
      return f"Erro ao executar ferramenta: {exc}"

  return re.sub(r"</?tool_call>", "", texto_sem_think).strip()


#def executar_loop_agente_standalone(
#    messages: list[dict],
#    max_tokens: int = 384,
#    temp: float = 0.2,
#    max_passos: int = 4,
#) -> str:
#  if engine is None:
#    raise RuntimeError(
#        "Servico LLM nao inicializado. Rode server_agente_standalone.py"
#        " primeiro."
#    )

#  if eh_requisicao_background_opencode(messages):
#    print(
#        "[FILTRO-BG] Requisicao interna do OpenCode ignorada em 0.00s (cache"
#        " preservado).",
#        flush=True,
#    )
#    return "OK"

#  with engine.lock:
#    historico = [SYS_CHATML_FIXO]
#    for m in messages[-4:]:
#      role = m.get("role", "")
#      content = _extrair_texto_msg(m.get("content"))
#      if role == "user" and content:
#        historico.append(f"<|im_start|>user\n{content}<|im_end|>\n")
#      elif role == "assistant" and content:
#        limpo = re.sub(
#            r"<tool_call>.*?</tool_call>", "", content, flags=re.DOTALL
#        ).strip()
#        if limpo:
#          historico.append(f"<|im_start|>assistant\n{limpo}<|im_end|>\n")

#    chamadas_ok = set()
#    tentativas_falhas = {}
#    ultimos_dados_brutos = []

#    for passo in range(max_passos):
#      limite_tokens_passo = 256 if passo == 0 else max_tokens
#      if passo == 0:
#        prefill_think = (
#            "<|im_start|>assistant\n<think>\nPreciso consultar o sistema"
#            " usando uma ferramenta de <tools> antes de"
#            " responder.\n</think>\n<tool_call>\n"
#        )
#      else:
#        prefill_think = (
#            "<|im_start|>assistant\n<think>\nJa recebi o resultado acima. Vou"
#            " responder apenas com os dados reais obtidos.\n</think>\n"
#        )

#      prompt_atual = "".join(historico) + prefill_think
#      resposta = engine.gerar_com_prefix_cache(
#          prompt_atual, max_tokens=limite_tokens_passo, temp=temp
#      )

#      if passo == 0:
#        resposta = "<tool_call>\n" + resposta

#      texto_sem_think = re.sub(
#          r"<think>.*?</think>", "", resposta, flags=re.DOTALL
#      )
#      if "</think>" in texto_sem_think:
#        texto_sem_think = texto_sem_think.split("</think>", 1)[-1]

#      blocos_json = re.findall(
#          r'(\{"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{.*?\}\s*\})',
#          texto_sem_think,
#          re.DOTALL,
#      )

#      if not blocos_json:
#        if not chamadas_ok and not ultimos_dados_brutos:
#          return (
#              "Nao foi possivel obter o resultado real porque nenhuma"
#              " ferramenta do sistema foi executada."
#          )
#        return texto_sem_think.strip()

#      resultados_turno = []
#      calls_limpas_turno = []
#      ultimos_dados_brutos = []

#      for raw_json in blocos_json:
#        try:
#          chamada = json.loads(raw_json, strict=False)
#        except json.JSONDecodeError:
#          saneado = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", raw_json)
#          try:
#            chamada = json.loads(saneado, strict=False)
#          except json.JSONDecodeError:
#            continue

#        t_nome = chamada.get("name", "")
#        t_args = chamada.get("arguments", {})

#        chave_call = (t_nome, json.dumps(t_args, sort_keys=True))
#        if chave_call in chamadas_ok or tentativas_falhas.get(chave_call, 0) >= 2:
#          continue

#        calls_limpas_turno.append(f"<tool_call>{raw_json}</tool_call>")

#        if t_nome in FERRAMENTAS_REGISTRY:
#          print(
#              f"\n[AGENTE-EXEC] Executando {t_nome}({t_args})...", flush=True
#          )
#          try:
#            res = str(FERRAMENTAS_REGISTRY[t_nome]["fn"](**t_args))
#          except Exception as e:
#            res = f"Erro ao executar {t_nome}: {e}"
#        else:
#          res = (
#              f"Erro: ferramenta '{t_nome}' invalida. Use apenas:"
#              f" {list(FERRAMENTAS_REGISTRY.keys())}"
#          )

#        falhou = any(
#            err in res.lower()
#            for err in (
#                "erro:",
#                "error:",
#                "inválida",
#                "invalida",
#                "erro ao executar",
#                "formato de parâmetro incorreto",
#                "formato de parametro incorreto",
#                "não é reconhecido",
#                "não encontrado",
#                "cannot find",
#                "invalid switch",
#                "timed out",
#                "permission denied",
#            )
#        )
#        if falhou:
#          tentativas_falhas[chave_call] = (
#              tentativas_falhas.get(chave_call, 0) + 1
#          )
#        else:
#          chamadas_ok.add(chave_call)

#        print(f"[AGENTE-EXEC] Resultado: {res}", flush=True)
#        ultimos_dados_brutos.append(res)
#        resultados_turno.append(f"<tool_response>\n{res}\n</tool_response>")
#        if len(calls_limpas_turno) >= 2:
#          break

#      if not resultados_turno:
#        if ultimos_dados_brutos:
#          return "\n".join(ultimos_dados_brutos)
#        return "Nao foi possivel executar uma nova ferramenta valida."

#      historico.append(
#          "<|im_start|>assistant\n"
#          + "\n".join(calls_limpas_turno)
#          + "<|im_end|>\n"
#      )
#      historico.append(
#          "<|im_start|>user\n" + "\n".join(resultados_turno) + "<|im_end|>\n"
#      )

#    # Quando max_passos == 1 (delegado pelo orquestrador 8080), devolve os dados reais
#    # imediatamente sem gastar uma segunda geracao no 0.6B-Q8
#    if ultimos_dados_brutos:
#      return "\n".join(ultimos_dados_brutos)
#    return "Limite de passos do agente atingido."

# ============================================================================
# 4. Servidor HTTP OpenAI-Compatible (Zero Dependencias Externas)
# ============================================================================
class StandaloneAgentHandler(BaseHTTPRequestHandler):

  def _send_json(self, code: int, payload: dict):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    self.send_response(code)
    self.send_header("Content-Type", "application/json; charset=utf-8")
    self.send_header("Content-Length", str(len(body)))
    self.end_headers()
    self.wfile.write(body)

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
  parser.add_argument("--threads", type=int, default=2)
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
