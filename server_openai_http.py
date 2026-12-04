import argparse
import ctypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import threading
import time
import uuid
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DLL_PATH = BASE_DIR / "build_win64" / "llm_core.dll"

MODELOS_DISPONIVEIS = {
    "1.7b": BASE_DIR / "models" / "qwen3-1.7b-q4_0.asmbin",
    "0.6b": BASE_DIR / "models" / "qwen3-0.6b-q4_0.asmbin",
    "1.7b-q8": BASE_DIR / "models" / "qwen3-1.7b-q8_0.asmbin",
    "0.6b-q8": BASE_DIR / "models" / "qwen3-0.6b-q8_0.asmbin",
    "qwen3-1.7b-asm": BASE_DIR / "models" / "qwen3-1.7b-q4_0.asmbin",
    "qwen3-0.6b-asm": BASE_DIR / "models" / "qwen3-0.6b-q4_0.asmbin",
    "qwen3-1.7b-q8-asm": BASE_DIR / "models" / "qwen3-1.7b-q8_0.asmbin",
    "qwen3-0.6b-q8-asm": BASE_DIR / "models" / "qwen3-0.6b-q8_0.asmbin",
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
      threads: int = 2,
  ):
    self.dll_path = Path(dll_path)
    self.model_path = Path(model_path)
    self.max_ctx = int(max_ctx)
    self.threads = int(threads)
    self.lock = threading.Lock()
    self.kv_cache = []
    self._carregar_dll()
    self._inicializar_modelo(self.model_path, self.max_ctx)
    self.ultimo_resultado_tool = ""

  def _carregar_dll(self):
    self.lib = ctypes.CDLL(str(self.dll_path))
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

    self.lib.llm_prefill.argtypes = (
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint64,
        ctypes.c_uint64,
    )
    self.lib.llm_prefill.restype = ctypes.POINTER(ctypes.c_float)

    self.lib.llm_sample_greedy.restype = ctypes.c_uint64

  def _inicializar_modelo(self, model_path: Path, max_ctx: int):
    if getattr(self, "inicializado", False):
      self.lib.llm_shutdown()
      k32 = ctypes.windll.kernel32
      k32.FreeLibrary.argtypes = [ctypes.c_void_p]
      k32.FreeLibrary(self.lib._handle)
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
    print(
        f"[ASM-HTTP] Modelo ativo: {self.model_path.name} |"
        f" max_ctx={self.max_ctx} | threads={self.threads}",
        flush=True,
    )

  def garantir_configuracao(
      self, model_req: str | None = None, ctx_req: int | None = None
  ):
    alvo_model = self.model_path
    if model_req:
      chave = model_req.strip().lower()
      if chave in MODELOS_DISPONIVEIS and MODELOS_DISPONIVEIS[chave].exists():
        alvo_model = MODELOS_DISPONIVEIS[chave]
      elif (
          "0.6b" in chave
          and "q8" in chave
          and MODELOS_DISPONIVEIS["0.6b-q8"].exists()
      ):
        alvo_model = MODELOS_DISPONIVEIS["0.6b-q8"]
      elif (
          "1.7b" in chave
          and "q8" in chave
          and MODELOS_DISPONIVEIS["1.7b-q8"].exists()
      ):
        alvo_model = MODELOS_DISPONIVEIS["1.7b-q8"]
      elif "0.6b" in chave and MODELOS_DISPONIVEIS["0.6b"].exists():
        alvo_model = MODELOS_DISPONIVEIS["0.6b"]
      elif "1.7b" in chave and MODELOS_DISPONIVEIS["1.7b"].exists():
        alvo_model = MODELOS_DISPONIVEIS["1.7b"]

    alvo_ctx = self.max_ctx
    if ctx_req and int(ctx_req) >= 1024 and int(ctx_req) != self.max_ctx:
      alvo_ctx = int(ctx_req)

    if alvo_model != self.model_path or alvo_ctx != self.max_ctx:
      print(
          f"[ASM-HTTP] Recarregando motor -> {alvo_model.name}"
          f" (max_ctx={alvo_ctx})...",
          flush=True,
      )
      self._inicializar_modelo(alvo_model, alvo_ctx)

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

  def gerar_com_prefix_cache(
      self,
      prompt: str,
      max_tokens: int = 512,
      temp: float = 0.2,
      on_token=None,
  ) -> str:
    toks = self.encode_chatml(prompt)
    limite_prompt = max(256, self.max_ctx - max_tokens - 16)
    if len(toks) > limite_prompt:
      # Preserva os primeiros 256 tokens (system) + cauda recente
      toks = toks[:256] + toks[-(limite_prompt - 256) :]
      self.kv_cache = []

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
    BLOCO = 32

    while pos < end_pf:
      chunk_len = min(BLOCO, end_pf - pos)
      arr_pf = (ctypes.c_uint32 * chunk_len)(*toks[pos : pos + chunk_len])
      last_ptr = self.lib.llm_prefill(arr_pf, chunk_len, pos)
      self.kv_cache.extend(toks[pos : pos + chunk_len])
      pos += chunk_len
      feitos = pos - prefixo_comum
      if VERBOSE_CONSOLE and total_novos > BLOCO and feitos < total_novos:
        print(
            f"  [Prefill batch32] {feitos}/{total_novos} toks"
            f" ({time.perf_counter() - t0_pf:.1f}s)...",
            flush=True,
        )

    dt_p = time.perf_counter() - t0_pf

    if VERBOSE_CONSOLE and novos:
      print(
          f"[ASM-HTTP] Prefill concluido em {dt_p:.2f}s"
          f" ({len(novos)/max(dt_p, 1e-6):.2f} tok/s). Gerando:",
          flush=True,
      )

    saida = []
    t1 = time.perf_counter()
    for _ in range(max_tokens):
      if pos >= self.max_ctx:
        break
      if temp <= 0.05 or last_ptr is None:
        tid = int(self.lib.llm_sample_greedy())
      else:
        logits = np.ctypeslib.as_array(
            last_ptr, shape=(self.vocab_size,)
        ).astype(np.float64)
        logits = logits / max(temp, 1e-4)
        logits -= np.max(logits)
        probs = np.exp(logits)
        probs /= np.sum(probs)
        tid = int(np.random.choice(self.vocab_size, p=probs))

      if tid in (TOK_ENDOFTEXT, TOK_IM_END):
        break

      pedaco = self.decode_token(tid)
      saida.append(pedaco)
      if VERBOSE_CONSOLE:
        print(pedaco, end="", flush=True)
      if on_token is not None:
        on_token(pedaco)

      if "</tool_call>" in "".join(saida[-6:]):
        break

      last_ptr = self.lib.llm_forward(tid, pos, 1)
      self.kv_cache.append(tid)
      pos += 1

    dt_d = time.perf_counter() - t1
    if VERBOSE_CONSOLE:
      print(
          f"\n[ASM-HTTP] Fim decode: {len(saida)} toks em {dt_d:.2f}s"
          f" ({len(saida)/max(dt_d, 1e-6):.2f} tok/s)",
          flush=True,
      )
    return "".join(saida)


engine: FastAsmLLMEngine | None = None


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
          "max_tokens": 256,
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
  with urllib.request.urlopen(req, timeout=120) as resp:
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
                          " exatos na expressao (ex: calcular 100 + 200)."
                      ),
                  }
              },
              "required": ["tarefa"],
          },
      },
      ensure_ascii=False,
  )

  sys_base = (
      "Voce e o Qwen3, um assistente de IA local rodando em Assembly x86-64"
      " AVX2 em ambiente windows.\n"
      f"<tools>\n{schema_delegacao}\n</tools>\n"
      "Regras:\n"
      "1. Conversa geral ou duvidas conceituais: responda diretamente em"
      " portugues.\n"
      "2. Perguntas que dependam de dados reais desta maquina ou de calculos"
      " aritmeticos: NAO calcule mentalmente no <think>, NAO sugira comandos"
      " e NAO escreva texto antes da tag; emita imediatamente APENAS:\n"
      f'<tool_call>\n{{"name": "{nome_tool}", "arguments": {{"tarefa":'
      ' "descricao objetiva do que obter ou calcular"}}}\n</tool_call>\n'
      "3. Ao receber <tool_response>, avalie os dados: se estiverem completos,"
      " responda em portugues; se faltarem dados, tente reformular a chamada"
      " uma vez; se a ferramenta falhar ou retornar erro, NUNCA invente"
      " valores e informe claramente o motivo da falha ao usuario."
  )
   
  ja_tem_tool_no_turno = any(m.get("role") == "tool" for m in messages)
  if getattr(engine, "ultimo_resultado_tool", "") and not ja_tem_tool_no_turno:
    sys_base += (
        "\nUltimo dado obtido do sistema nesta sessao:\n"
        f"{engine.ultimo_resultado_tool}\n"
        "Regras sobre os dados acima:\n"
        "- Se ja responderem a pergunta, responda diretamente em"
        " portugues.\n"
        "- Se o usuario pedir um calculo exato, chame executar_tarefa_local"
        " passando em 'tarefa' SOMENTE a expressao numerica pura com os"
        " numeros inteiros exatos na unidade pedida, sem dados extras"
        " e sem valores aproximados, resumidos ou arredondados (ex: calcular"
        " 345477312 + 643469504)."
    )


  partes = [f"<|im_start|>system\n{sys_base}<|im_end|>\n"]

  for m in messages:
    role = m.get("role", "")
    raw_txt = _extrair_texto(m.get("content"))
    content = re.sub(
        r"<(system-reminder|environment|project-context|instructions|attached_files|tools)>.*?</\1>",
        "",
        raw_txt,
        flags=re.DOTALL,
    ).strip()
    if len(content) > 1000:
      content = content[-1000:].strip()

    if role == "system":
      continue
    elif role == "user" and content:
      partes.append(f"<|im_start|>user\n{content}<|im_end|>\n")
    elif role == "assistant":
      tcs = m.get("tool_calls") or []
      if tcs:
        tc_blocks = []
        for tc in tcs:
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
      elif content:
        partes.append(f"<|im_start|>assistant\n{content}<|im_end|>\n")
    elif role == "tool":
      partes.append(
          f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n"
      )

  if ja_tem_tool_no_turno:
    partes.append(
        "<|im_start|>assistant\n<think>\nRecebi os dados da ferramenta."
        " Vou comparar os valores para responder em portugues:\n"
    )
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

    messages = req.get("messages", [])
    tools = req.get("tools")
    model_req = req.get("model", "qwen3-1.7b-asm")
    max_tokens = int(
        req.get("max_tokens") or req.get("max_completion_tokens") or 512
    )
    temp = float(req.get("temperature", 0.2))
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
      engine.ultimo_resultado_tool = ""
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
              "choices": [
                  {"index": 0, "delta": delta_dict, "finish_reason": finish_reason}
              ],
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
            "buf_recente": "",
            "texto_total": [],
        }

        def _limpar_tags_xml(txt: str) -> str:
          return re.sub(
              r"</?(?:think|thinking|thought|tool_call|tool_response)>", "", txt
          )

        def _emitir_conteudo_seguro(forcar_fim: bool = False):
          buf = _limpar_tags_xml(estado["buf_recente"])
          if not forcar_fim and "<" in buf:
            idx_lt = buf.rfind("<")
            # Segura tag XML incompleta no final do buffer ate chegar '>'
            if ">" not in buf[idx_lt:] and (len(buf) - idx_lt) < 25:
              pronto, estado["buf_recente"] = buf[:idx_lt], buf[idx_lt:]
              if pronto:
                _enviar_delta({"content": pronto})
              return
          estado["buf_recente"] = ""
          if buf:
            _enviar_delta({"content": buf})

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
            with engine.lock:
              engine.garantir_configuracao(model_req=model_req, ctx_req=ctx_req)
              prompt = formatar_mensagens_chatml(
                  messages, tools, permitir_reasoning=True
              )
              engine.gerar_com_prefix_cache(
                  prompt,
                  max_tokens=max_tokens,
                  temp=temp,
                  on_token=_on_token,
              )
          except Exception as exc:
            _enviar_delta({"content": f"\nErro no motor ASM: {exc}"})
          finally:
            done_evt.set()

        threading.Thread(target=_worker, daemon=True).start()
        while not done_evt.wait(timeout=5.0):
          with write_lock:
            self.wfile.write(b": ping\n\n")
            self.wfile.flush()

        bruto_completo = "".join(estado["texto_total"])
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
        if tool_calls and not mcp_ativo_no_cliente:
          msgs_turno = list(messages)
          calls_pendentes = tool_calls[:1]
          tarefas_executadas = set()

          for tentativa in range(2):
            args_dict = json.loads(calls_pendentes[0]["function"]["arguments"])
            tarefa_str = args_dict.get("tarefa", "").strip()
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

            msgs_turno.extend([
                {"role": "assistant", "tool_calls": calls_pendentes},
                {"role": "tool", "content": resultado_81},
            ])
            prompt_seguinte = formatar_mensagens_chatml(
                msgs_turno, tools, permitir_reasoning=False
            )
            estado["em_think"] = True
            estado["em_tool"] = False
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

          if estado["buf_recente"] and not estado["em_tool"]:
            _emitir_conteudo_seguro(forcar_fim=True)
          _enviar_delta({}, finish_reason="stop")
        elif tool_calls:
          _enviar_delta({
              "tool_calls": [
                  {
                      "index": i,
                      "id": tc["id"],
                      "type": "function",
                      "function": tc["function"],
                  }
                  for i, tc in enumerate(tool_calls)
              ]
          })
          _enviar_delta({}, finish_reason="tool_calls")
        else:
          _enviar_delta({}, finish_reason="stop")

        with write_lock:
          self.wfile.write(b"data: [DONE]\n\n")
          self.wfile.flush()
        return

      if eh_bg:
        reasoning, conteudo, tool_calls = None, resposta_bg, []
      else:
        with engine.lock:
          engine.garantir_configuracao(model_req=model_req, ctx_req=ctx_req)
          prompt = formatar_mensagens_chatml(
              messages, tools, permitir_reasoning=True
          )
          bruto = engine.gerar_com_prefix_cache(
              prompt, max_tokens=max_tokens, temp=temp
          )
          reasoning, conteudo, tool_calls = extrair_reasoning_e_tool_calls(
              bruto, com_abertura_think=True
          )

      finish_reason = "tool_calls" if tool_calls else "stop"
      msg_obj = {"role": "assistant", "content": conteudo}
      if reasoning:
        msg_obj["reasoning_content"] = reasoning
      if tool_calls:
        msg_obj["tool_calls"] = tool_calls

      self._send_json(
          200,
          {
              "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
              "object": "chat.completion",
              "created": int(time.time()),
              "model": model_req,
              "choices": [
                  {
                      "index": 0,
                      "message": msg_obj,
                      "finish_reason": finish_reason,
                  }
              ],
          },
      )
    except (ConnectionResetError, BrokenPipeError):
      print("[ASM-HTTP] Cliente encerrou a conexao antes do fim.", flush=True)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(
      description="Servidor OpenAI Compativel (Assembly AVX2 Q4_0 / Q8_0)"
  )
  parser.add_argument(
      "--model",
      choices=["1.7b", "0.6b", "1.7b-q8", "0.6b-q8"],
      default="1.7b",
      help="Modelo inicial: 1.7b (padrao), 0.6b, 1.7b-q8 ou 0.6b-q8",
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
  parser.add_argument(
      "--threads",
      type=int,
      default=2,
      help="Threads CPU (padrao: 2)",
  )
  args = parser.parse_args()

  engine = FastAsmLLMEngine(
      DLL_PATH,
      MODELOS_DISPONIVEIS[args.model],
      max_ctx=args.ctx,
      threads=args.threads,
  )
  server = ThreadingHTTPServer(("0.0.0.0", args.port), OpenAIHandler)
  print(
      f"Servidor OpenAI ASM ({args.model.upper()}) rodando em"
      f" http://127.0.0.1:{args.port}",
      flush=True,
  )
  server.serve_forever()
