import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import glob
import os

try:
  import msvcrt
except ImportError:
  msvcrt = None

BASE_URL_8080 = "http://127.0.0.1:8080"
BASE_URL_8081 = "http://127.0.0.1:8081"

PREFIXO_MODO_CODIGO = (
    "[MODO GERADOR DE CODIGO]\n"
    "Entregue o codigo COMPLETO, funcional e pronto para execucao dentro de"
    " um unico bloco markdown (```linguagem ... ```). Nao omita trechos com"
    " comentarios de placeholder e nao acione ferramentas externas a menos que"
    " seja pedido para ler ou executar um arquivo.\n\n"
    "Pedido: "
)

COMANDOS_CLI = [
    "/code",
    "/load ",
    "/read ",
    "/save ",
    "/run ",
    "/model ",
    "/temp ",
    "/clear",
    "/quit",
]

def _completar_texto(buffer: str) -> list[str]:
  # 1. Completa nomes de comandos se ainda nao houver espaco
  if buffer.startswith("/") and " " not in buffer:
    return [c for c in COMANDOS_CLI if c.startswith(buffer)]

  # 2. Completa caminhos de arquivos/pastas apos /load, /read, /save, /run
  m_arq = re.match(r"^/(load|read|save|run)\s+(.*)$", buffer)
  if m_arq:
    cmd_prefixo = f"/{m_arq.group(1)} "
    parcial = m_arq.group(2)
    padrao = (parcial or "") + "*"
    matches = sorted(glob.glob(padrao))
    opcoes = []
    for m in matches:
      sufixo = "\\" if os.path.isdir(m) else ""
      opcoes.append(f"{cmd_prefixo}{m}{sufixo}")
    return opcoes

  return []

def ler_entrada_com_tab(prompt_texto: str, hist_comandos: list[str]) -> str:
  if msvcrt is None or not sys.stdin.isatty():
    return input(prompt_texto)

  sys.stdout.write(prompt_texto)
  sys.stdout.flush()
  buf: list[str] = []
  idx_hist = len(hist_comandos)

  def _redesenhar(novo_texto: str):
    nonlocal buf
    apagar = "\b \b" * len(buf)
    buf = list(novo_texto)
    sys.stdout.write(apagar + novo_texto)
    sys.stdout.flush()

  while True:
    ch = msvcrt.getwch()

    # Enter
    if ch in ("\r", "\n"):
      sys.stdout.write("\n")
      sys.stdout.flush()
      texto = "".join(buf)
      if texto.strip() and (not hist_comandos or hist_comandos[-1] != texto):
        hist_comandos.append(texto)
      return texto

    # Ctrl+C / Ctrl+D
    if ch in ("\x03", "\x04"):
      raise KeyboardInterrupt

    # Backspace
    if ch == "\b":
      if buf:
        buf.pop()
        sys.stdout.write("\b \b")
        sys.stdout.flush()
      continue

    # Tab -> Autocomplete
    if ch == "\t":
      atual = "".join(buf)
      opcoes = _completar_texto(atual)
      if len(opcoes) == 1:
        _redesenhar(opcoes[0])
      elif len(opcoes) > 1:
        prefixo_comum = os.path.commonprefix(opcoes)
        if len(prefixo_comum) > len(atual):
          _redesenhar(prefixo_comum)
        else:
          nomes_curtos = [
              op.split(None, 1)[-1] if " " in op else op for op in opcoes
          ]
          sys.stdout.write("\n  " + "   ".join(nomes_curtos) + "\n")
          sys.stdout.write(prompt_texto + atual)
          sys.stdout.flush()
      continue

    # Teclas especiais (setas cima/baixo para historico de digitacao)
    if ch in ("\x00", "\xe0"):
      seta = msvcrt.getwch()
      if seta == "H" and hist_comandos:  # Seta cima
        idx_hist = max(0, idx_hist - 1)
        _redesenhar(hist_comandos[idx_hist])
      elif seta == "P" and hist_comandos:  # Seta baixo
        idx_hist = min(len(hist_comandos), idx_hist + 1)
        _redesenhar(
            hist_comandos[idx_hist] if idx_hist < len(hist_comandos) else ""
        )
      continue

    if ch.isprintable():
      buf.append(ch)
      sys.stdout.write(ch)
      sys.stdout.flush()

def extrair_ultimo_bloco_codigo(texto: str) -> str | None:
  blocos = re.findall(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", texto, flags=re.DOTALL)
  if blocos:
    return blocos[-1].strip() + "\n"
  return None


def executar_arquivo_local(caminho_str: str) -> tuple[int, str]:
  p = Path(caminho_str)
  if not p.exists():
    return 1, f"Arquivo nao encontrado: {p}"

  ext = p.suffix.lower()
  if ext == ".py":
    cmd = [sys.executable, str(p)]
  elif ext in (".bat", ".cmd"):
    cmd = ["cmd.exe", "/c", str(p)]
  elif ext == ".ps1":
    cmd = [
        "powershell.exe",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(p),
    ]
  else:
    cmd = str(p)

  proc = subprocess.run(
      cmd,
      shell=isinstance(cmd, str),
      capture_output=True,
      text=True,
      encoding="utf-8",
      errors="replace",
      timeout=60,
  )
  saida = (proc.stdout or "") + (
      f"\n[STDERR]\n{proc.stderr}" if proc.stderr else ""
  )
  return proc.returncode, saida.strip() or "(sem saida)"


def checar_porta(url: str) -> bool:
  try:
    with urllib.request.urlopen(f"{url}/v1/models", timeout=1.5) as resp:
      return resp.status == 200
  except Exception:
    return False


def verificar_servicos() -> bool:
  ok_80 = checar_porta(BASE_URL_8080)
  ok_81 = checar_porta(BASE_URL_8081)
  if not ok_80:
    print(
        "[ERRO] Orquestrador (8080) offline. Execute iniciar_servidores.bat"
        " primeiro."
    )
    return False
  if not ok_81:
    print(
        "[AVISO] Sub-agente executor (8081) offline. Delegacoes de ferramentas"
        " vao falhar."
    )
  return True


def enviar_mensagens_stream(
    historico: list[dict],
    modelo: str,
    temp: float = 0.0,
    max_tokens: int = 1024,
) -> str:
  payload = json.dumps(
      {
          "model": modelo,
          "messages": historico,
          "temperature": temp,
          "max_tokens": max_tokens,
          "stream": True,
      },
      ensure_ascii=False,
  ).encode("utf-8")

  req = urllib.request.Request(
      f"{BASE_URL_8080}/v1/chat/completions",
      data=payload,
      headers={"Content-Type": "application/json; charset=utf-8"},
      method="POST",
  )

  resposta_partes: list[str] = []
  em_reasoning = False
  em_content = False
  mostrou_ping = False
  t_inicio = time.perf_counter()

  with urllib.request.urlopen(req, timeout=900) as resp:
    for raw_line in resp:
      line = raw_line.decode("utf-8", errors="replace").strip()
      if not line:
        continue
      if line.startswith(":"):
        if not em_reasoning and not em_content:
          dt_p = int(time.perf_counter() - t_inicio)
          sys.stdout.write(f"\r[prefill em andamento... {dt_p}s]   ")
          sys.stdout.flush()
          mostrou_ping = True
        continue
      if not line.startswith("data: "):
        continue
      dado = line[6:].strip()
      if dado == "[DONE]":
        break

      chunk = json.loads(dado)
      choices = chunk.get("choices") or []
      if not choices:
        continue
      delta = choices[0].get("delta") or {}

      r_tok = delta.get("reasoning_content")
      if r_tok:
        if mostrou_ping:
          sys.stdout.write("\r" + " " * 36 + "\r")
          mostrou_ping = False
        if not em_reasoning:
          print("\n[trace] ", end="", flush=True)
          em_reasoning = True
        print(r_tok, end="", flush=True)

      c_tok = delta.get("content")
      if c_tok:
        if mostrou_ping:
          sys.stdout.write("\r" + " " * 36 + "\r")
          mostrou_ping = False
        if not em_content:
          if em_reasoning:
            print("\n")
          print("asm-llm> ", end="", flush=True)
          em_content = True
        print(c_tok, end="", flush=True)
        resposta_partes.append(c_tok)

  if mostrou_ping:
    sys.stdout.write("\r" + " " * 36 + "\r")
  print()
  return "".join(resposta_partes)

def gerar_mapa_estrutura(caminho: Path, texto: str) -> str:
  linhas = texto.splitlines()
  total_linhas = len(linhas)
  itens = []
  if caminho.suffix.lower() == ".py":
    try:
      import ast

      arvore = ast.parse(texto)
      for node in arvore.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
          fim = getattr(node, "end_lineno", node.lineno)
          itens.append(f"  L{node.lineno}-L{fim}: def {node.name}()")
        elif isinstance(node, ast.ClassDef):
          fim = getattr(node, "end_lineno", node.lineno)
          itens.append(f"  L{node.lineno}-L{fim}: class {node.name}")
          for sub in node.body:
            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
              sfim = getattr(sub, "end_lineno", sub.lineno)
              itens.append(f"    L{sub.lineno}-L{sfim}: def {sub.name}()")
    except SyntaxError:
      pass
  if not itens:
    for idx, l in enumerate(linhas, 1):
      s = l.strip()
      if s.startswith(("def ", "async def ", "class ", "function ", "void ", "int ")):
        itens.append(f"  L{idx}: {s[:70]}")
  cab = f"Arquivo: {caminho} ({total_linhas} linhas / {len(texto)} chars)"
  if not itens:
    return cab
  return cab + "\nEstrutura:\n" + "\n".join(itens)

def iniciar_chat():
  parser = argparse.ArgumentParser(
      description="Cliente CLI Standalone para LLM Assembly Win64 (8080/8081)"
  )
  parser.add_argument(
      "--model",
      default="qwen3-1.7b-q8_0",
      help="Modelo inicial (ex: qwen3-1.7b-q8_0, qwen3-4b-q8_0)",
  )
  parser.add_argument(
      "--temp",
      type=float,
      default=0.0,
      help="Temperatura de amostragem (padrao: 0.0)",
  )
  parser.add_argument(
      "--max-tokens",
      type=int,
      default=4096,
      help="Limite de tokens de saida (padrao: 4096)",
  )
  args = parser.parse_args()

  if not verificar_servicos():
    return

  modelo_atual = args.model
  temp_atual = args.temp
  modo_codigo = False
  ultima_resposta = ""
  arquivo_ativo = ""
  faixa_ativa: tuple[int, int] | None = None
  historico: list[dict] = []

  print(
      f"\n=== LLM Assembly CLI (Stream SSE) | Modelo: {modelo_atual} | Temp:"
      f" {temp_atual} ==="
  )
  print(
      "Comandos: /code, /load <arquivo> [ini fim | all], /save [arquivo],"
      " /run [arquivo], /model <nome>, /temp <valor>, /clear, /quit"
  )

  hist_comandos: list[str] = []

  while True:
    try:
      tag_modo = " [CODE]" if modo_codigo else ""
      entrada = ler_entrada_com_tab(
          f"\n[{modelo_atual}{tag_modo}] voce> ", hist_comandos
      ).strip()
    except (EOFError, KeyboardInterrupt):
      break

    if not entrada:
      continue
    if entrada in ("/quit", "/exit", "exit"):
      break
    if entrada in ("/clear", "/new", "/reset"):
      historico.clear()
      ultima_resposta = ""
      arquivo_ativo = ""
      faixa_ativa = None
      if modo_codigo:
        historico.append(
            {"role": "system", "content": PREFIXO_MODO_CODIGO.strip()}
        )
      print("[historico limpo]")
      continue
    if entrada == "/code":
      modo_codigo = not modo_codigo
      if modo_codigo:
        modelo_atual = "qwen3-4b-q8_0"
        if not any(m.get("role") == "system" for m in historico):
          historico.insert(
              0, {"role": "system", "content": PREFIXO_MODO_CODIGO.strip()}
          )
        print(
            "[modo codigo ATIVADO | modelo: qwen3-4b-q8_0 | use /load e"
            " /save]"
        )
      else:
        historico = [m for m in historico if m.get("role") != "system"]
        print("[modo codigo DESATIVADO]")
      continue
    if entrada.startswith(("/load ", "/read ")):
      resto_load = entrada.split(None, 1)[1].strip()
      partes_load = resto_load.rsplit(None, 2)
      modo_all = False
      ini_req: int | None = None
      fim_req: int | None = None

      if len(partes_load) >= 2 and partes_load[-1].lower() == "all":
        alvo_load = " ".join(partes_load[:-1]).strip()
        modo_all = True
      elif (
          len(partes_load) == 3
          and partes_load[1].isdigit()
          and partes_load[2].isdigit()
      ):
        alvo_load = partes_load[0].strip()
        ini_req = int(partes_load[1])
        fim_req = int(partes_load[2])
      else:
        alvo_load = resto_load

      p_load = Path(alvo_load)
      if not p_load.exists() or not p_load.is_file():
        print(f"[arquivo nao encontrado: {p_load}]")
        continue

      conteudo_arq = p_load.read_text(encoding="utf-8", errors="replace")
      linhas_arq = conteudo_arq.splitlines()
      mapa_str = gerar_mapa_estrutura(p_load, conteudo_arq)
      ext_arq = p_load.suffix.lstrip(".") or "txt"
      arquivo_ativo = str(p_load)

      if len(conteudo_arq) > 3500 and ini_req is None and not modo_all:
        faixa_ativa = None
        print(f"\n{mapa_str}")
        print(
            f"\n[arquivo grande ({len(conteudo_arq)} chars) — carregado apenas"
            " o mapa estrutural para prefill rapido]"
        )
        print(
            f"[dica: use '/load {p_load} <linha_ini> <linha_fim>' para editar"
            " um trecho ou '/load "
            f"{p_load} all' para carregar inteiro]"
        )
        historico.append({
            "role": "user",
            "content": (
                f"Mapa estrutural do arquivo `{arquivo_ativo}`:\n\n{mapa_str}\n\n"
                "Responda com base nesta estrutura ou peca um intervalo de"
                " linhas."
            ),
        })
        historico.append({
            "role": "assistant",
            "content": f"Mapa estrutural de `{arquivo_ativo}` recebido.",
        })
        continue

      if ini_req is not None and fim_req is not None:
        i0 = max(1, ini_req)
        i1 = min(len(linhas_arq), fim_req)
        trecho = "\n".join(linhas_arq[i0 - 1 : i1])
        faixa_ativa = (i0, i1)
        desc_faixa = f"linhas {i0} a {i1} de {len(linhas_arq)}"
      else:
        trecho = conteudo_arq
        faixa_ativa = None
        desc_faixa = f"arquivo completo ({len(linhas_arq)} linhas)"

      historico.append({
          "role": "user",
          "content": (
              f"Arquivo `{arquivo_ativo}` ({desc_faixa}):\n\n"
              f"```{ext_arq}\n{trecho}\n```\n\n"
              "Aguarde minhas instrucoes sobre este codigo."
          ),
      })
      historico.append({
          "role": "assistant",
          "content": (
              f"Trecho de `{arquivo_ativo}` ({desc_faixa}) carregado. Pode"
              " enviar suas instrucoes."
          ),
      })
      print(
          f"[carregado: {p_load.resolve()} | {desc_faixa} ({len(trecho)}"
          " chars)]"
      )
      continue
    if entrada == "/save" or entrada.startswith("/save "):
      partes_save = entrada.split(None, 1)
      destino = (
          partes_save[1].strip() if len(partes_save) > 1 else arquivo_ativo
      )
      if not destino:
        print("[uso: /save nome_do_arquivo.py (ou carregue antes com /load)]")
        continue
      codigo = extrair_ultimo_bloco_codigo(ultima_resposta)
      if not codigo:
        print("[nenhum bloco ```...``` encontrado na ultima resposta]")
        continue
      p = Path(destino)
      p.parent.mkdir(parents=True, exist_ok=True)
      if (
          faixa_ativa is not None
          and str(p) == arquivo_ativo
          and p.exists()
      ):
        orig_linhas = p.read_text(encoding="utf-8", errors="replace").splitlines()
        i0, i1 = faixa_ativa
        novas_linhas = codigo.rstrip("\n").splitlines()
        resultado_linhas = (
            orig_linhas[: i0 - 1] + novas_linhas + orig_linhas[i1:]
        )
        p.write_text("\n".join(resultado_linhas) + "\n", encoding="utf-8")
        print(
            f"[atualizado trecho L{i0}-L{i1} em {p.resolve()}"
            f" ({len(novas_linhas)} linhas aplicadas)]"
        )
      else:
        p.write_text(codigo, encoding="utf-8")
        arquivo_ativo = str(p)
        faixa_ativa = None
        print(f"[salvo: {p.resolve()} ({len(codigo)} bytes)]")
      continue
    if entrada == "/run" or entrada.startswith("/run "):
      partes_run = entrada.split(None, 1)
      alvo = partes_run[1].strip() if len(partes_run) > 1 else arquivo_ativo
      if not alvo:
        print("[uso: /run nome_do_arquivo.py (ou carregue antes com /load)]")
        continue
      print(f"[executando: {alvo}]")
      rc, saida_exec = executar_arquivo_local(alvo)
      print(f"[exit={rc}]\n{saida_exec}")
      if rc != 0:
        historico.append({
            "role": "user",
            "content": (
                f"Executei o arquivo {alvo} e ocorreu o erro abaixo"
                f" (exit={rc}). Corrija o codigo completo:\n\n{saida_exec}"
            ),
        })
        print(
            "[erro anexado ao historico — digite 'corrija' ou envie instrucoes]"
        )
      continue
    if entrada.startswith("/model "):
      novo = entrada.split(None, 1)[1].strip()
      if novo:
        modelo_atual = novo
        print(f"[modelo alterado para: {modelo_atual}]")
      continue
    if entrada.startswith("/temp "):
      try:
        temp_atual = float(entrada.split(None, 1)[1].strip())
        print(f"[temperatura alterada para: {temp_atual}]")
      except ValueError:
        print("[uso: /temp 0.0]")
      continue

    historico.append({"role": "user", "content": entrada})

    t0 = time.perf_counter()
    try:
      resposta = enviar_mensagens_stream(
          historico,
          modelo=modelo_atual,
          temp=temp_atual,
          max_tokens=args.max_tokens,
      )
      dt = time.perf_counter() - t0
      print(f"  ({dt:.2f}s)")
      ultima_resposta = resposta
      historico.append({"role": "assistant", "content": resposta})
    except Exception as e:
      print(f"\n[ERRO] Falha na comunicacao com o servico: {e}")
      historico.pop()


if __name__ == "__main__":
  iniciar_chat()
