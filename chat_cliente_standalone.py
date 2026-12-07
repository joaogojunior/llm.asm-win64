import argparse
import json
import time
import urllib.error
import urllib.request

BASE_URL_8080 = "http://127.0.0.1:8080"
BASE_URL_8081 = "http://127.0.0.1:8081"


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

  with urllib.request.urlopen(req, timeout=900) as resp:
    for raw_line in resp:
      line = raw_line.decode("utf-8", errors="replace").strip()
      if not line or not line.startswith("data: "):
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
        if not em_reasoning:
          print("\n[trace] ", end="", flush=True)
          em_reasoning = True
        print(r_tok, end="", flush=True)

      c_tok = delta.get("content")
      if c_tok:
        if not em_content:
          if em_reasoning:
            print("\n")
          print("asm-llm> ", end="", flush=True)
          em_content = True
        print(c_tok, end="", flush=True)
        resposta_partes.append(c_tok)

  print()
  return "".join(resposta_partes)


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
      help="Limite de tokens de saida (padrao: 1024)",
  )
  args = parser.parse_args()

  if not verificar_servicos():
    return

  modelo_atual = args.model
  temp_atual = args.temp
  historico: list[dict] = []

  print(
      f"\n=== LLM Assembly CLI (Stream SSE) | Modelo: {modelo_atual} | Temp:"
      f" {temp_atual} ==="
  )
  print("Comandos: /model <nome>, /temp <valor>, /clear, /quit")

  while True:
    try:
      entrada = input(f"\n[{modelo_atual}] voce> ").strip()
    except (EOFError, KeyboardInterrupt):
      break

    if not entrada:
      continue
    if entrada in ("/quit", "/exit", "exit"):
      break
    if entrada in ("/clear", "/new", "/reset"):
      historico.clear()
      print("[historico limpo]")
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
      historico.append({"role": "assistant", "content": resposta})
    except Exception as e:
      print(f"\n[ERRO] Falha na comunicacao com o servico: {e}")
      historico.pop()


if __name__ == "__main__":
  iniciar_chat()
