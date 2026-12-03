import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request

BASE_DIR = Path(__file__).resolve().parent
SERVER_SCRIPT = BASE_DIR / "server_agente_standalone.py"
BASE_URL = "http://127.0.0.1:8080"


def servidor_ativo() -> bool:
  try:
    with urllib.request.urlopen(f"{BASE_URL}/v1/models", timeout=1.5) as resp:
      return resp.status == 200
  except Exception:
    return False


def garantir_servidor() -> None:
  if servidor_ativo():
    return True
  print(
      "[ERRO] O servidor HTTP nao esta rodando em http://127.0.0.1:8080.\n"
      "Inicie primeiro em outro terminal: python server_agente_standalone.py"
  )
  return False


def enviar_mensagens(historico: list[dict]) -> str:
  payload = json.dumps(
      {
          "model": "qwen3-1.7b-agent",
          "messages": historico,
          "temperature": 0.2,
          "max_tokens": 512,
      },
      ensure_ascii=False,
  ).encode("utf-8")

  req = urllib.request.Request(
      f"{BASE_URL}/v1/chat/completions",
      data=payload,
      headers={"Content-Type": "application/json; charset=utf-8"},
      method="POST",
  )
  with urllib.request.urlopen(req, timeout=900) as resp:
    data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def iniciar_chat():
  garantir_servidor()
  historico: list[dict] = []

  print("\nQwen3-1.7B ASM Agente Standalone (comandos: /clear, /quit)")
  while True:
    try:
      entrada = input("\nvoce> ").strip()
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

    historico.append({"role": "user", "content": entrada})
    print("asm-llm> ", end="", flush=True)

    t0 = time.perf_counter()
    try:
      resposta = enviar_mensagens(historico)
      dt = time.perf_counter() - t0
      print(f"{resposta}\n  ({dt:.2f}s)")
      historico.append({"role": "assistant", "content": resposta})
    except Exception as e:
      print(f"\n[ERRO] Falha na comunicacao com o servico: {e}")
      historico.pop()


if __name__ == "__main__":
  iniciar_chat()
