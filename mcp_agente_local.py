import json
import sys
import urllib.request

SERVER_URL = "http://localhost:8081/v1/chat/completions"

def consultar_agente_local(tarefa: str, progress_token=None) -> str:
  payload = json.dumps({
      "model": "qwen3-1.7b-asm",
      "messages": [{"role": "user", "content": tarefa}],
      "max_tokens": 384,
      "temperature": 0.1,
      "stream": True,
  }).encode("utf-8")

  req = urllib.request.Request(
      SERVER_URL,
      data=payload,
      headers={"Content-Type": "application/json"},
      method="POST",
  )
  opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
  partes = []
  ticks = 0

  try:
    with opener.open(req, timeout=600) as resp:
      for raw_line in resp:
        linha = raw_line.decode("utf-8", errors="replace").strip()
        if not linha:
          continue
        if linha.startswith(":"):
          # Recebeu keep-alive (: ping) do server_agente_standalone.py -> avisa o OpenCode!
          ticks += 1
          if progress_token is not None:
            notif = {
                "jsonrpc": "2.0",
                "method": "notifications/progress",
                "params": {
                    "progressToken": progress_token,
                    "progress": ticks,
                    "message": (
                        "Sub-agente Qwen3-1.7B processando tarefa local..."
                    ),
                },
            }
            sys.stdout.write(json.dumps(notif, ensure_ascii=False) + "\n")
            sys.stdout.flush()
          continue

        if linha.startswith("data: "):
          dado = linha[6:].strip()
          if dado == "[DONE]":
            break
          try:
            chunk = json.loads(dado)
            delta = chunk["choices"][0].get("delta", {})
            if "content" in delta and delta["content"]:
              partes.append(delta["content"])
          except Exception:
            pass

    return (
        "".join(partes).strip()
        or "(Sub-agente concluiu sem texto de retorno)"
    )
  except Exception as e:
    return (
        f"Erro ao conectar ao server_agente_standalone.py em {SERVER_URL}: {e}"
    )


def responder_mcp(msg_id, result=None, error=None):
  resp = {"jsonrpc": "2.0", "id": msg_id}
  if error is not None:
    resp["error"] = error
  else:
    resp["result"] = result
  sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
  sys.stdout.flush()


def main():
  for linha in sys.stdin:
    linha = linha.strip()
    if not linha:
      continue
    try:
      req = json.loads(linha)
    except json.JSONDecodeError:
      continue

    method = req.get("method", "")
    msg_id = req.get("id")

    if method == "initialize":
      responder_mcp(
          msg_id,
          {
              "protocolVersion": "2024-11-05",
              "capabilities": {"tools": {}},
              "serverInfo": {
                  "name": "agente-local-qwen3-asm",
                  "version": "1.0.0",
              },
          },
      )
    elif method == "notifications/initialized":
      continue
    elif method == "tools/list":
      responder_mcp(
          msg_id,
          {
              "tools": [{
                  "name": "executar_tarefa_local",
                  "description": (
                      "Delega uma tarefa local na maquina Windows (inspecionar"
                      " arquivos, rodar comandos de diagnostico, listar"
                      " diretorios, verificar hostname/sistema) para o"
                      " sub-agente local Qwen3-1.7B ASM e retorna apenas o"
                      " resultado sintetizado."
                  ),
                  "inputSchema": {
                      "type": "object",
                      "properties": {
                          "tarefa": {
                              "type": "string",
                              "description": (
                                  "Descricao clara do que verificar ou"
                                  " executar localmente na maquina."
                              ),
                          }
                      },
                      "required": ["tarefa"],
                  },
              }]
          },
      )
    elif method == "tools/call":
      params = req.get("params", {})
      nome = params.get("name")
      args = params.get("arguments", {})
      meta = params.get("_meta", {})
      p_token = meta.get("progressToken")
      if nome == "executar_tarefa_local":
        saida = consultar_agente_local(
            args.get("tarefa", ""), progress_token=p_token
        )
        responder_mcp(
            msg_id,
            {"content": [{"type": "text", "text": saida}], "isError": False},
        )
    elif msg_id is not None:
      responder_mcp(msg_id, {})


if __name__ == "__main__":
  main()
