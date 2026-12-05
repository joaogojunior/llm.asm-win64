import argparse
import os
import re
import subprocess
import sys
import time

EXPORT_SCRIPT = os.path.join("scripts", "export_weights.py")


def obter_prefixo_modelo(model_dir: str) -> str:
  nome_pasta = os.path.basename(os.path.normpath(model_dir)).lower()
  return re.sub(r"-(?:bf16|fp16|fp32)$", "", nome_pasta)


def main() -> None:
  parser = argparse.ArgumentParser(
      description=(
          "Exporta um modelo Hugging Face (BF16/FP16) para Q4_0, Q4_K e Q8_0"
          " (.asmbin)."
      )
  )
  parser.add_argument(
      "model_dir",
      help="Caminho da pasta do modelo base (ex: models/qwen3-4b-bf16)",
  )
  parser.add_argument(
      "--out-dir",
      default="models",
      help="Pasta de destino dos arquivos .asmbin (padrao: models)",
  )
  parser.add_argument(
      "--max-seq-len",
      type=int,
      default=8192,
      help="Contexto maximo exportado (padrao: 8192)",
  )
  args = parser.parse_args()

  if not os.path.isdir(args.model_dir):
    print(f"Erro: diretorio nao encontrado: {args.model_dir}")
    sys.exit(1)

  os.makedirs(args.out_dir, exist_ok=True)
  prefixo = obter_prefixo_modelo(args.model_dir)

  alvos = [
      {
          "nome": f"{prefixo} Q4_0",
          "out": os.path.join(args.out_dir, f"{prefixo}-q4_0.asmbin"),
          "flags": ["--quant", "q4_0", "--embed-quant", "q4_0"],
      },
      {
          "nome": f"{prefixo} Q4_K",
          "out": os.path.join(args.out_dir, f"{prefixo}-q4_k.asmbin"),
          "flags": ["--quant", "q4_k", "--embed-quant", "q8_0"],
      },
      {
          "nome": f"{prefixo} Q8_0",
          "out": os.path.join(args.out_dir, f"{prefixo}-q8_0.asmbin"),
          "flags": ["--quant", "q8_0", "--scale-dtype", "fp16"],
      },
  ]

  for alvo in alvos:
    print("\n==========================================")
    print(f"Exportando {alvo['nome']} -> {alvo['out']}")
    print("==========================================")
    cmd = [
        sys.executable,
        EXPORT_SCRIPT,
        "--model-dir",
        args.model_dir,
        "--out",
        alvo["out"],
        "--max-seq-len",
        str(args.max_seq_len),
        *alvo["flags"],
    ]
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True)
    dt = time.perf_counter() - t0
    mb = os.path.getsize(alvo["out"]) / (1024 * 1024)
    print(f"Concluido em {dt:.1f}s ({mb:.1f} MB)")


if __name__ == "__main__":
  main()
