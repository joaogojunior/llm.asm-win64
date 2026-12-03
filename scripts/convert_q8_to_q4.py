import struct
import sys
import time
import numpy as np

MAGIC = b"ASML"
FLAG_Q4_0 = 8


def align64(n: int) -> int:
  return (n + 63) & ~63


def quantize_q8_rows_to_q4(raw_bytes: bytes, M: int, K: int) -> bytes:
  """Converte [M, K + (K//32)*2] Q8_0 v2 (fp16 scales) para [M, (K//2) + (K//32)*2] Q4_0."""
  nb = K // 32
  stride_q8 = K + nb * 2
  arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(M, stride_q8)

  q8 = arr[:, :K].view(np.int8).reshape(M, nb, 32).astype(np.float32)
  s_q8 = arr[:, K:].copy().view("<f2").astype(np.float32)  # [M, nb]

  # Reconstrói pesos em float32 e re-quantiza para 4 bits simétricos [-8, 7]
  w = q8 * s_q8[:, :, None]
  amax = np.max(np.abs(w), axis=2)
  scale_f32 = np.where(
      amax > 0.0, amax / np.float32(7.0), np.float32(0.0)
  ).astype(np.float32)
  scale_f16 = scale_f32.astype(np.float16)
  scale_eff = scale_f16.astype(np.float32)
  inv_scale = np.where(
      scale_eff > 0.0, np.float32(1.0) / scale_eff, np.float32(0.0)
  ).astype(np.float32)

  q4_signed = np.clip(np.rint(w * inv_scale[:, :, None]), -8, 7).astype(
      np.int8
  )
  q4_u8 = (q4_signed + 8).astype(np.uint8)  # [M, nb, 32] em 0..15

  # Empacota 2 pesos por byte: low nibble = [0..15], high nibble = [16..31]
  lo = q4_u8[:, :, :16]
  hi = q4_u8[:, :, 16:]
  packed = (lo | (hi << 4)).reshape(M, K // 2)
  s_q4_bytes = scale_f16.astype("<f2").view(np.uint8).reshape(M, nb * 2)

  out = np.concatenate([packed, s_q4_bytes], axis=1)
  return out.tobytes()


def convert_asmbin_q8_to_q4(in_path: str, out_path: str):
  t0 = time.time()
  with open(in_path, "rb") as f:
    src = f.read()

  magic = src[:4]
  assert magic == MAGIC, f"Magic invalido: {magic}"
  (
      version,
      dim,
      hidden_dim,
      n_layers,
      n_heads,
      n_kv_heads,
      head_dim,
      vocab_size,
      max_seq_len,
      rms_eps,
      rope_theta,
      eos1,
      eos2,
      ht_mask,
      flags,
      off_tok,
      off_embed,
      off_layers,
      layer_stride,
      off_final_norm,
      file_size,
  ) = struct.unpack_from("<IIIIIIIIIIffIIIQQQQQQ", src, 4)

  assert version == 2, f"Esperado .asmbin v2 (fp16 scales), encontrado v{version}"
  q_dim = n_heads * head_dim
  kv_dim = n_kv_heads * head_dim

  dim_stride_q8 = dim + (dim >> 4)
  qdim_stride_q8 = q_dim + (q_dim >> 4)
  hdim_stride_q8 = hidden_dim + (hidden_dim >> 4)

  dim_stride_q4 = (dim >> 1) + (dim >> 4)
  qdim_stride_q4 = (q_dim >> 1) + (q_dim >> 4)
  hdim_stride_q4 = (hidden_dim >> 1) + (hidden_dim >> 4)

  # Copia secao tokenizer + embeddings intactos ate off_layers
  out = bytearray(src[:off_layers])
  new_off_layers = len(out)

  for l in range(n_layers):
    base = off_layers + l * layer_stride
    pos = base

    # 4 normas FP32 intactas
    norms_len = (dim + head_dim + head_dim + dim) * 4
    out.extend(src[pos : pos + norms_len])
    pos += norms_len

    def read_q8_mat(rows, cols, stride):
      nonlocal pos
      pos = align64(pos)
      sz = rows * stride
      blob = src[pos : pos + sz]
      pos += sz
      return blob

    def write_q4_mat(blob_q4):
      pad = align64(len(out)) - len(out)
      if pad:
        out.extend(b"\x00" * pad)
      out.extend(blob_q4)

    q_w = read_q8_mat(q_dim, dim, dim_stride_q8)
    k_w = read_q8_mat(kv_dim, dim, dim_stride_q8)
    v_w = read_q8_mat(kv_dim, dim, dim_stride_q8)
    o_w = read_q8_mat(dim, q_dim, qdim_stride_q8)
    g_w = read_q8_mat(hidden_dim, dim, dim_stride_q8)
    u_w = read_q8_mat(hidden_dim, dim, dim_stride_q8)
    d_w = read_q8_mat(dim, hidden_dim, hdim_stride_q8)

    layer_start = len(out) - norms_len
    write_q4_mat(quantize_q8_rows_to_q4(q_w, q_dim, dim))
    write_q4_mat(quantize_q8_rows_to_q4(k_w, kv_dim, dim))
    write_q4_mat(quantize_q8_rows_to_q4(v_w, kv_dim, dim))
    write_q4_mat(quantize_q8_rows_to_q4(o_w, dim, q_dim))
    write_q4_mat(quantize_q8_rows_to_q4(g_w, hidden_dim, dim))
    write_q4_mat(quantize_q8_rows_to_q4(u_w, hidden_dim, dim))
    write_q4_mat(quantize_q8_rows_to_q4(d_w, dim, hidden_dim))

    pad_end = align64(len(out)) - len(out)
    if pad_end:
      out.extend(b"\x00" * pad_end)
    if l == 0:
      new_layer_stride = len(out) - layer_start

  # Copia final_norm intacta
  new_off_final_norm = len(out)
  out.extend(src[off_final_norm : off_final_norm + dim * 4])
  pad_f = align64(len(out)) - len(out)
  if pad_f:
    out.extend(b"\x00" * pad_f)

  new_file_size = len(out)
  new_flags = flags | FLAG_Q4_0

  struct.pack_into("<I", out, 60, new_flags)
  struct.pack_into(
      "<QQQQ",
      out,
      80,
      new_off_layers,
      new_layer_stride,
      new_off_final_norm,
      new_file_size,
  )

  with open(out_path, "wb") as f:
    f.write(out)

  print(
      f"Convertido em {time.time() - t0:.2f}s: {in_path} ({len(src)/1e6:.1f} MB)"
      f" -> {out_path} ({new_file_size/1e6:.1f} MB)"
  )


if __name__ == "__main__":
  convert_asmbin_q8_to_q4(sys.argv[1], sys.argv[2])
