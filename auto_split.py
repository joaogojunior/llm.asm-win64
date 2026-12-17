import ctypes
import struct
import time

class WorkerCapsPacket(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("pkt_type",        ctypes.c_uint8),
        ("cpu_brand",       ctypes.c_char * 48),
        ("has_avx2",        ctypes.c_uint8),
        ("logical_threads", ctypes.c_uint16),
        ("active_threads",  ctypes.c_uint16),
        ("ram_total_mb",    ctypes.c_uint64),
        ("ram_avail_mb",    ctypes.c_uint64),
        ("bench_gops",      ctypes.c_double),
        ("bench_us",        ctypes.c_uint32),
    ]

def read_asmbin_info(model_path: str):
    """Lê dimensões e tamanhos reais (em MB) diretamente do cabeçalho do .asmbin."""
    with open(model_path, "rb") as f:
        hdr = f.read(128)
    u32 = struct.unpack("<32I", hdr)
    dim          = u32[2]
    hidden_dim   = u32[3]
    n_layers     = u32[4]
    vocab_size   = u32[8]
    off_embed    = struct.unpack_from("<Q", hdr, 72)[0]
    off_layers   = struct.unpack_from("<Q", hdr, 80)[0]
    layer_stride = struct.unpack_from("<Q", hdr, 88)[0]

    layer_mb   = layer_stride / (1024.0 * 1024.0)
    lm_head_mb = max(1.0, (off_layers - off_embed) / (1024.0 * 1024.0))
    return {
        "dim": dim,
        "hidden_dim": hidden_dim,
        "n_layers": n_layers,
        "vocab_size": vocab_size,
        "layer_mb": layer_mb,
        "lm_head_mb": lm_head_mb,
        "is_q8": True if u32[1] < 4 else ((u32[15] & 8) == 0),
        "is_q4k": False if u32[1] < 4 else ((u32[15] & 32) != 0),
    }

def benchmark_local_gops(core_dll, dim=1024, n_threads=2, is_q8=False):
    """Mede a vazão real (GOPS) das threads AVX2 locais do Mestre."""
    get_anchor = core_dll.llm_get_weights_anchor
    get_anchor.restype = ctypes.c_void_p
    anchor = get_anchor()

    xq = (ctypes.c_uint8 * dim)()
    xs = (ctypes.c_float * (dim // 32))(*([1.0] * (dim // 32)))
    out = (ctypes.c_float * dim)()

    slice_fn = core_dll.llm_remote_matmul_slice
    slice_fn.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64
    ]

    flags = (1 << 32) | (0 if is_q8 else 1)
    for _ in range(5):
        slice_fn(anchor, xq, xs, out, dim, 0, dim, flags)

    iters = 50
    t0 = time.perf_counter()
    for _ in range(iters):
        slice_fn(anchor, xq, xs, out, dim, 0, dim, flags)

    dt = time.perf_counter() - t0

    single_gops = (2.0 * dim * dim * iters / dt) / 1e9
    eff_threads = 1.0 + 0.85 * max(0, n_threads - 1)
    return single_gops * eff_threads

def compute_optimal_splits(
    local_gops: float,
    remote_gops: float,
    rtt_us: float,
    remote_ram_avail_mb: int,
    model_info: dict,
):
    dim        = model_info["dim"]
    hidden_dim = model_info["hidden_dim"]
    n_layers   = model_info["n_layers"]
    vocab_size = model_info["vocab_size"]
    layer_mb   = model_info["layer_mb"]
    lm_head_mb = model_info["lm_head_mb"]

    # --- 1. Tensor Parallel Optimal Weight Split ---
    avg_flops_per_proj = 2.0 * ((3 * dim * dim + 3 * dim * hidden_dim) / 6.0)
    t_local_us = (avg_flops_per_proj / (local_gops * 1e9)) * 1e6

    eff_rtt = min(float(rtt_us), 300.0)
    net_penalty = max(0.25, 1.0 - (eff_rtt / max(t_local_us * 8.0, 1.0)))
    bw_factor = 0.50 if (model_info.get("is_q8", False) or model_info.get("is_q4k", False)) else 1.0
    eff_remote_gops = remote_gops * bw_factor * net_penalty

    ratio_remote = eff_remote_gops / (local_gops + eff_remote_gops) if (local_gops + eff_remote_gops) > 0 else 0.0
    ratio_remote = min(max(ratio_remote, 0.0), 0.45)

    w_local = max(1, int(round((1.0 - ratio_remote) * 1000)))
    w_remote = max(1, int(round(ratio_remote * 1000)))

    # --- 2. Pipeline Parallel Optimal Split Layer ---
    usable_ram_mb = max(0.0, remote_ram_avail_mb - lm_head_mb - 256.0)
    max_remote_layers = min(n_layers - 1, int(usable_ram_mb // max(layer_mb, 0.1)))

    flops_per_layer = 2.0 * (4 * dim * dim + 3 * dim * hidden_dim)
    flops_lm_head   = 2.0 * dim * vocab_size

    t_layer_local_ms  = (flops_per_layer / (local_gops * 1e9)) * 1e3
    t_layer_remote_ms = (flops_per_layer / (max(remote_gops, 0.1) * 1e9)) * 1e3
    t_lm_local_ms     = (flops_lm_head / (local_gops * 1e9)) * 1e3
    t_lm_remote_ms    = (flops_lm_head / (max(remote_gops, 0.1) * 1e9)) * 1e3
    t_net_ms          = (rtt_us / 1e3) + 0.35

    best_split = n_layers
    best_time_ms = float("inf")
    for k in range(0, max(1, max_remote_layers + 1)):
        split_l = n_layers - k
        t_stage0 = split_l * t_layer_local_ms
        t_stage1 = k * t_layer_remote_ms + t_lm_remote_ms
        total_ms = t_stage0 + t_net_ms + t_stage1
        if total_ms < best_time_ms:
            best_time_ms = total_ms
            best_split = split_l

    return {
        "local_gops": round(local_gops, 2),
        "remote_gops": round(remote_gops, 2),
        "tp_w_local": w_local,
        "tp_w_remote": w_remote,
        "tp_remote_pct": round((w_remote * 100.0) / (w_local + w_remote), 1),
        "pipe_split_layer": best_split,
        "pipe_remote_layers": n_layers - best_split,
        "pipe_est_ms": round(best_time_ms, 2),
        "standalone_est_ms": round(n_layers * t_layer_local_ms + t_lm_local_ms, 2),
    }
