import ctypes
import os
import shutil
import sys
import time
import numpy as np
from auto_split import WorkerCapsPacket, read_asmbin_info, benchmark_local_gops, compute_optimal_splits

def load_core_dll(dll_path: str):
    c = ctypes.WinDLL(dll_path)
    c.llm_init.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64]
    c.llm_init.restype  = ctypes.c_int64
    c.llm_forward.argtypes = [ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint32]
    c.llm_forward.restype  = ctypes.POINTER(ctypes.c_float)
    c.llm_forward_batchN_logits.argtypes = [
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint64, ctypes.c_uint64,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_float))
    ]
    c.llm_sample_greedy.argtypes = []
    c.llm_sample_greedy.restype  = ctypes.c_uint64
    c.llm_shutdown.argtypes = []
    return c

def run_speculative_session(
    draft_model: str = "models/qwen3-0.6b-q4_0.asmbin",
    target_model: str = "models/qwen3-4b-q8_0.asmbin",
    worker_ip: str | None = None,
    draft_k: int = 5,
    n_generate: int = 40,
    max_ctx: int = 512,
    local_threads: int = 4,
    max_payload: int = 1500,
    verbose: bool = True,
) -> dict:
    # Copy llm_core.dll -> llm_draft.dll so Windows loads two isolated g_ctx arenas
    draft_dll_path = "./llm_draft.dll"
    shutil.copy2("./llm_core.dll", draft_dll_path)

    draft  = load_core_dll(draft_dll_path)
    target = load_core_dll("./llm_core.dll")

    if draft.llm_init(draft_model.encode("utf-8"), max_ctx, local_threads) != 0:
        raise RuntimeError(f"Falha ao carregar draft: {draft_model}")
    if target.llm_init(target_model.encode("utf-8"), max_ctx, local_threads) != 0:
        draft.llm_shutdown()
        raise RuntimeError(f"Falha ao carregar target: {target_model}")

    try:
        net = None
        if worker_ip:
            net = ctypes.WinDLL("./net_proxy.dll")
            net.udp_proxy_init.argtypes = [ctypes.c_char_p, ctypes.c_uint16, ctypes.c_uint16]
            net.udp_proxy_init.restype  = ctypes.c_int
            net.udp_proxy_set_dtype.argtypes = [ctypes.c_uint8]
            net.udp_proxy_handshake.argtypes = [ctypes.POINTER(WorkerCapsPacket), ctypes.POINTER(ctypes.c_uint32)]
            net.udp_proxy_handshake.restype  = ctypes.c_int
            net.udp_proxy_load_model.argtypes = [ctypes.c_char_p]
            net.udp_proxy_load_model.restype  = ctypes.c_int

            target.llm_get_weights_anchor.restype = ctypes.c_void_p
            target.llm_set_remote_worker.argtypes = [ctypes.c_uint64, ctypes.c_void_p]
            target.llm_set_thread_weights.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint32)]

            if net.udp_proxy_init(worker_ip.encode("utf-8"), 9000, max_payload) == 0:
                net.udp_proxy_set_dtype(1)
                caps = WorkerCapsPacket()
                rtt_us = ctypes.c_uint32()
                if net.udp_proxy_handshake(ctypes.byref(caps), ctypes.byref(rtt_us)) == 0:
                    if net.udp_proxy_load_model(os.path.basename(target_model).encode("utf-8")) == 0:
                        t_info = read_asmbin_info(target_model)
                        loc_gops = benchmark_local_gops(target, t_info["dim"], local_threads, t_info.get("is_q8", False))
                        plan = compute_optimal_splits(loc_gops, caps.bench_gops, rtt_us.value, caps.ram_avail_mb, t_info)
                        anchor = target.llm_get_weights_anchor()
                        net.udp_proxy_set_anchor(anchor)
                        target.llm_set_remote_worker(local_threads, ctypes.cast(net.udp_proxy_matmul, ctypes.c_void_p))
                        w_arr = (ctypes.c_uint32 * len(plan["tp_weights"]))(*plan["tp_weights"])
                        target.llm_set_thread_weights(len(plan["tp_weights"]), w_arr)

        t_info = read_asmbin_info(target_model)
        vocab_size = t_info["vocab_size"]
        batch_cap = draft_k + 1

        # Contiguous buffer [batch_cap, vocab_size] required by llm_forward_batchN_logits
        logits_mat = np.zeros((batch_cap, vocab_size), dtype=np.float32)
        ptr_arr = (ctypes.POINTER(ctypes.c_float) * batch_cap)(
            *[logits_mat[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for i in range(batch_cap)]
        )
        tok_buf = (ctypes.c_uint32 * batch_cap)()

        # Prompt seed token: <|im_start|> (151644)
        cur_tok = 151644
        pos = 0
        generated = []
        total_drafted = 0
        total_accepted = 0
        rounds = 0

        t0 = time.perf_counter()
        while len(generated) < n_generate:
            k_step = min(draft_k, n_generate - len(generated))

            # 1. Draft k_step tokens locally on Master (0.6B, 0 network RTTs)
            draft_toks = []
            d_in = cur_tok
            for i in range(k_step):
                draft.llm_forward(d_in, pos + i, 1)
                d_next = int(draft.llm_sample_greedy())
                draft_toks.append(d_next)
                d_in = d_next

            # 2. Verify [cur_tok, d_0, ..., d_{k-1}] in ONE batched pass on Target
            n_verify = k_step + 1
            tok_buf[0] = cur_tok
            for i in range(k_step):
                tok_buf[i + 1] = draft_toks[i]

            target.llm_forward_batchN_logits(tok_buf, n_verify, pos, ptr_arr)

            # 3. Greedy rejection check (100% mathematically identical to Target)
            accepted = 0
            next_tok = int(np.argmax(logits_mat[0]))
            for i in range(k_step):
                if next_tok == draft_toks[i]:
                    generated.append(next_tok)
                    accepted += 1
                    next_tok = int(np.argmax(logits_mat[i + 1]))
                else:
                    break

            # Always emit the target's corrected/bonus token
            if len(generated) < n_generate:
                generated.append(next_tok)

            # Sync draft KV cache if it stepped past the rejection point
            # Draft KV cache already holds [pos .. pos+k_step-1]; overwrite pos+accepted onward cleanly on next step

            total_drafted += k_step
            total_accepted += accepted
            rounds += 1
            pos += accepted + 1
            cur_tok = next_tok

        dt = time.perf_counter() - t0
        tok_s = len(generated) / dt if dt > 0 else 0.0
        acc_rate = (total_accepted / max(total_drafted, 1)) * 100.0
        mode_lbl = f"Cluster ({worker_ip})" if worker_ip else "Standalone Local"

        if verbose:
            print(f"=== Decodificacao Especulativa ({mode_lbl} | K={draft_k}) ===")
            print(f"Draft  : {os.path.basename(draft_model)} -> Target: {os.path.basename(target_model)}")
            print(f"Aceite : {total_accepted}/{total_drafted} ({acc_rate:.1f}%) | Rodadas={rounds} | Media={(len(generated)/rounds):.2f} tok/rodada")
            print(f"Vazao  : {tok_s:.2f} tok/s ({(dt/len(generated))*1000:.2f} ms/tok) | Tokens={generated[:10]}")
        return {
            "tok_s": tok_s,
            "acc_rate": acc_rate,
            "tok_per_round": len(generated) / max(rounds, 1),
            "tokens": generated,
        }
    finally:
        target.llm_shutdown()
        draft.llm_shutdown()

if __name__ == "__main__":
    target_mdl = sys.argv[1] if len(sys.argv) > 1 else "models/qwen3-4b-q8_0.asmbin"
    ip         = sys.argv[2] if len(sys.argv) > 2 else None
    k          = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    run_speculative_session(target_model=target_mdl, worker_ip=ip, draft_k=k)
