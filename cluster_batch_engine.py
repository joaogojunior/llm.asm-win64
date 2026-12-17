import ctypes
import os
from pathlib import Path
import queue
import struct
import threading
import time
from auto_split import WorkerCapsPacket, read_asmbin_info, benchmark_local_gops, compute_optimal_splits

TOK_IM_END = 151645
TOK_ENDOFTEXT = 151643

class ClusterMultiBatchCoordinator:
    """
    Coordena:
      1) Backends distribuidos (standalone, tp, pipeline, megatron, remote)
      2) Multi-Prompt Batch continuo (N=2..12 clientes simultaneos no chat_cliente_standalone.py)
    """
    def __init__(
        self,
        base_engine,
        mode: str = "standalone",
        worker_ip: str = "192.168.1.8",
        mtu: int = 1500,
        dtype: str = "fp16",
        split_override: str = "auto",
        remote_pct: str = "auto",
    ):
        self.base = base_engine
        self.mode = mode.lower().strip()
        self.worker_ip = worker_ip
        self.mtu = int(mtu)
        self.dtype_name = dtype.lower().strip()
        self.dtype_code = {"fp32": 0, "fp16": 1, "q8": 2, "delta-q4": 3}.get(self.dtype_name, 1)
        self.split_override = str(split_override).strip().lower()
        self.remote_pct = str(remote_pct).strip().lower()

        self.net = None
        self.cluster_ready = False
        self.split_layer = 0
        self.kv_rem = 0
        self.h_rem = 0
        self._active_model = None

        # Fila de requisicoes concorrentes para Multi-Prompt Batch
        self._queue: queue.Queue = queue.Queue()
        self._pending_count = 0
        self._count_lock = threading.Lock()
        self._stop = False
        self._loop_thread = threading.Thread(target=self._scheduler_loop, daemon=True)
        self._loop_thread.start()

    def _ensure_net(self):
        if self.net is not None:
            return
        n = ctypes.WinDLL("./net_proxy.dll")
        n.udp_proxy_init.argtypes = [ctypes.c_char_p, ctypes.c_uint16, ctypes.c_uint16]
        n.udp_proxy_init.restype = ctypes.c_int
        n.udp_proxy_set_dtype.argtypes = [ctypes.c_uint8]
        n.udp_proxy_handshake.argtypes = [
            ctypes.POINTER(WorkerCapsPacket),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        n.udp_proxy_handshake.restype = ctypes.c_int
        n.udp_proxy_load_model.argtypes = [ctypes.c_char_p]
        n.udp_proxy_load_model.restype = ctypes.c_int
        n.udp_proxy_pipeline.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint16,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint16,
            ctypes.c_uint8,
        ]
        n.udp_proxy_pipeline.restype = ctypes.c_uint32
        
        n.udp_proxy_pipeline_batch.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint16, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_uint16, ctypes.c_uint8]
        n.udp_proxy_pipeline_batch.restype = ctypes.c_uint32
        n.udp_proxy_set_n_layers.argtypes = [ctypes.c_uint16]

        n.udp_proxy_megatron_step.argtypes = [
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint16,
            ctypes.c_uint16,
        ]
        n.udp_proxy_megatron_step.restype = ctypes.c_uint32
        n.udp_proxy_batch_decode_step.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        n.udp_proxy_batch_decode_step.restype = ctypes.c_int
        n.udp_proxy_set_batch_tp.argtypes = [ctypes.c_uint8]
        self.net = n

    def configure_backend(self, model_path: Path):
        self._ensure_net()
        if self.mode == "standalone":
            self.net.udp_proxy_set_batch_tp(0)
            self.cluster_ready = False
            self._active_model = str(model_path)
            return

        if not self.cluster_ready or self._active_model != str(model_path):
            if self.net.udp_proxy_init(self.worker_ip.encode("utf-8"), 9000, self.mtu) != 0:
                raise RuntimeError(f"Falha socket UDP para {self.worker_ip}:9000")
            self.net.udp_proxy_set_dtype(self.dtype_code)
            self.net.udp_proxy_set_n_layers(read_asmbin_info(str(model_path))["n_layers"])
            caps = WorkerCapsPacket()
            rtt_us = ctypes.c_uint32()
            if self.net.udp_proxy_handshake(ctypes.byref(caps), ctypes.byref(rtt_us)) != 0:
                raise RuntimeError(f"Sem resposta do Worker {self.worker_ip}:9000")
            if self.net.udp_proxy_load_model(model_path.name.encode("utf-8")) != 0:
                raise RuntimeError(f"Worker nao carregou {model_path.name}")

            info = read_asmbin_info(str(model_path))
            loc_t = max(1, self.base.threads - 1) if self.mode == "tp" else self.base.threads
            loc_gops = benchmark_local_gops(
                self.base.lib, info["dim"], loc_t, info.get("is_q8", False)
            )
            plan = compute_optimal_splits(
                loc_gops, caps.bench_gops, rtt_us.value, caps.ram_avail_mb, info
            )

            self._cached_info = info
            self._cached_plan = plan
            self._cached_caps = caps
            self._cached_loc_gops = loc_gops
            self.cluster_ready = True
            self._active_model = str(model_path)

        info = self._cached_info
        plan = self._cached_plan
        caps = self._cached_caps
        loc_gops = self._cached_loc_gops

        self.base.lib.llm_set_remote_worker.argtypes = [ctypes.c_uint64, ctypes.c_void_p]
        self.base.lib.llm_set_thread_weights.argtypes = [
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint64,
        ]
        if hasattr(self.base.lib, "llm_set_n_layers"):
            self.base.lib.llm_set_n_layers.argtypes = [ctypes.c_uint64]

        if self.mode == "tp":
            loc_t = max(1, self.base.threads - 1)
            total_t = loc_t + 1
            if self.remote_pct != "auto" and float(self.remote_pct) <= 0.0:
                self.base.lib.llm_set_remote_worker(0, None)
                self.net.udp_proxy_set_batch_tp(0)
                print(f"[CLUSTER-TP] Modo 100% local (remote-pct=0)", flush=True)
                return
            if self.remote_pct != "auto":
                rp = max(0.0, min(95.0, float(self.remote_pct)))
                w_rem = max(1, int(round(rp * 10)))
                w_loc = max(1, int(round((100.0 - rp) * 10)) // loc_t)
            else:
                w_rem = plan["tp_w_remote"]
                w_loc = max(1, plan["tp_w_local"] // loc_t)

            w_list = [w_loc] * loc_t + [w_rem]
            pct_lbl = round((w_rem * 100.0) / sum(w_list), 1)
            w_arr = (ctypes.c_uint32 * total_t)(*w_list)

            proxy_fn_ptr = ctypes.cast(self.net.udp_proxy_matmul, ctypes.c_void_p)
            self.base.lib.llm_set_remote_worker(loc_t, proxy_fn_ptr)
            self.base.lib.llm_set_thread_weights(w_arr, total_t)
            self.net.udp_proxy_set_batch_tp(1)
            print(
                f"[CLUSTER-TP] Ativo ({self.worker_ip}) - Threads={loc_t}L+1R - Pesos={w_list} ({pct_lbl}% rem)",
                flush=True,
            )

        elif self.mode in ("pipeline", "remote"):
            self.base.lib.llm_set_remote_worker(0, None)
            if self.mode == "remote":
                self.split_layer = 0
            elif self.split_override != "auto":
                self.split_layer = max(0, min(info["n_layers"], int(self.split_override)))
            else:
                self.split_layer = plan["pipe_split_layer"]
            self.net.udp_proxy_set_batch_tp(0)
            print(
                f"[CLUSTER-{self.mode.upper()}] Ativo ({self.worker_ip}) - Split=L{self.split_layer}/{info['n_layers']}",
                flush=True,
            )

        elif self.mode == "megatron":
            self.base.lib.llm_set_remote_worker(0, None)
            ratio = (
                max(0.0, min(95.0, float(self.remote_pct))) / 100.0
                if self.remote_pct != "auto"
                else (caps.bench_gops / max(loc_gops + caps.bench_gops, 1e-6))
            )
            with open(model_path, "rb") as f:
                n_kv = struct.unpack("<32I", f.read(128))[6]
            hdim = info["hidden_dim"]
            if ratio <= 0.0:
                self.kv_rem = 0
                self.h_rem = 0
            else:
                self.kv_rem = max(1, min(n_kv - 1, round(n_kv * ratio))) if n_kv > 1 else 0
                self.h_rem = max(
                    256, min(hdim - 256, (int(round(hdim * ratio)) // 256) * 256)
                )
            self.net.udp_proxy_set_batch_tp(0)
            print(
                f"[CLUSTER-MEGATRON] Ativo ({self.worker_ip}) - KV_rem={self.kv_rem}/{n_kv} - MLP_rem={self.h_rem}/{hdim}",
                flush=True,
            )

    def submit_request(self, model_req: str | None, ctx_req: int | None, prompt: str, max_tokens: int, temp: float, on_token=None) -> str:
        item = {
            "model_req": model_req,
            "ctx_req": ctx_req,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temp": temp,
            "on_token": on_token,
            "done": threading.Event(),
            "result": "",
            "error": None,
        }
        with self._count_lock:
            self._pending_count += 1
        self._queue.put(item)
        item["done"].wait()
        if item["error"] is not None:
            raise item["error"]
        return item["result"]

    def _run_single_distributed(self, req: dict) -> str:
        """Executa 1 requisicao nos modos pipeline, remote ou megatron."""
        toks = self.base.encode_chatml(req["prompt"])
        max_tokens = req["max_tokens"]
        on_token = req["on_token"]
        m_bytes = str(self.base.model_path).encode("utf-8")
        info = read_asmbin_info(str(self.base.model_path))
        dim = info["dim"]
        saida = []

        if self.mode == "megatron":
            if self.kv_rem == 0 and self.h_rem == 0:
                return self.base.gerar_com_prefix_cache(req["prompt"], max_tokens=max_tokens, temp=req["temp"], on_token=on_token)
            if len(toks) > 1600: toks = toks[:256] + toks[-1344:]
            nxt = 0
            tot_p = max(len(toks), 1)
            self.base.prefill_pct = 0
            for pos, t in enumerate(toks):
                self.base.prefill_pct = int((pos * 100) / tot_p)
                nxt = int(self.net.udp_proxy_megatron_step(m_bytes, t, pos, self.kv_rem, self.h_rem))
                if nxt == 0xFFFFFFFF: raise RuntimeError("Erro UDP Megatron step")
            self.base.prefill_pct = 100
            pos = len(toks)
            for _ in range(max_tokens):
                if nxt in (TOK_ENDOFTEXT, TOK_IM_END) or pos >= 2046:
                    break
                ped = self.base.decode_token(nxt)
                saida.append(ped)
                if on_token:
                    on_token(ped)
                nxt = int(self.net.udp_proxy_megatron_step(m_bytes, nxt, pos, self.kv_rem, self.h_rem))
                if nxt == 0xFFFFFFFF: raise RuntimeError("Erro UDP Megatron decode")
                pos += 1
            return "".join(saida)

        # Pipeline ou Remote (split_layer=0)
        if self.split_layer >= info["n_layers"]:
            self.base.lib.llm_set_n_layers(info["n_layers"])
            return self.base.gerar_com_prefix_cache(req["prompt"], max_tokens=max_tokens, temp=req["temp"], on_token=on_token)
        self.base.lib.llm_set_n_layers(self.split_layer)
        self.base.lib.llm_get_buf_x.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
        self.base.lib.llm_get_buf_x.restype  = ctypes.POINTER(ctypes.c_float)
        d_out, nl_out = ctypes.c_uint64(), ctypes.c_uint64()
        buf_x = self.base.lib.llm_get_buf_x(ctypes.byref(d_out), ctypes.byref(nl_out))

        if len(toks) > 1800: toks = toks[:256] + toks[-1544:]
        nxt = 0
        tot_p = max(len(toks), 1)
        self.base.prefill_pct = 0
        MB = 8
        mb_buf = (ctypes.c_float * (MB * dim))()
        for b0 in range(0, len(toks), MB):
            chunk_t = toks[b0:b0 + MB]
            cnt = len(chunk_t)
            for j, t in enumerate(chunk_t):
                self.base.lib.llm_forward(t, b0 + j, 0)
                ctypes.memmove(ctypes.addressof(mb_buf) + j * dim * 4, buf_x, dim * 4)
            self.base.prefill_pct = int(((b0 + cnt) * 100) / tot_p)
            nxt = int(self.net.udp_proxy_pipeline_batch(b0 + 1, b0, self.split_layer, mb_buf, cnt, dim, self.dtype_code))
            if nxt == 0xFFFFFFFF: raise RuntimeError("Timeout UDP Pipeline prefill")
        self.base.prefill_pct = 100
        pos = len(toks)
        for _ in range(max_tokens):
            if nxt in (TOK_ENDOFTEXT, TOK_IM_END) or pos >= self.base.max_ctx - 1:
                break
            ped = self.base.decode_token(nxt)
            saida.append(ped)
            if on_token:
                on_token(ped)
            self.base.lib.llm_forward(nxt, pos, 0)
            nxt = int(self.net.udp_proxy_pipeline(pos + 1, pos, self.split_layer, buf_x, dim, self.dtype_code))
            pos += 1
        self.base.lib.llm_set_n_layers(info["n_layers"])
        return "".join(saida)

    def _run_multi_batch(self, batch: list[dict]):
        """Executa N=2..12 clientes simultaneos em lockstep (Multi-Prompt Batch)."""
        N = len(batch)
        m_bytes = str(self.base.model_path).encode("utf-8")
        print(f"\n[MULTI-BATCH] Processando {N} clientes simultaneamente (modo={self.mode})...", flush=True)

        seqs = []
        for req in batch:
            toks = self.base.encode_chatml(req["prompt"])
            if len(toks) > 480:
                toks = toks[-480:]
            seqs.append({
                "req": req,
                "prompt_toks": toks,
                "pos": 0,
                "cur_tok": toks[0],
                "out": [],
                "finished": False,
            })

        toks_arr = (ctypes.c_uint32 * N)()
        poss_arr = (ctypes.c_uint32 * N)()
        next_arr = (ctypes.c_uint32 * N)()

        t0 = time.perf_counter()
        tot_gen = 0
        while any(not s["finished"] for s in seqs):
            for i, s in enumerate(seqs):
                if s["finished"]:
                    toks_arr[i] = TOK_IM_END
                    poss_arr[i] = max(0, s["pos"] - 1)
                else:
                    toks_arr[i] = s["cur_tok"]
                    poss_arr[i] = s["pos"]

            rc = self.net.udp_proxy_batch_decode_step(m_bytes, toks_arr, poss_arr, N, next_arr)
            if rc != 0:
                raise RuntimeError(f"Falha udp_proxy_batch_decode_step rc={rc}")

            for i, s in enumerate(seqs):
                if s["finished"]:
                    continue
                nxt = int(next_arr[i])
                p_len = len(s["prompt_toks"])
                if s["pos"] + 1 < p_len:
                    # Ainda consumindo tokens do prompt desta sequencia
                    s["pos"] += 1
                    s["cur_tok"] = s["prompt_toks"][s["pos"]]
                else:
                    # Fase de geracao (decode) desta sequencia
                    s["pos"] += 1
                    s["cur_tok"] = nxt
                    if nxt in (TOK_ENDOFTEXT, TOK_IM_END) or len(s["out"]) >= s["req"]["max_tokens"] or s["pos"] >= 510:
                        s["finished"] = True
                    else:
                        ped = self.base.decode_token(nxt)
                        s["out"].append(ped)
                        tot_gen += 1
                        if s["req"]["on_token"]:
                            s["req"]["on_token"](ped)

        dt = time.perf_counter() - t0
        print(
            f"[MULTI-BATCH] Concluido: {N} clientes | {tot_gen} toks gerados em {dt:.2f}s"
            f" ({tot_gen / max(dt, 1e-6):.2f} tok/s agregados)",
            flush=True,
        )
        for s in seqs:
            s["req"]["result"] = "".join(s["out"])
            s["req"]["done"].set()

    def _scheduler_loop(self):
        while not self._stop:
            first = self._queue.get()
            batch = [first]
            # Janela curta (20ms) para agrupar outros clientes concorrentes
            deadline = time.perf_counter() + 0.020
            while len(batch) < 12:
                rem = deadline - time.perf_counter()
                if rem <= 0:
                    break
                try:
                    nxt_item = self._queue.get(timeout=rem)
                    batch.append(nxt_item)
                except queue.Empty:
                    break

            try:
                with self.base.lock:
                    self.base.garantir_configuracao(
                        model_req=batch[0]["model_req"], ctx_req=batch[0]["ctx_req"]
                    )
                    self.configure_backend(self.base.model_path)

                    if len(batch) >= 2 and self.mode in ("standalone", "tp", "pipeline", "megatron"):
                        self._run_multi_batch(batch)
                    else:
                        for req in batch:
                            try:
                                if self.mode in ("standalone", "tp"):
                                    req["result"] = self.base.gerar_com_prefix_cache(
                                        req["prompt"],
                                        max_tokens=req["max_tokens"],
                                        temp=req["temp"],
                                        on_token=req["on_token"],
                                    )
                                else:
                                    req["result"] = self._run_single_distributed(req)
                            except Exception as e_req:
                                req["error"] = e_req
                            finally:
                                req["done"].set()
            except Exception as exc:
                for req in batch:
                    if not req["done"].is_set():
                        req["error"] = exc
                        req["done"].set()
            finally:
                with self._count_lock:
                    self._pending_count = max(0, self._pending_count - len(batch))

