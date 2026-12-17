#include <math.h>
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <immintrin.h>
#include <stdint.h>
#include "net_protocol.h"
#include <stdio.h>
#include <string.h>

#pragma comment(lib, "ws2_32.lib")

#define MAX_UDP_BUFFER  8192
static uint16_t g_max_payload = 1400;


// Funções exportadas pela llm_core.dll
typedef void*    (__stdcall *pfn_get_anchor)(void);
typedef void     (__stdcall *pfn_get_q8)(void**, void**);
typedef uint64_t (__stdcall *pfn_get_flags)(const void* W);
typedef void (__stdcall *pfn_get_q8_batch)(uint64_t*, uint64_t*, void**, void**, uint64_t*, uint64_t*);

static pfn_get_flags p_get_flags = NULL;
static pfn_get_q8_batch p_get_q8_batch = NULL;

#pragma pack(push, 1)
typedef struct {
    uint8_t  pkt_type;      // PKT_TYPE_MATMUL_REQ (0x03)
    uint32_t job_gen;
    int64_t  w_offset;      // Deslocamento com sinal a partir de CTX_EMBED_PTR
    uint64_t flags;         // (g_fp16_scales << 32) | g_wq4
    uint32_t K;
    uint32_t start_row;
    uint32_t end_row;
    uint16_t chunk_idx;
    uint16_t total_chunks;
    uint16_t chunk_bytes;
    uint16_t max_payload;
} UdpReqPacket;

typedef struct {
    uint8_t  pkt_type;      // PKT_TYPE_MATMUL_RES (0x04)
    uint32_t job_gen;
    uint16_t chunk_idx;
    uint16_t total_chunks;
    uint16_t chunk_bytes;
} UdpResPacket;
#pragma pack(pop)

#define MAX_WORKERS 8
typedef struct {
    struct sockaddr_in addr;
    WorkerCapsPacket caps;
    double rtt_us;
    double gops;
    uint64_t last_hash;
    uint32_t last_x_bytes;
    int has_cached_x;
} WorkerNode;

static SOCKET g_sock = INVALID_SOCKET;
static WorkerNode g_workers[MAX_WORKERS];
static int g_num_workers = 0;
static uint16_t g_model_n_layers = 0;
static uint8_t* g_anchor = NULL;
static uint8_t* g_xq_ptr = NULL;
static uint8_t* g_xs_ptr = NULL;
static int g_fatal_net_error = 0;
static double g_rtt_us = 2500.0, g_remote_gops = 12.0, g_link_bps = 11.5e6;
static uint8_t g_net_dtype = PIPE_DTYPE_FP16;
static uint16_t f32_to_f16_bits(float v);
static inline float f16_bits_to_f32(uint16_t h){uint32_t s=((uint32_t)(h&0x8000U))<<16,e=(h>>10)&0x1FU,m=h&0x3FFU,f;if(e==0){if(m==0)f=s;else{e=113U;while((m&0x400U)==0){m<<=1;e--;}f=s|(e<<23)|((m&0x3FFU)<<13);}}else if(e==31)f=s|0x7F800000U|(m<<13);else f=s|((e+112U)<<23)|(m<<13);float o;memcpy(&o,&f,4);return o;}

static int match_worker_idx(const struct sockaddr_in* src) {
    for (int i = 0; i < g_num_workers; i++) {
        if (g_workers[i].addr.sin_addr.s_addr == src->sin_addr.s_addr && g_workers[i].addr.sin_port == src->sin_port) return i;
    }
    return -1;
}

__declspec(dllexport) void __stdcall udp_proxy_set_n_layers(uint16_t nl) { g_model_n_layers = nl; }
__declspec(dllexport) int  __stdcall udp_proxy_get_worker_count(void) { return g_num_workers; }
__declspec(dllexport) void __stdcall udp_proxy_set_dtype(uint8_t d){g_net_dtype=(d<=PIPE_DTYPE_DELTA_Q4)?d:PIPE_DTYPE_FP16;}

__declspec(dllexport) int __stdcall udp_proxy_init(const char* remote_ip, uint16_t port, uint16_t max_payload) {
    if (max_payload <= 1500) g_max_payload = 1400;
    else if (max_payload <= MAX_UDP_BUFFER) g_max_payload = max_payload;
    else g_max_payload = 1400;

    g_fatal_net_error = 0;
    WSADATA wsa; WSAStartup(MAKEWORD(2, 2), &wsa);
    HMODULE hCore = GetModuleHandleA("llm_core.dll");
    if (!hCore) return -2;

    pfn_get_anchor p_anchor = (pfn_get_anchor)GetProcAddress(hCore, "llm_get_weights_anchor");
    pfn_get_q8     p_q8     = (pfn_get_q8)GetProcAddress(hCore, "llm_get_q8_buffers");
    p_get_flags             = (pfn_get_flags)GetProcAddress(hCore, "llm_get_matmul_flags");
    p_get_q8_batch          = (pfn_get_q8_batch)GetProcAddress(hCore, "llm_get_q8_batch");
    g_anchor = (uint8_t*)p_anchor();
    p_q8((void**)&g_xq_ptr, (void**)&g_xs_ptr);

    g_sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (g_sock == INVALID_SOCKET) return -1;
    u_long nb = 1; ioctlsocket(g_sock, FIONBIO, &nb);
    int buf_sz = 2 * 1024 * 1024;
    setsockopt(g_sock, SOL_SOCKET, SO_SNDBUF, (const char*)&buf_sz, sizeof(buf_sz));
    setsockopt(g_sock, SOL_SOCKET, SO_RCVBUF, (const char*)&buf_sz, sizeof(buf_sz));

    memset(g_workers, 0, sizeof(g_workers));
    g_num_workers = 0;
    char ip_copy[512];
    strncpy(ip_copy, remote_ip ? remote_ip : "192.168.1.8", sizeof(ip_copy) - 1);
    ip_copy[sizeof(ip_copy) - 1] = 0;
    char* tok = strtok(ip_copy, ",");
    while (tok && g_num_workers < MAX_WORKERS) {
        while (*tok == ' ') tok++;
        char* colon = strchr(tok, ':');
        uint16_t w_port = port;
        if (colon) { *colon = 0; w_port = (uint16_t)atoi(colon + 1); }
        g_workers[g_num_workers].addr.sin_family = AF_INET;
        g_workers[g_num_workers].addr.sin_port = htons(w_port);
        inet_pton(AF_INET, tok, &g_workers[g_num_workers].addr.sin_addr);
        g_workers[g_num_workers].gops = 12.0;
        g_workers[g_num_workers].rtt_us = 2500.0;
        g_num_workers++;
        tok = strtok(NULL, ",");
    }
    char drain[1500];
    while (recvfrom(g_sock, drain, sizeof(drain), 0, NULL, NULL) > 0) {}
    return (g_num_workers > 0) ? 0 : -1;
}

__declspec(dllexport) int __stdcall udp_proxy_handshake(WorkerCapsPacket* out_caps, uint32_t* out_rtt_us) {
    if (g_num_workers <= 0) return -1;
    uint8_t req = PKT_TYPE_HANDSHAKE_REQ;
    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t0);

    for (int w = 0; w < g_num_workers; w++) {
        sendto(g_sock, (const char*)&req, 1, 0, (struct sockaddr*)&g_workers[w].addr, sizeof(g_workers[w].addr));
    }

    uint32_t ok_mask = 0, full_mask = (1U << g_num_workers) - 1U;
    uint64_t spins = 0;
    WorkerCapsPacket tmp_caps;
    struct sockaddr_in from_addr;
    int from_len = sizeof(from_addr);
    while (ok_mask != full_mask) {
        int r = recvfrom(g_sock, (char*)&tmp_caps, sizeof(WorkerCapsPacket), 0, (struct sockaddr*)&from_addr, &from_len);
        if (r == sizeof(WorkerCapsPacket) && tmp_caps.pkt_type == PKT_TYPE_HANDSHAKE_RES) {
            int wi = match_worker_idx(&from_addr);
            if (wi >= 0 && !(ok_mask & (1U << wi))) {
                QueryPerformanceCounter(&t1);
                uint32_t rtt = (uint32_t)(((double)(t1.QuadPart - t0.QuadPart) * 1e6) / freq.QuadPart);
                g_workers[wi].caps = tmp_caps;
                g_workers[wi].rtt_us = (rtt > 100) ? (double)rtt : 100.0;
                if (tmp_caps.bench_gops > 0.1) g_workers[wi].gops = tmp_caps.bench_gops;
                ok_mask |= (1U << wi);
            }
        }
        _mm_pause();
        if (++spins > 20000000ULL) break;
    }
    if (ok_mask != full_mask) return -1;

    *out_caps = g_workers[0].caps;
    double sum_gops = 0.0, max_rtt = 0.0;
    uint64_t min_ram = g_workers[0].caps.ram_avail_mb;
    for (int w = 0; w < g_num_workers; w++) {
        sum_gops += g_workers[w].gops;
        if (g_workers[w].rtt_us > max_rtt) max_rtt = g_workers[w].rtt_us;
        if (g_workers[w].caps.ram_avail_mb < min_ram) min_ram = g_workers[w].caps.ram_avail_mb;
    }
    out_caps->bench_gops = sum_gops;
    out_caps->ram_avail_mb = min_ram;
    if (out_rtt_us) *out_rtt_us = (uint32_t)max_rtt;
    g_rtt_us = max_rtt;
    g_remote_gops = sum_gops;
    g_link_bps = (g_rtt_us <= 1500.0) ? 85.0e6 : 11.5e6;
    return 0;
}

static uint64_t fnv1a_64(const uint8_t* data, uint32_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0; i < len; i++) {
        h ^= (uint64_t)data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void udp_proxy_matmul_worker(
    int w_idx,
    uint32_t job_gen,
    const void* tp_W,
    float* tp_out,
    uint64_t K,
    uint32_t start_row,
    uint32_t end_row
) {
	if (g_fatal_net_error) {
        uint32_t n_rows = end_row - start_row;
        for (uint32_t i = 0; i < n_rows; i++) tp_out[start_row + i] = 0.0f;
        return;
    }
    uint32_t xq_bytes = (uint32_t)K;
    uint32_t xs_bytes = (uint32_t)(K >> 3); // (K / 32) * 4
    uint32_t total_x_bytes = xq_bytes + xs_bytes;

    uint16_t total_chunks = (uint16_t)((total_x_bytes + g_max_payload - 1) / g_max_payload);
    if (total_chunks == 0) total_chunks = 1;

    static uint8_t pkt[sizeof(UdpReqPacket) + MAX_UDP_BUFFER];
    UdpReqPacket* hdr = (UdpReqPacket*)pkt;
    hdr->pkt_type     = PKT_TYPE_MATMUL_REQ;
    hdr->job_gen      = job_gen;
    hdr->w_offset     = (int64_t)((const uint8_t*)tp_W - g_anchor);
    hdr->flags        = p_get_flags(tp_W);
    hdr->K            = (uint32_t)K;
    hdr->start_row    = start_row;
    hdr->end_row      = end_row;
    hdr->total_chunks = total_chunks;
    hdr->max_payload  = g_max_payload;
    uint64_t b_n=0, b_out_stride=0, b_xq_st=0, b_xs_st=0; void *b_xq=NULL, *b_xs=NULL;
    if (p_get_q8_batch) p_get_q8_batch(&b_n, &b_out_stride, &b_xq, &b_xs, &b_xq_st, &b_xs_st);
    uint32_t total_b = (b_n > 1 && b_n <= 128) ? (uint32_t)b_n : 1U;
    uint8_t  net_dt     = g_net_dtype;
    uint32_t nb_x       = (uint32_t)(K >> 5);
    uint32_t mask_bytes = (nb_x + 7U) >> 3;
    uint32_t n_rows_tp  = end_row - start_row;

    uint8_t out_dt = (net_dt == PIPE_DTYPE_DELTA_Q4) ? PIPE_DTYPE_Q8 : net_dt;
    uint32_t one_out_bytes = (out_dt == PIPE_DTYPE_FP16) ? (n_rows_tp * 2U)
                           : ((out_dt == PIPE_DTYPE_Q8) ? (n_rows_tp + ((n_rows_tp + 31U) >> 5) * 4U)
                           : (n_rows_tp * 4U));

    uint32_t out_f_stride = (total_b > 1) ? (uint32_t)(b_out_stride / sizeof(float)) : 0U;
    static uint8_t req_x_buf[2 * 1024 * 1024];
    uint32_t batch_n = 1U;
    static uint32_t g_b_seq = 0;

    for (uint32_t b_off = 0; b_off < total_b; b_off += 1U) {
        uint32_t cur_gen  = (total_b > 1U) ? ((job_gen << 6) ^ (++g_b_seq)) : job_gen;
        float* cur_tp_out = (total_b > 1U) ? (tp_out + b_off * out_f_stride) : tp_out;
        hdr->job_gen = cur_gen;
        hdr->flags = (hdr->flags & ~(0x3FFULL << 40))
                   | ((uint64_t)net_dt << 40)
                   | (1ULL << 48)
                   | (1ULL << 57);

        uint8_t* dst_cursor = req_x_buf;
        for (uint32_t bi = 0; bi < batch_n; bi++) {
            uint32_t slot = b_off + bi;
            const uint8_t* sxq = (total_b > 1) ? ((const uint8_t*)b_xq + slot * b_xq_st) : g_xq_ptr;
            const float*   sxs = (const float*)((total_b > 1) ? ((const uint8_t*)b_xs + slot * b_xs_st) : g_xs_ptr);
            uint8_t* mask_ptr = dst_cursor;
            memset(mask_ptr, 0, mask_bytes);
            dst_cursor += mask_bytes;

            for (uint32_t b = 0; b < nb_x; b++) {
                if (sxs[b] == 0.0f) continue;
                mask_ptr[b >> 3] |= (uint8_t)(1U << (b & 7U));
                if (net_dt == PIPE_DTYPE_DELTA_Q4) {
                    const int8_t* q8s = (const int8_t*)sxq + (b << 5);
                    float d4 = (sxs[b] * 127.0f) / 7.0f;
                    float inv4 = 7.0f / 127.0f;
                    memcpy(dst_cursor, &d4, 4);
                    uint8_t* qs = dst_cursor + 4;
                    for (uint32_t j = 0; j < 16; j++) {
                        float f0 = (float)q8s[j] * inv4;
                        float f1 = (float)q8s[j + 16] * inv4;
                        int q0 = (int)roundf(f0) + 8;
                        int q1 = (int)roundf(f1) + 8;
                        if (q0 < 1) q0 = 1; else if (q0 > 15) q0 = 15;
                        if (q1 < 1) q1 = 1; else if (q1 > 15) q1 = 15;
                        qs[j] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                    }
                    dst_cursor += 20U;
                } else {
                    memcpy(dst_cursor, &sxs[b], 4);
                    memcpy(dst_cursor + 4, sxq + (b << 5), 32);
                    dst_cursor += 36U;
                }
            }
        }
        total_x_bytes = (uint32_t)(dst_cursor - req_x_buf);
    uint64_t cur_hash = fnv1a_64(req_x_buf, total_x_bytes);
    int can_reuse_x = (g_workers[w_idx].has_cached_x && total_x_bytes == g_workers[w_idx].last_x_bytes && cur_hash == g_workers[w_idx].last_hash);
    if (can_reuse_x) {
        hdr->flags |= (1ULL << 56);
        total_chunks = 1;
    } else {
        hdr->flags &= ~(1ULL << 56);
        total_chunks = (uint16_t)((total_x_bytes + g_max_payload - 1) / g_max_payload);
        if (total_chunks == 0) total_chunks = 1;
    }
    hdr->total_chunks = total_chunks;

resend_req:
    if (hdr->flags & (1ULL << 56)) {
        hdr->chunk_idx = 0;
        hdr->chunk_bytes = 0;
        sendto(g_sock, (const char*)pkt, sizeof(UdpReqPacket), 0, (struct sockaddr*)&g_workers[w_idx].addr, sizeof(g_workers[w_idx].addr));
    } else {
        for (uint16_t c = 0; c < total_chunks; c++) {
            uint32_t off = c * g_max_payload;
            uint16_t len = (uint16_t)((total_x_bytes - off > g_max_payload) ? g_max_payload : (total_x_bytes - off));
            hdr->chunk_idx   = c;
            hdr->chunk_bytes = len;
            memcpy(pkt + sizeof(UdpReqPacket), req_x_buf + off, len);
            sendto(g_sock, (const char*)pkt, sizeof(UdpReqPacket) + len, 0, (struct sockaddr*)&g_workers[w_idx].addr, sizeof(g_workers[w_idx].addr));
            if (c + 1 < total_chunks) { SwitchToThread(); for (volatile int p = 0; p < 4000; p++) _mm_pause(); }
        }
        g_workers[w_idx].last_hash = cur_hash;
        g_workers[w_idx].last_x_bytes = total_x_bytes;
        g_workers[w_idx].has_cached_x = 1;
    }

    uint32_t out_bytes = batch_n * one_out_bytes;
    int is_topk_reduced = (end_row > 32768);
    uint16_t expected_res = is_topk_reduced ? 1 : (uint16_t)((out_bytes + g_max_payload - 1) / g_max_payload);
    static uint8_t recv_pkt[sizeof(UdpResPacket) + MAX_UDP_BUFFER];
    static uint8_t res_buf[1024 * 1024];
    uint8_t* out_dst = res_buf;
    LARGE_INTEGER freq, t_start, t_now;
    QueryPerformanceFrequency(&freq);
    double timeout_us = is_topk_reduced ? 500000.0 : (150000.0 + (double)batch_n * 45000.0);
    int retries = 0;
    const int MAX_RETRIES = 3;
    uint32_t res_mask = 0;
    uint32_t full_res_mask = (expected_res >= 32) ? 0xFFFFFFFFU : ((1U << expected_res) - 1U);
    QueryPerformanceCounter(&t_start);
    while (res_mask != full_res_mask) {
        int r = recvfrom(g_sock, (char*)recv_pkt, sizeof(recv_pkt), 0, NULL, NULL);
        if (r >= (int)sizeof(UdpResPacket)) {
            UdpResPacket* rhdr = (UdpResPacket*)recv_pkt;
            if (rhdr->pkt_type == PKT_TYPE_MATMUL_RES && rhdr->job_gen == cur_gen && rhdr->total_chunks == expected_res && rhdr->chunk_idx < 32) {
                if (is_topk_reduced) {
                    uint32_t n_rows = end_row - start_row;
                    for (uint32_t i = 0; i < n_rows; i++) cur_tp_out[start_row + i] = -1e30f;
                    typedef struct { uint32_t id; float val; } TopCand;
                    uint32_t n_cands = rhdr->chunk_bytes / sizeof(TopCand);
                    if (n_cands > 128) n_cands = 128;
                    const TopCand* cands = (const TopCand*)(recv_pkt + sizeof(UdpResPacket));
                    for (uint32_t i = 0; i < n_cands; i++) { uint32_t id = cands[i].id; if (id >= start_row && id < end_row) cur_tp_out[id] = cands[i].val; }
                } else {
                    uint32_t offset = rhdr->chunk_idx * g_max_payload;
                    if (offset + rhdr->chunk_bytes <= out_bytes) memcpy(out_dst + offset, recv_pkt + sizeof(UdpResPacket), rhdr->chunk_bytes);
                }
                res_mask |= (1U << rhdr->chunk_idx);
                QueryPerformanceCounter(&t_start);
            }
        } else {
            _mm_pause();
            QueryPerformanceCounter(&t_now);
            double elapsed_us = ((double)(t_now.QuadPart - t_start.QuadPart) * 1e6) / freq.QuadPart;
            if (elapsed_us > timeout_us) {
                retries++;
                if (retries == 1) printf(".");
                else if (retries >= 2) printf("[WARN] Retry %d (gen=%u, mask=0x%x/0x%x)\n", retries, job_gen, res_mask, full_res_mask);
                if (retries >= MAX_RETRIES) {
                    printf("\n[ERRO DE REDE] Timeout apos %d tentativas. Fallback local.\n", MAX_RETRIES);
                    g_fatal_net_error = 1;
                    uint32_t n_rows = end_row - start_row;
                    for (uint32_t i = 0; i < n_rows; i++) tp_out[start_row + i] = 0.0f;
                    return;
                }
                hdr->flags &= ~(1ULL << 56);
                total_chunks = (uint16_t)((total_x_bytes + g_max_payload - 1) / g_max_payload);
                if (total_chunks == 0) total_chunks = 1;
                hdr->total_chunks = total_chunks;
                g_workers[w_idx].has_cached_x = 0;
                res_mask = 0;
                goto resend_req;
            }
        }
    }
    if (!is_topk_reduced) {
        for (uint32_t bi = 0; bi < batch_n; bi++) {
            float* df = cur_tp_out + start_row;
			const uint8_t* rb=res_buf+bi*one_out_bytes;
			if(out_dt==PIPE_DTYPE_FP16){
				const uint16_t* s16=(const uint16_t*)rb;
				for(uint32_t q=0;q<n_rows_tp;q++) df[q]=f16_bits_to_f32(s16[q]);
			} else if(out_dt==PIPE_DTYPE_Q8){
				const int8_t* q8=(const int8_t*)rb;
				const float* qs=(const float*)(rb+n_rows_tp);
				for(uint32_t q=0;q<n_rows_tp;q++) df[q]=(float)q8[q]*qs[q>>5];
			} else {
				memcpy(df,rb,n_rows_tp*4U);
			}
		}
	}    
	}
}

__declspec(dllexport) void udp_proxy_matmul(uint32_t job_gen, const void* tp_W, float* tp_out, uint64_t K, uint32_t start_row, uint32_t end_row) {
    if (g_num_workers <= 1) {
        udp_proxy_matmul_worker(0, job_gen, tp_W, tp_out, K, start_row, end_row);
        return;
    }
    uint32_t total_rows = end_row - start_row;
    double total_gops = 0.0;
    for (int w = 0; w < g_num_workers; w++) total_gops += g_workers[w].gops;
    if (total_gops <= 0.0) total_gops = (double)g_num_workers;

    uint32_t cur_r = start_row;
    for (int w = 0; w < g_num_workers && cur_r < end_row; w++) {
        uint32_t share = (w == g_num_workers - 1) ? (end_row - cur_r) : (uint32_t)((double)total_rows * (g_workers[w].gops / total_gops) + 0.5);
        share = (share + 31U) & ~31U;
        if (share == 0 && w < g_num_workers - 1) share = 32U;
        uint32_t next_r = cur_r + share;
        if (next_r > end_row) next_r = end_row;
        if (next_r > cur_r) {
            udp_proxy_matmul_worker(w, job_gen * 16U + (uint32_t)w, tp_W, tp_out, K, cur_r, next_r);
            cur_r = next_r;
        }
    }
}

static uint16_t f32_to_f16_bits(float v) {
    uint32_t x;
    memcpy(&x, &v, 4);
    uint32_t s = (x >> 16) & 0x8000U;
    int32_t  e = (int32_t)((x >> 23) & 0xFFU) - 127 + 15;
    uint32_t m = x & 0x7FFFFFU;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7C00U);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
}

static int send_pipeline_stage(
    int w_idx,
    uint32_t seq_id,
    uint32_t pos,
    uint16_t start_layer,
    uint16_t end_layer,
    float* x_inout,
    uint16_t dim,
    uint8_t dtype,
    uint32_t* out_next_tok
) {
    uint16_t total_bytes = 0;
    static uint8_t full_body[16384];
    static uint8_t pkt[sizeof(PipelineReqPacket) + 1400];

    if (dtype == PIPE_DTYPE_FP32) {
        total_bytes = dim * 4;
        memcpy(full_body, x_inout, total_bytes);
    } else if (dtype == PIPE_DTYPE_FP16) {
        total_bytes = dim * 2;
        uint16_t* dst16 = (uint16_t*)full_body;
        for (uint16_t i = 0; i < dim; i++) dst16[i] = f32_to_f16_bits(x_inout[i]);
    } else {
        dtype = PIPE_DTYPE_Q8;
        total_bytes = dim + (dim >> 3);
        int8_t* xq = (int8_t*)full_body;
        float*  xs = (float*)(full_body + dim);
        uint32_t nb = dim >> 5;
        for (uint32_t b = 0; b < nb; b++) {
            const float* blk = x_inout + (b << 5);
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) { float v = blk[i] < 0.0f ? -blk[i] : blk[i]; if (v > amax) amax = v; }
            float d = amax / 127.0f, inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            xs[b] = d;
            int8_t* dst = xq + (b << 5);
            for (int i = 0; i < 32; i++) {
                int q = (int)(blk[i] * inv_d + (blk[i] >= 0.0f ? 0.5f : -0.5f));
                if (q > 127) q = 127; if (q < -127) q = -127;
                dst[i] = (int8_t)q;
            }
        }
    }

    const uint16_t max_chunk = 1400;
    uint16_t total_chunks = (total_bytes + max_chunk - 1) / max_chunk;
    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);
    static uint8_t rx_buf[sizeof(PipelineResPacket) + 16384];

    for (int retry = 0; retry < 3; retry++) {
        for (uint16_t c = 0; c < total_chunks; c++) {
            uint16_t offset = c * max_chunk;
            uint16_t c_bytes = (total_bytes - offset > max_chunk) ? max_chunk : (total_bytes - offset);
            PipelineReqPacket* hdr = (PipelineReqPacket*)pkt;
            hdr->pkt_type      = PKT_TYPE_PIPELINE_REQ;
            hdr->dtype         = dtype;
            hdr->seq_id        = seq_id;
            hdr->pos           = pos;
            hdr->split_layer   = start_layer;
            hdr->end_layer     = end_layer;
            hdr->dim           = dim;
            hdr->payload_bytes = c_bytes;
            hdr->chunk_idx     = c;
            hdr->total_chunks  = total_chunks;
            hdr->total_bytes   = total_bytes;
            memcpy(pkt + sizeof(PipelineReqPacket), full_body + offset, c_bytes);
            sendto(g_sock, (const char*)pkt, sizeof(PipelineReqPacket) + c_bytes, 0,
                   (struct sockaddr*)&g_workers[w_idx].addr, sizeof(g_workers[w_idx].addr));
        }

        QueryPerformanceCounter(&t0);
        while (1) {
            int r = recvfrom(g_sock, (char*)rx_buf, sizeof(rx_buf), 0, NULL, NULL);
            if (r >= (int)sizeof(PipelineResPacket)) {
                PipelineResPacket* res = (PipelineResPacket*)rx_buf;
                if (res->pkt_type == PKT_TYPE_PIPELINE_RES && res->seq_id == seq_id) {
                    if (res->has_hidden && r >= (int)(sizeof(PipelineResPacket) + dim * sizeof(float))) {
                        memcpy(x_inout, rx_buf + sizeof(PipelineResPacket), dim * sizeof(float));
                    }
                    if (out_next_tok) *out_next_tok = res->next_token;
                    return 0;
                }
            }
            _mm_pause();
            QueryPerformanceCounter(&t1);
            double dyn_to = (start_layer == 0) ? 180000000.0 : (g_workers[w_idx].rtt_us * 10.0 + 30000000.0);
            if (((double)(t1.QuadPart - t0.QuadPart) * 1e6) / freq.QuadPart > dyn_to) break;
        }
    }
    return -1;
}

__declspec(dllexport) uint32_t __stdcall udp_proxy_pipeline(
    uint32_t seq_id,
    uint32_t pos,
    uint16_t split_layer,
    const float* x_in,
    uint16_t dim,
    uint8_t dtype
) {
    if (dtype == 0xFF) dtype = g_net_dtype;
    if (g_sock == INVALID_SOCKET || dim > 4096 || g_num_workers <= 0) return 0xFFFFFFFFU;

    static float x_stage[4096];
    memcpy(x_stage, x_in, dim * sizeof(float));

    uint16_t n_layers = g_model_n_layers > 0 ? g_model_n_layers : 28;
    uint16_t rem_layers = (n_layers > split_layer) ? (n_layers - split_layer) : 0;
    if (rem_layers == 0) return 0xFFFFFFFFU;

    double total_gops = 0.0;
    for (int w = 0; w < g_num_workers; w++) total_gops += g_workers[w].gops;
    if (total_gops <= 0.0) total_gops = (double)g_num_workers;

    uint16_t cur_l = split_layer;
    uint32_t next_tok = 0xFFFFFFFFU;
    for (int w = 0; w < g_num_workers && cur_l < n_layers; w++) {
        uint16_t share = (w == g_num_workers - 1)
            ? (n_layers - cur_l)
            : (uint16_t)((double)rem_layers * (g_workers[w].gops / total_gops) + 0.5);
        if (share == 0 && w < g_num_workers - 1) share = 1;
        uint16_t next_l = cur_l + share;
        if (next_l > n_layers) next_l = n_layers;
        uint16_t end_arg = (next_l < n_layers) ? next_l : 0;

        if (send_pipeline_stage(w, seq_id * 16U + (uint32_t)w, pos, cur_l, end_arg, x_stage, dim, dtype, &next_tok) != 0) {
            return 0xFFFFFFFFU;
        }
        cur_l = next_l;
    }
    return next_tok;
}

static void send_pipeline_packets_only(int w_idx, uint32_t seq_id, uint32_t pos, uint16_t start_layer, uint16_t end_layer, const float* x_in, uint16_t dim, uint8_t dtype) {
    uint16_t total_bytes = 0;
    static uint8_t full_body[16384], pkt[sizeof(PipelineReqPacket) + 1400];
    if (dtype == PIPE_DTYPE_FP32) {
        total_bytes = dim * 4;
        memcpy(full_body, x_in, total_bytes);
    } else if (dtype == PIPE_DTYPE_FP16) {
        total_bytes = dim * 2;
        uint16_t* dst16 = (uint16_t*)full_body;
        for (uint16_t i = 0; i < dim; i++) dst16[i] = f32_to_f16_bits(x_in[i]);
    } else {
        dtype = PIPE_DTYPE_Q8;
        total_bytes = dim + (dim >> 3);
        int8_t* xq = (int8_t*)full_body; float* xs = (float*)(full_body + dim);
        uint32_t nb = dim >> 5;
        for (uint32_t b = 0; b < nb; b++) {
            const float* blk = x_in + (b << 5); float amax = 0.0f;
            for (int i = 0; i < 32; i++) { float v = blk[i] < 0.0f ? -blk[i] : blk[i]; if (v > amax) amax = v; }
            float d = amax / 127.0f, inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            xs[b] = d; int8_t* dst = xq + (b << 5);
            for (int i = 0; i < 32; i++) {
                int q = (int)(blk[i] * inv_d + (blk[i] >= 0.0f ? 0.5f : -0.5f));
                dst[i] = (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q));
            }
        }
    }
    const uint16_t max_chunk = 1400;
    uint16_t total_chunks = (total_bytes + max_chunk - 1) / max_chunk;
    for (uint16_t c = 0; c < total_chunks; c++) {
        uint16_t offset = c * max_chunk;
        uint16_t c_bytes = (total_bytes - offset > max_chunk) ? max_chunk : (total_bytes - offset);
        PipelineReqPacket* hdr = (PipelineReqPacket*)pkt;
        hdr->pkt_type = PKT_TYPE_PIPELINE_REQ; hdr->dtype = dtype; hdr->seq_id = seq_id; hdr->pos = pos;
        hdr->split_layer = start_layer; hdr->end_layer = end_layer; hdr->dim = dim;
        hdr->payload_bytes = c_bytes; hdr->chunk_idx = c; hdr->total_chunks = total_chunks; hdr->total_bytes = total_bytes;
        memcpy(pkt + sizeof(PipelineReqPacket), full_body + offset, c_bytes);
        sendto(g_sock, (const char*)pkt, sizeof(PipelineReqPacket) + c_bytes, 0, (struct sockaddr*)&g_workers[w_idx].addr, sizeof(g_workers[w_idx].addr));
    }
}

__declspec(dllexport) uint32_t __stdcall udp_proxy_pipeline_batch(uint32_t base_seq_id, uint32_t start_pos, uint16_t split_layer, const float* x_batch, uint32_t count, uint16_t dim, uint8_t dtype) {
    if (dtype == 0xFF) dtype = g_net_dtype;
    if (g_sock == INVALID_SOCKET || dim > 4096 || g_num_workers <= 0 || count == 0 || count > 16) return 0xFFFFFFFFU;

    uint16_t n_layers = g_model_n_layers > 0 ? g_model_n_layers : 28;
    uint16_t rem_layers = (n_layers > split_layer) ? (n_layers - split_layer) : 0;
    if (rem_layers == 0) return 0xFFFFFFFFU;

    static float x_mb_stage[16][4096];
    for (uint32_t i = 0; i < count; i++) memcpy(x_mb_stage[i], x_batch + (size_t)i * dim, dim * sizeof(float));

    double total_gops = 0.0;
    for (int w = 0; w < g_num_workers; w++) total_gops += g_workers[w].gops;
    if (total_gops <= 0.0) total_gops = (double)g_num_workers;

    uint16_t cur_l = split_layer;
    uint32_t last_tok = 0xFFFFFFFFU;
    static uint8_t rx_buf[sizeof(PipelineResPacket) + 16384];
    LARGE_INTEGER freq, t0, t1; QueryPerformanceFrequency(&freq);

    for (int w = 0; w < g_num_workers && cur_l < n_layers; w++) {
        uint16_t share = (w == g_num_workers - 1) ? (n_layers - cur_l) : (uint16_t)((double)rem_layers * (g_workers[w].gops / total_gops) + 0.5);
        if (share == 0 && w < g_num_workers - 1) share = 1;
        uint16_t next_l = cur_l + share; if (next_l > n_layers) next_l = n_layers;
        uint16_t end_arg = (next_l < n_layers) ? next_l : 0;

        uint32_t done_mask = 0;
        uint32_t full_mask = (1U << count) - 1U;
        for (int retry = 0; retry < 3 && done_mask != full_mask; retry++) {
            for (uint32_t i = 0; i < count; i++) {
                if (!(done_mask & (1U << i))) {
                    send_pipeline_packets_only(w, (base_seq_id + i) * 16U + (uint32_t)w, start_pos + i, cur_l, end_arg, x_mb_stage[i], dim, dtype);
                }
            }
            QueryPerformanceCounter(&t0);
            while (done_mask != full_mask) {
                int r = recvfrom(g_sock, (char*)rx_buf, sizeof(rx_buf), 0, NULL, NULL);
                if (r >= (int)sizeof(PipelineResPacket)) {
                    PipelineResPacket* res = (PipelineResPacket*)rx_buf;
                    if (res->pkt_type == PKT_TYPE_PIPELINE_RES) {
                        for (uint32_t i = 0; i < count; i++) {
                            if (res->seq_id == (base_seq_id + i) * 16U + (uint32_t)w) {
                                if (res->has_hidden && r >= (int)(sizeof(PipelineResPacket) + dim * sizeof(float))) {
                                    memcpy(x_mb_stage[i], rx_buf + sizeof(PipelineResPacket), dim * sizeof(float));
                                }
                                if (i == count - 1) last_tok = res->next_token;
                                done_mask |= (1U << i);
                                QueryPerformanceCounter(&t0);
                                break;
                            }
                        }
                    }
                }
                _mm_pause();
                QueryPerformanceCounter(&t1);
                double dyn_to = 30000000.0 + (double)count * 10000000.0;
                if (((double)(t1.QuadPart - t0.QuadPart) * 1e6) / freq.QuadPart > dyn_to) break;
            }
        }
        if (done_mask != full_mask) return 0xFFFFFFFFU;
        cur_l = next_l;
    }
    return last_tok;
}

__declspec(dllexport) int __stdcall udp_proxy_load_model(const char* model_filename) {
    if (g_sock == INVALID_SOCKET || !model_filename || g_num_workers <= 0) return -2;

    LoadModelReqPacket req = {0};
    req.pkt_type = PKT_TYPE_LOAD_REQ;
    strncpy(req.model_name, model_filename, sizeof(req.model_name) - 1);

    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);

    uint32_t ok_mask = 0;
    uint32_t full_mask = (1U << g_num_workers) - 1U;

    for (int retry = 0; retry < 3 && ok_mask != full_mask; retry++) {
        for (int w = 0; w < g_num_workers; w++) {
            if (!(ok_mask & (1U << w))) {
                sendto(g_sock, (const char*)&req, sizeof(req), 0,
                       (struct sockaddr*)&g_workers[w].addr, sizeof(g_workers[w].addr));
            }
        }
        QueryPerformanceCounter(&t0);
        LoadModelResPacket res;
        struct sockaddr_in from_addr;
        int from_len = sizeof(from_addr);
        while (ok_mask != full_mask) {
            int r = recvfrom(g_sock, (char*)&res, sizeof(res), 0, (struct sockaddr*)&from_addr, &from_len);
            if (r == sizeof(LoadModelResPacket) && res.pkt_type == PKT_TYPE_LOAD_RES) {
                int wi = match_worker_idx(&from_addr);
                if (wi >= 0 && res.status == 0) {
                    ok_mask |= (1U << wi);
                }
            }
            _mm_pause();
            QueryPerformanceCounter(&t1);
            if (((double)(t1.QuadPart - t0.QuadPart) * 1e6) / freq.QuadPart > 1500000.0) break;
        }
    }
    return (ok_mask == full_mask) ? 0 : -3;
}

static uint32_t g_meg_gen = 1;
static uint16_t g_meg_dim = 0;
static uint32_t g_meg_active_mask = 0;

__declspec(dllexport) void __stdcall udp_proxy_megatron_send(uint8_t sub_op, uint16_t layer_idx, uint32_t pos, uint16_t slice_start, uint16_t slice_count, const float* x_norm, uint16_t dim) {
    if (g_sock == INVALID_SOCKET || g_fatal_net_error || g_num_workers <= 0) return;
    uint32_t gen = ++g_meg_gen; g_meg_dim = dim; uint8_t dt = g_net_dtype;
    static uint8_t tx_buf[32768], pkt[sizeof(MegatronReqPacket) + 1500];

    uint8_t wire_dt = dt;
    uint32_t total_b = 0;
    if (dt == PIPE_DTYPE_DELTA_Q4) {
        uint32_t nb = dim >> 5;
        total_b = nb * 20U;
        for (uint32_t b = 0; b < nb; b++) {
            uint8_t* blk = tx_buf + b * 20U;
            const float* xb = x_norm + (b << 5);
            float am = 0.0f;
            for (uint32_t j = 0; j < 32; j++) {
                float v = xb[j] < 0.0f ? -xb[j] : xb[j];
                if (v > am) am = v;
            }
            float d4 = am / 7.0f;
            float inv4 = (am > 0.0f) ? (7.0f / am) : 0.0f;
            memcpy(blk, &d4, 4);
            uint8_t* qs = blk + 4;
            for (uint32_t j = 0; j < 16; j++) {
                int q0 = (int)roundf(xb[j] * inv4) + 8;
                int q1 = (int)roundf(xb[j + 16] * inv4) + 8;
                if (q0 < 1) q0 = 1; else if (q0 > 15) q0 = 15;
                if (q1 < 1) q1 = 1; else if (q1 > 15) q1 = 15;
                qs[j] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
        }
    } else if (wire_dt == PIPE_DTYPE_FP16) {
        total_b = dim * 2U;
        uint16_t* d16 = (uint16_t*)tx_buf;
        for (uint32_t i = 0; i < dim; i++) d16[i] = f32_to_f16_bits(x_norm[i]);
    } else if (wire_dt == PIPE_DTYPE_Q8) {
        uint32_t nb = (dim + 31U) >> 5;
        total_b = dim + nb * 4U;
        int8_t* q8 = (int8_t*)tx_buf;
        float* qs = (float*)(tx_buf + dim);
        for (uint32_t bb = 0; bb < nb; bb++) {
            uint32_t bs = bb << 5, cn = (dim - bs < 32U) ? (dim - bs) : 32U;
            float am = 0.0f;
            for (uint32_t j = 0; j < cn; j++) { float v = x_norm[bs + j]; if (v < 0) v = -v; if (v > am) am = v; }
            float d = am / 127.0f, iv = (am > 0) ? (127.0f / am) : 0.0f;
            qs[bb] = d;
            for (uint32_t j = 0; j < cn; j++) {
                float vl = x_norm[bs + j] * iv;
                int qv = (int)(vl + (vl >= 0 ? 0.5f : -0.5f));
                if (qv > 127) qv = 127; if (qv < -127) qv = -127;
                q8[bs + j] = (int8_t)qv;
            }
        }
    } else {
        total_b = dim * 4U;
        memcpy(tx_buf, x_norm, total_b);
    }

    double total_gops = 0.0;
    for (int w = 0; w < g_num_workers; w++) total_gops += g_workers[w].gops;
    if (total_gops <= 0.0) total_gops = (double)g_num_workers;

    uint16_t tc = (uint16_t)((total_b + 1399U) / 1400U);
    uint16_t cur_s = slice_start;
    uint16_t end_s = slice_start + slice_count;
    g_meg_active_mask = 0;

    for (int w = 0; w < g_num_workers && cur_s < end_s; w++) {
        uint16_t share = (w == g_num_workers - 1) ? (end_s - cur_s) : (uint16_t)((double)slice_count * (g_workers[w].gops / total_gops) + 0.5);
        if (sub_op == 1) {
            share = (share + 31U) & ~31U;
            if (share == 0 && w < g_num_workers - 1) share = 32U;
        } else {
            if (share == 0 && w < g_num_workers - 1) share = 1U;
        }
        if (cur_s + share > end_s) share = end_s - cur_s;
        if (share == 0) continue;

        g_meg_active_mask |= (1U << w);
        MegatronReqPacket* hdr = (MegatronReqPacket*)pkt;
        hdr->pkt_type = PKT_TYPE_MEGATRON_REQ; hdr->sub_op = sub_op; hdr->dtype = wire_dt; hdr->reserved = 0;
        hdr->job_gen = gen * 16U + (uint32_t)w; hdr->pos = pos; hdr->layer_idx = layer_idx;
        hdr->slice_start = cur_s; hdr->slice_count = share; hdr->dim = dim; hdr->total_chunks = tc;
        for (uint16_t c = 0; c < tc; c++) {
            uint32_t off = c * 1400U;
            uint16_t ln = (uint16_t)((total_b - off > 1400U) ? 1400U : (total_b - off));
            hdr->chunk_idx = c; hdr->chunk_bytes = ln;
            memcpy(pkt + sizeof(MegatronReqPacket), tx_buf + off, ln);
            sendto(g_sock, (const char*)pkt, sizeof(MegatronReqPacket) + ln, 0, (struct sockaddr*)&g_workers[w].addr, sizeof(g_workers[w].addr));
        }
        cur_s += share;
    }
}

__declspec(dllexport) int __stdcall udp_proxy_megatron_recv(float* y_local_and_out, uint16_t dim) {
    if (g_sock == INVALID_SOCKET || g_fatal_net_error) return -1;
    if (g_meg_active_mask == 0) return 0;
    uint8_t dt = (g_net_dtype == PIPE_DTYPE_DELTA_Q4) ? PIPE_DTYPE_Q8 : g_net_dtype;
    uint32_t out_b = (dt == PIPE_DTYPE_FP16) ? (dim * 2U) : ((dt == PIPE_DTYPE_Q8) ? (dim + (((dim + 31U) >> 5) * 4U)) : (dim * 4U));
    uint16_t exp_c = (uint16_t)((out_b + 1399U) / 1400U);
    uint32_t full_chunk_mask = (exp_c >= 32) ? 0xFFFFFFFFU : ((1U << exp_c) - 1U);
    uint32_t w_chunk_mask[MAX_WORKERS] = {0};
    uint32_t w_done_mask = 0;
    static uint8_t rx_buf[MAX_WORKERS][32768], pkt[sizeof(MegatronResPacket) + 1500];
    LARGE_INTEGER freq, t0, t1; QueryPerformanceFrequency(&freq); QueryPerformanceCounter(&t0);

    while (w_done_mask != g_meg_active_mask) {
        int r = recvfrom(g_sock, (char*)pkt, sizeof(pkt), 0, NULL, NULL);
        if (r >= (int)sizeof(MegatronResPacket)) {
            MegatronResPacket* rh = (MegatronResPacket*)pkt;
            if (rh->pkt_type == PKT_TYPE_MEGATRON_RES && rh->chunk_idx < 32) {
                int w = (int)(rh->job_gen - g_meg_gen * 16U);
                if (w >= 0 && w < MAX_WORKERS && (g_meg_active_mask & (1U << w))) {
                    uint32_t off = rh->chunk_idx * 1400U;
                    if (off + rh->chunk_bytes <= sizeof(rx_buf[w])) memcpy(rx_buf[w] + off, pkt + sizeof(MegatronResPacket), rh->chunk_bytes);
                    w_chunk_mask[w] |= (1U << rh->chunk_idx);
                    if (w_chunk_mask[w] == full_chunk_mask) w_done_mask |= (1U << w);
                    QueryPerformanceCounter(&t0);
                }
            }
        } else {
            _mm_pause(); QueryPerformanceCounter(&t1);
            if (((double)(t1.QuadPart - t0.QuadPart) * 1e6) / freq.QuadPart > (g_rtt_us * 12.0 + 250000.0)) return -2;
        }
    }

    for (int w = 0; w < g_num_workers; w++) {
        if (!(g_meg_active_mask & (1U << w))) continue;
        if (dt == PIPE_DTYPE_FP16) { const uint16_t* s16 = (const uint16_t*)rx_buf[w]; for (uint32_t i = 0; i < dim; i++) y_local_and_out[i] += f16_bits_to_f32(s16[i]); }
        else if (dt == PIPE_DTYPE_Q8) { const int8_t* q8 = (const int8_t*)rx_buf[w]; const float* qs = (const float*)(rx_buf[w] + dim); for (uint32_t i = 0; i < dim; i++) y_local_and_out[i] += (float)q8[i] * qs[i >> 5]; }
        else { const float* sf = (const float*)rx_buf[w]; for (uint32_t i = 0; i < dim; i++) y_local_and_out[i] += sf[i]; }
    }
    return 0;
}

static HANDLE g_meg_f=INVALID_HANDLE_VALUE, g_meg_m=NULL; static const uint8_t* g_meg_base=NULL; static char g_meg_path[260]="";
static float *g_meg_kv_k=NULL, *g_meg_kv_v=NULL; static uint32_t g_meg_kv_l=0;
static void meg_rms(float* o, const float* x, const float* w, uint32_t n, float eps){double ss=0.0; for(uint32_t i=0;i<n;i++) ss+=(double)x[i]*x[i]; float inv=1.0f/sqrtf((float)(ss/n)+eps); for(uint32_t i=0;i<n;i++) o[i]=x[i]*inv*w[i];}
static void meg_q8(const float* x, int8_t* xq, float* xs, uint32_t n){uint32_t nb=n>>5; for(uint32_t b=0;b<nb;b++){const float* xb=x+(b<<5); float am=0.0f; for(uint32_t j=0;j<32;j++){float v=xb[j]<0?-xb[j]:xb[j]; if(v>am)am=v;} float d=am/127.0f, iv=am>0?(127.0f/am):0.0f; xs[b]=d; for(uint32_t j=0;j<32;j++){float vl=xb[j]*iv; int q=(int)(vl+(vl>=0?0.5f:-0.5f)); xq[(b<<5)+j]=(int8_t)(q>127?127:(q<-127?-127:q));}}}

typedef void (__stdcall *pfn_local_slice)(const void*,const void*,const void*,float*,uint64_t,uint64_t,uint64_t,uint64_t);
typedef void (__stdcall *pfn_mt_matmul)(const void*,const float*,float*,uint64_t,uint64_t,uint64_t);
static pfn_local_slice p_local_slice = NULL;
static pfn_mt_matmul p_mt_matmul = NULL;
__declspec(dllexport) uint32_t __stdcall udp_proxy_megatron_step(const char* model_path, uint32_t tok, uint32_t pos, uint16_t kv_rem, uint16_t h_rem){
    {HMODULE hc=GetModuleHandleA("llm_core.dll"); if(hc){p_local_slice=(pfn_local_slice)GetProcAddress(hc,"llm_remote_matmul_slice"); p_mt_matmul=(pfn_mt_matmul)GetProcAddress(hc,"llm_mt_matmul");}} if(0){HMODULE hc=NULL; if(hc){p_local_slice=(pfn_local_slice)GetProcAddress(hc,"llm_remote_matmul_slice"); p_mt_matmul=(pfn_mt_matmul)GetProcAddress(hc,"llm_mt_matmul");}}
    if(!p_local_slice || !p_mt_matmul) return 0xFFFFFFFFU;
    if(_stricmp(g_meg_path,model_path)!=0 || !g_meg_base){
        if(g_meg_base) UnmapViewOfFile(g_meg_base); if(g_meg_m) CloseHandle(g_meg_m); if(g_meg_f!=INVALID_HANDLE_VALUE) CloseHandle(g_meg_f);
        g_meg_f=CreateFileA(model_path,GENERIC_READ,FILE_SHARE_READ,NULL,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,NULL);
        if(g_meg_f==INVALID_HANDLE_VALUE) return 0xFFFFFFFFU;
        g_meg_m=CreateFileMappingA(g_meg_f,NULL,PAGE_READONLY,0,0,NULL);
        g_meg_base=(const uint8_t*)MapViewOfFile(g_meg_m,FILE_MAP_READ,0,0,0);
        if(!g_meg_base) return 0xFFFFFFFFU;
        strncpy(g_meg_path,model_path,259); g_meg_kv_l=0;
    }
    const uint32_t* hu=(const uint32_t*)g_meg_base;
    uint32_t ver=hu[1], dim=hu[2], hdim=hu[3], nl=hu[4], nh=hu[5], nkvh=hu[6], hd=hu[7], vsz=hu[8], mseq=2048;
    float eps=*(const float*)&hu[10], theta=*(const float*)&hu[11]; uint32_t flg=hu[15];
    uint64_t off_emb=*(const uint64_t*)(g_meg_base+72), off_lay=*(const uint64_t*)(g_meg_base+80), lstr=*(const uint64_t*)(g_meg_base+88), off_fn=*(const uint64_t*)(g_meg_base+96);
    uint32_t wt_l=(ver>=4)?((flg&8)?((flg&32)?2:1):0):0, fp16s=(ver>=4)?((flg>>2)&1):(flg&1);
    uint64_t off_lm=((ver>=4)&&!(flg&1))?*(const uint64_t*)(g_meg_base+112):off_emb;
    uint64_t q8_lmb=(uint64_t)vsz*(dim+(dim>>4));
    uint32_t wt_e=((off_lay>off_lm)&&(off_lay-off_lm<q8_lmb))?1:0;
    uint64_t mmf=((uint64_t)fp16s<<32)|wt_l, lmf=((uint64_t)fp16s<<32)|wt_e;
    uint32_t kv_dim=nkvh*hd, q_dim=nh*hd, kv_mul=nh/nkvh;
    if(kv_rem>=nkvh) kv_rem=nkvh>1?1:0;
    uint16_t kv_loc=(uint16_t)(nkvh-kv_rem);
    if(h_rem>=hdim) h_rem=0;
    uint16_t h_loc=(uint16_t)(hdim-h_rem);
    if(!g_meg_kv_k || g_meg_kv_l!=nl){
        if(g_meg_kv_k){VirtualFree(g_meg_kv_k,0,MEM_RELEASE); VirtualFree(g_meg_kv_v,0,MEM_RELEASE);}
        size_t kvb=(size_t)nl*mseq*kv_dim*sizeof(float);
        g_meg_kv_k=(float*)VirtualAlloc(NULL,kvb,MEM_COMMIT|MEM_RESERVE,PAGE_READWRITE);
        g_meg_kv_v=(float*)VirtualAlloc(NULL,kvb,MEM_COMMIT|MEM_RESERVE,PAGE_READWRITE); g_meg_kv_l=nl;
    }
    static float x[4096], xb[8192], q[8192], k[2048], v[2048], hb[32768], att[32768], yloc[4096];
    static int8_t xq[32768]; static float xs[1024];
    uint64_t emb_str=(wt_e?((uint64_t)dim>>1):(uint64_t)dim)+((uint64_t)dim>>4);
    const uint8_t* erow=g_meg_base+off_emb+(uint64_t)tok*emb_str;
    if(wt_e){uint32_t np=dim>>6; const uint8_t* qs=erow; const uint16_t* sc=(const uint16_t*)(erow+(dim>>1)); for(uint32_t p2=0;p2<np;p2++){float d0=f16_bits_to_f32(sc[p2*2]), d1=f16_bits_to_f32(sc[p2*2+1]); for(uint32_t j=0;j<32;j++){uint8_t byte=qs[(p2<<5)+j]; x[(p2<<6)+j]=((int)(byte&0xF)-8)*d0; x[(p2<<6)+32+j]=((int)(byte>>4)-8)*d1;}}}
    else{uint32_t nb=dim>>5; const int8_t* qs=(const int8_t*)erow; const uint16_t* sc=(const uint16_t*)(erow+dim); for(uint32_t b=0;b<nb;b++){float d=f16_bits_to_f32(sc[b]); for(uint32_t j=0;j<32;j++) x[(b<<5)+j]=(float)qs[(b<<5)+j]*d;}}
    uint64_t mstr=((wt_l!=0)?((uint64_t)dim>>1):(uint64_t)dim)+((uint64_t)dim>>4), ostr=((wt_l!=0)?((uint64_t)q_dim>>1):(uint64_t)q_dim)+((uint64_t)q_dim>>4);
    for(uint32_t l=0;l<nl;l++){
        uint64_t off=off_lay+(uint64_t)l*lstr;
        const float* in_n=(const float*)(g_meg_base+off); off+=dim*4; const float* q_n=(const float*)(g_meg_base+off); off+=hd*4;
        const float* k_n=(const float*)(g_meg_base+off); off+=hd*4; const float* po_n=(const float*)(g_meg_base+off); off+=dim*4;
        off=(off+63ULL)&~63ULL; const uint8_t* wq=g_meg_base+off; off+=(uint64_t)q_dim*mstr;
        off=(off+63ULL)&~63ULL; const uint8_t* wk=g_meg_base+off; off+=(uint64_t)kv_dim*mstr;
        off=(off+63ULL)&~63ULL; const uint8_t* wv=g_meg_base+off; off+=(uint64_t)kv_dim*mstr;
        off=(off+63ULL)&~63ULL; const uint8_t* wo=g_meg_base+off; off+=(uint64_t)dim*ostr;
        off=(off+63ULL)&~63ULL; const uint8_t* wg=g_meg_base+off; off+=(uint64_t)hdim*mstr;
        off=(off+63ULL)&~63ULL; const uint8_t* wu=g_meg_base+off; off+=(uint64_t)hdim*mstr;
        off=(off+63ULL)&~63ULL; const uint8_t* wd=g_meg_base+off;
        static float x_in_norm[4096];
        meg_rms(xb,x,in_n,dim,eps);
        memcpy(x_in_norm, xb, dim * sizeof(float));
        meg_q8(xb,xq,xs,dim);
        uint32_t ql_e=(uint32_t)kv_loc*kv_mul;
        p_local_slice(wq,xq,xs,q,dim,0,ql_e*hd,mmf);
        p_local_slice(wk,xq,xs,k,dim,0,(uint32_t)kv_loc*hd,mmf);
        p_local_slice(wv,xq,xs,v,dim,0,(uint32_t)kv_loc*hd,mmf);
        for(uint32_t h=0;h<ql_e;h++) meg_rms(q+h*hd,q+h*hd,q_n,hd,eps);
        for(uint32_t h=0;h<kv_loc;h++) meg_rms(k+h*hd,k+h*hd,k_n,hd,eps);
        uint32_t half=hd>>1;
        for(uint32_t i=0;i<half;i++){float ang=(float)pos/powf(theta,(float)(2*i)/(float)hd),cs=cosf(ang),sn=sinf(ang); for(uint32_t h=0;h<ql_e;h++){float* qh=q+h*hd; float q0=qh[i],q1=qh[i+half]; qh[i]=q0*cs-q1*sn; qh[i+half]=q0*sn+q1*cs;} for(uint32_t h=0;h<kv_loc;h++){float* kh=k+h*hd; float k0=kh[i],k1=kh[i+half]; kh[i]=k0*cs-k1*sn; kh[i+half]=k0*sn+k1*cs;}}
        float* klc=g_meg_kv_k+((size_t)l*mseq+pos)*kv_dim; float* vlc=g_meg_kv_v+((size_t)l*mseq+pos)*kv_dim;
        memcpy(klc,k,(size_t)kv_loc*hd*sizeof(float)); memcpy(vlc,v,(size_t)kv_loc*hd*sizeof(float));
        memset(xb,0,q_dim*sizeof(float)); float sc_a=1.0f/sqrtf((float)hd);
        for(uint32_t h=0;h<ql_e;h++){const float* qh=q+h*hd; uint32_t kvh=h/kv_mul; float ms=-1e30f; for(uint32_t t=0;t<=pos;t++){const float* kt=g_meg_kv_k+((size_t)l*mseq+t)*kv_dim+kvh*hd; float dot=0.0f; for(uint32_t d=0;d<hd;d++) dot+=qh[d]*kt[d]; dot*=sc_a; att[t]=dot; if(dot>ms)ms=dot;} float se=0.0f; for(uint32_t t=0;t<=pos;t++){att[t]=expf(att[t]-ms); se+=att[t];} float ie=1.0f/se; float* oh=xb+h*hd; for(uint32_t t=0;t<=pos;t++){float wa=att[t]*ie; const float* vt=g_meg_kv_v+((size_t)l*mseq+t)*kv_dim+kvh*hd; for(uint32_t d=0;d<hd;d++) oh[d]+=wa*vt[d];}}
        memset(xq,0,q_dim); memset(xs,0,(q_dim>>5)*sizeof(float));
        meg_q8(xb,xq,xs,q_dim);
        p_local_slice(wo,xq,xs,yloc,q_dim,0,dim,mmf);
        if(kv_rem>0){int ok0=0; float ybak[4096]; memcpy(ybak,yloc,dim*4); for(int rt=0;rt<4;rt++){if(rt>0)memcpy(yloc,ybak,dim*4); udp_proxy_megatron_send(0,(uint16_t)l,pos,kv_loc,kv_rem,x_in_norm,(uint16_t)dim); if(udp_proxy_megatron_recv(yloc,(uint16_t)dim)==0){ok0=1;break;}} if(!ok0) return 0xFFFFFFFFU;}
        for(uint32_t i=0;i<dim;i++) x[i]+=yloc[i];
        meg_rms(xb,x,po_n,dim,eps);
        meg_q8(xb,xq,xs,dim);
        memset(hb,0,hdim*sizeof(float));
        p_local_slice(wg,xq,xs,hb,dim,0,h_loc,mmf);
        p_local_slice(wu,xq,xs,att,dim,0,h_loc,mmf);
        for(uint32_t i=0;i<h_loc;i++){float gv=hb[i]; hb[i]=(gv/(1.0f+expf(-gv)))*att[i];}
        memset(xq,0,hdim); memset(xs,0,(hdim>>5)*sizeof(float));
        meg_q8(hb,xq,xs,hdim);
        p_local_slice(wd,xq,xs,yloc,hdim,0,dim,mmf);
        if(h_rem>0){int ok1=0; float ybak[4096]; memcpy(ybak,yloc,dim*4); for(int rt=0;rt<4;rt++){if(rt>0)memcpy(yloc,ybak,dim*4); udp_proxy_megatron_send(1,(uint16_t)l,pos,h_loc,h_rem,xb,(uint16_t)dim); if(udp_proxy_megatron_recv(yloc,(uint16_t)dim)==0){ok1=1;break;}} if(!ok1) return 0xFFFFFFFFU;}
        for(uint32_t i=0;i<dim;i++) x[i]+=yloc[i];
    }
    meg_rms(xb,x,(const float*)(g_meg_base+off_fn),dim,eps);
    static float logits[262144];
    memset(logits,0,vsz*sizeof(float));
    p_mt_matmul(g_meg_base+off_lm,xb,logits,vsz,dim,lmf);
    uint32_t best=0; float bv=logits[0];
    for(uint32_t i=1;i<vsz;i++) if(logits[i]>bv){bv=logits[i]; best=i;}
    return best;
}

typedef void (__stdcall *pfn_mt_batch)(const void*,const float*,float*,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t);
static pfn_mt_batch p_mt_batch = NULL;
static float *g_bat_kv_k = NULL, *g_bat_kv_v = NULL; static uint32_t g_bat_kv_nl = 0, g_bat_kv_cap = 0;
static uint8_t g_batch_use_tp = 0;
__declspec(dllexport) void __stdcall udp_proxy_set_batch_tp(uint8_t en) { g_batch_use_tp = en; }

__declspec(dllexport) int __stdcall udp_proxy_batch_decode_step(const char* model_path, const uint32_t* toks, const uint32_t* poss, uint32_t batch_n, uint32_t* next_toks_out){
    if(batch_n==0 || batch_n>16) return -1;
    {HMODULE hc=GetModuleHandleA("llm_core.dll"); if(hc) p_mt_batch=(pfn_mt_batch)GetProcAddress(hc,"llm_mt_batch_matmul");} if(0){HMODULE hc=NULL; if(hc) p_mt_batch=(pfn_mt_batch)GetProcAddress(hc,"llm_mt_batch_matmul");}
    if(!p_mt_batch) return -2;
    if(_stricmp(g_meg_path,model_path)!=0 || !g_meg_base){
        if(g_meg_base) UnmapViewOfFile(g_meg_base); if(g_meg_m) CloseHandle(g_meg_m); if(g_meg_f!=INVALID_HANDLE_VALUE) CloseHandle(g_meg_f);
        g_meg_f=CreateFileA(model_path,GENERIC_READ,FILE_SHARE_READ,NULL,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,NULL);
        if(g_meg_f==INVALID_HANDLE_VALUE) return -3;
        g_meg_m=CreateFileMappingA(g_meg_f,NULL,PAGE_READONLY,0,0,NULL);
        g_meg_base=(const uint8_t*)MapViewOfFile(g_meg_m,FILE_MAP_READ,0,0,0);
        if(!g_meg_base) return -4;
        strncpy(g_meg_path,model_path,259); g_meg_kv_l=0; g_bat_kv_nl=0;
    }
    const uint32_t* hu=(const uint32_t*)g_meg_base;
    uint32_t ver=hu[1], dim=hu[2], hdim=hu[3], nl=hu[4], nh=hu[5], nkvh=hu[6], hd=hu[7], vsz=hu[8], mseq=512;
    float eps=*(const float*)&hu[10], theta=*(const float*)&hu[11]; uint32_t flg=hu[15];
    uint64_t off_emb=*(const uint64_t*)(g_meg_base+72), off_lay=*(const uint64_t*)(g_meg_base+80), lstr=*(const uint64_t*)(g_meg_base+88), off_fn=*(const uint64_t*)(g_meg_base+96);
    uint32_t wt_l=(ver>=4)?((flg&8)?((flg&32)?2:1):0):0, fp16s=(ver>=4)?((flg>>2)&1):(flg&1);
    uint64_t off_lm=((ver>=4)&&!(flg&1))?*(const uint64_t*)(g_meg_base+112):off_emb;
    uint64_t q8_lmb=(uint64_t)vsz*(dim+(dim>>4));
    uint32_t wt_e=((off_lay>off_lm)&&(off_lay-off_lm<q8_lmb))?1:0;
    uint64_t rbit = g_batch_use_tp ? (1ULL<<40) : 0ULL;
    uint64_t mmf=((uint64_t)fp16s<<32)|wt_l|rbit, lmf=((uint64_t)fp16s<<32)|wt_e|rbit;
    mseq=512; uint32_t kv_dim=nkvh*hd, q_dim=nh*hd, kv_mul=nh/nkvh;
    size_t seq_kv=(size_t)nl*mseq*kv_dim;
    if(!g_bat_kv_k || g_bat_kv_nl!=nl || g_bat_kv_cap<batch_n){
        if(g_bat_kv_k){VirtualFree(g_bat_kv_k,0,MEM_RELEASE); VirtualFree(g_bat_kv_v,0,MEM_RELEASE);}
        size_t tot_kv=seq_kv*(size_t)batch_n*sizeof(float);
        g_bat_kv_k=(float*)VirtualAlloc(NULL,tot_kv,MEM_COMMIT|MEM_RESERVE,PAGE_READWRITE);
        g_bat_kv_v=(float*)VirtualAlloc(NULL,tot_kv,MEM_COMMIT|MEM_RESERVE,PAGE_READWRITE);
        if(!g_bat_kv_k || !g_bat_kv_v) return -5; g_bat_kv_nl=nl; g_bat_kv_cap=batch_n;
    }
    static float x[16*4096], xb[16*4096], q[16*4096], k[16*2048], v[16*2048], qatt[16*4096], hb[16*16384], ub[16*16384], att[2048];
    static float* logits=NULL; static uint32_t logits_cap=0;
    if(!logits || logits_cap<batch_n*vsz){
        if(logits) VirtualFree(logits,0,MEM_RELEASE);
        logits=(float*)VirtualAlloc(NULL,(size_t)batch_n*vsz*sizeof(float),MEM_COMMIT|MEM_RESERVE,PAGE_READWRITE);
        logits_cap=batch_n*vsz;
    }
    uint64_t emb_str=(wt_e?((uint64_t)dim>>1):(uint64_t)dim)+((uint64_t)dim>>4);
    for(uint32_t b=0;b<batch_n;b++){
        float* xb_seq=x+(size_t)b*dim;
        const uint8_t* erow=g_meg_base+off_emb+(uint64_t)toks[b]*emb_str;
        if(wt_e){uint32_t np=dim>>6; const uint8_t* qs=erow; const uint16_t* sc=(const uint16_t*)(erow+(dim>>1)); for(uint32_t p2=0;p2<np;p2++){float d0=f16_bits_to_f32(sc[p2*2]),d1=f16_bits_to_f32(sc[p2*2+1]); for(uint32_t j=0;j<32;j++){uint8_t byte=qs[(p2<<5)+j]; xb_seq[(p2<<6)+j]=((int)(byte&0xF)-8)*d0; xb_seq[(p2<<6)+32+j]=((int)(byte>>4)-8)*d1;}}}
        else{uint32_t nb=dim>>5; const int8_t* qs=(const int8_t*)erow; const uint16_t* sc=(const uint16_t*)(erow+dim); for(uint32_t b2=0;b2<nb;b2++){float d=f16_bits_to_f32(sc[b2]); for(uint32_t j=0;j<32;j++) xb_seq[(b2<<5)+j]=(float)qs[(b2<<5)+j]*d;}}
    }
    uint64_t mstr=((wt_l!=0)?((uint64_t)dim>>1):(uint64_t)dim)+((uint64_t)dim>>4), ostr=((wt_l!=0)?((uint64_t)q_dim>>1):(uint64_t)q_dim)+((uint64_t)q_dim>>4);
    uint32_t half=hd>>1; float sc_a=1.0f/sqrtf((float)hd);
    for(uint32_t l=0;l<nl;l++){
        uint64_t off=off_lay+(uint64_t)l*lstr;
        const float* in_n=(const float*)(g_meg_base+off); off+=dim*4; const float* q_n=(const float*)(g_meg_base+off); off+=hd*4;
        const float* k_n=(const float*)(g_meg_base+off); off+=hd*4; const float* po_n=(const float*)(g_meg_base+off); off+=dim*4;
        off=(off+63ULL)&~63ULL; const uint8_t* wq=g_meg_base+off; off+=(uint64_t)q_dim*mstr;
        off=(off+63ULL)&~63ULL; const uint8_t* wk=g_meg_base+off; off+=(uint64_t)kv_dim*mstr;
        off=(off+63ULL)&~63ULL; const uint8_t* wv=g_meg_base+off; off+=(uint64_t)kv_dim*mstr;
        off=(off+63ULL)&~63ULL; const uint8_t* wo=g_meg_base+off; off+=(uint64_t)dim*ostr;
        off=(off+63ULL)&~63ULL; const uint8_t* wg=g_meg_base+off; off+=(uint64_t)hdim*mstr;
        off=(off+63ULL)&~63ULL; const uint8_t* wu=g_meg_base+off; off+=(uint64_t)hdim*mstr;
        off=(off+63ULL)&~63ULL; const uint8_t* wd=g_meg_base+off;
        for(uint32_t b=0;b<batch_n;b++) meg_rms(xb+(size_t)b*dim, x+(size_t)b*dim, in_n, dim, eps);
        p_mt_batch(wq, xb, q, q_dim, dim, q_dim, batch_n, mmf);
        p_mt_batch(wk, xb, k, kv_dim, dim, kv_dim, batch_n, mmf);
        p_mt_batch(wv, xb, v, kv_dim, dim, kv_dim, batch_n, mmf);
        for(uint32_t b=0;b<batch_n;b++){
            uint32_t pos=poss[b]; float* qb=q+(size_t)b*q_dim; float* kb=k+(size_t)b*kv_dim; float* vb=v+(size_t)b*kv_dim; float* ob=qatt+(size_t)b*q_dim;
            for(uint32_t h=0;h<nh;h++) meg_rms(qb+h*hd,qb+h*hd,q_n,hd,eps);
            for(uint32_t h=0;h<nkvh;h++) meg_rms(kb+h*hd,kb+h*hd,k_n,hd,eps);
            for(uint32_t i=0;i<half;i++){float ang=(float)pos/powf(theta,(float)(2*i)/(float)hd),cs=cosf(ang),sn=sinf(ang); for(uint32_t h=0;h<nh;h++){float* qh=qb+h*hd; float q0=qh[i],q1=qh[i+half]; qh[i]=q0*cs-q1*sn; qh[i+half]=q0*sn+q1*cs;} for(uint32_t h=0;h<nkvh;h++){float* kh=kb+h*hd; float k0=kh[i],k1=kh[i+half]; kh[i]=k0*cs-k1*sn; kh[i+half]=k0*sn+k1*cs;}}
            float* b_k=g_bat_kv_k+(size_t)b*seq_kv; float* b_v=g_bat_kv_v+(size_t)b*seq_kv;
            memcpy(b_k+((size_t)l*mseq+pos)*kv_dim, kb, (size_t)kv_dim*sizeof(float));
            memcpy(b_v+((size_t)l*mseq+pos)*kv_dim, vb, (size_t)kv_dim*sizeof(float));
            memset(ob,0,(size_t)q_dim*sizeof(float));
            for(uint32_t h=0;h<nh;h++){const float* qh=qb+h*hd; uint32_t kvh=h/kv_mul; float ms=-1e30f; for(uint32_t t=0;t<=pos;t++){const float* kt=b_k+((size_t)l*mseq+t)*kv_dim+kvh*hd; float dot=0.0f; for(uint32_t d=0;d<hd;d++) dot+=qh[d]*kt[d]; dot*=sc_a; att[t]=dot; if(dot>ms)ms=dot;} float se=0.0f; for(uint32_t t=0;t<=pos;t++){att[t]=expf(att[t]-ms); se+=att[t];} float ie=1.0f/se; float* oh=ob+h*hd; for(uint32_t t=0;t<=pos;t++){float wa=att[t]*ie; const float* vt=b_v+((size_t)l*mseq+t)*kv_dim+kvh*hd; for(uint32_t d=0;d<hd;d++) oh[d]+=wa*vt[d];}}
        }
        p_mt_batch(wo, qatt, xb, dim, q_dim, dim, batch_n, mmf);
        for(size_t i=0;i<(size_t)batch_n*dim;i++) x[i]+=xb[i];
        for(uint32_t b=0;b<batch_n;b++) meg_rms(xb+(size_t)b*dim, x+(size_t)b*dim, po_n, dim, eps);
        p_mt_batch(wg, xb, hb, hdim, dim, hdim, batch_n, mmf);
        p_mt_batch(wu, xb, ub, hdim, dim, hdim, batch_n, mmf);
        for(size_t i=0;i<(size_t)batch_n*hdim;i++){float gv=hb[i]; hb[i]=(gv/(1.0f+expf(-gv)))*ub[i];}
        p_mt_batch(wd, hb, xb, dim, hdim, dim, batch_n, mmf);
        for(size_t i=0;i<(size_t)batch_n*dim;i++) x[i]+=xb[i];
    }
    const float* fn_w=(const float*)(g_meg_base+off_fn);
    for(uint32_t b=0;b<batch_n;b++) meg_rms(xb+(size_t)b*dim, x+(size_t)b*dim, fn_w, dim, eps);
    p_mt_batch(g_meg_base+off_lm, xb, logits, vsz, dim, vsz, batch_n, lmf);
    for(uint32_t b=0;b<batch_n;b++){const float* lg=logits+(size_t)b*vsz; uint32_t best=0; float bv=lg[0]; for(uint32_t i=1;i<vsz;i++) if(lg[i]>bv){bv=lg[i]; best=i;} next_toks_out[b]=best;}
    return 0;
}
