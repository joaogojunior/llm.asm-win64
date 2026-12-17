#include <tmmintrin.h>
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cpuid.h>
#include <math.h>
#include "net_protocol.h"

#pragma comment(lib, "ws2_32.lib")

#define MAX_UDP_PAYLOAD 8192
#define MAX_WORKER_THREADS 32

#pragma pack(push, 1)
typedef struct {
    uint8_t  pkt_type;      // PKT_TYPE_MATMUL_REQ (0x03)
    uint32_t job_gen;
    int64_t  w_offset;
    uint64_t flags;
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

typedef int64_t (__stdcall *pfn_llm_init)(const char*, uint64_t, uint64_t);
typedef void*   (__stdcall *pfn_get_anchor)(void);
typedef void    (__stdcall *pfn_remote_slice)(
    const void* W, const void* xq, const void* xs, float* out,
    uint64_t K, uint64_t start_row, uint64_t end_row, uint64_t flags
);

// --- Estado compartilhado do Pool Multi-Core Remoto (alinhado em Cache Line 64B) ---
static pfn_remote_slice g_remote_slice = NULL;
static int g_num_threads = 1;

_Alignas(64) static volatile LONG g_pool_gen = 0;
static const void*    g_job_W         = NULL;
static const uint8_t* g_job_xq        = NULL;
static const uint8_t* g_job_xs        = NULL;
static float*         g_job_out       = NULL;
static uint32_t       g_job_K         = 0;
static uint32_t       g_job_start_row = 0;
static uint32_t       g_job_end_row   = 0;
static uint64_t       g_job_flags     = 0;

typedef struct {
    _Alignas(64) volatile LONG done_gen;	
    char pad[60];
} WorkerSlot;

static WorkerSlot g_slots[MAX_WORKER_THREADS];

// Calcula sub-fatia alinhada a múltiplo de 2 linhas (ideal para win64_matmul_q4_0_2row)
static inline void calc_subslice(int tid, int n_threads, uint32_t start_row, uint32_t end_row,
                                 uint32_t* sub_start, uint32_t* sub_end) {
    uint32_t total = end_row - start_row;
    uint32_t pairs = total >> 1; // divide em pares de linhas
    uint32_t p0 = (pairs * (uint32_t)tid) / (uint32_t)n_threads;
    uint32_t p1 = (pairs * (uint32_t)(tid + 1)) / (uint32_t)n_threads;

    *sub_start = start_row + (p0 << 1);
    *sub_end   = (tid == n_threads - 1) ? end_row : (start_row + (p1 << 1));
}


static inline float w_f16_f32(uint16_t h){uint32_t s=((uint32_t)(h&0x8000U))<<16,e=(h>>10)&0x1FU,m=h&0x3FFU,f;if(e==0){if(m==0)f=s;else{e=113U;while((m&0x400U)==0){m<<=1;e--;}f=s|(e<<23)|((m&0x3FFU)<<13);}}else if(e==31)f=s|0x7F800000U|(m<<13);else f=s|((e+112U)<<23)|(m<<13);float o;memcpy(&o,&f,4);return o;}

__attribute__((target("ssse3"))) static void matmul_q4k_sse2_range(const void* W, const uint8_t* xq_u, const uint8_t* xs_u, float* out, uint32_t K, uint32_t r0, uint32_t r1){
    const int8_t* xq = (const int8_t*)xq_u; const float* xs = (const float*)xs_u;
    uint32_t nsb = K >> 8; size_t rstr = ((size_t)K >> 1) + ((size_t)K >> 4), qbytes = (size_t)K >> 1;
    __m128i m0f = _mm_set1_epi8(0x0F), one16 = _mm_set1_epi16(1), one8 = _mm_set1_epi8(1);
    for(uint32_t r = r0; r < r1; r++){
        const uint8_t* row = (const uint8_t*)W + (size_t)r * rstr;
        const uint8_t* hdr = row + qbytes;
        float acc = 0.0f;
        for(uint32_t sb = 0; sb < nsb; sb++){
            const uint8_t* h = hdr + sb * 16U;
            float d = w_f16_f32(*(const uint16_t*)h), dmin = w_f16_f32(*(const uint16_t*)(h + 2));
            uint32_t hi = *(const uint32_t*)(h + 12);
            const uint8_t* qs = row + sb * 128U;
            const int8_t* xb = xq + sb * 256U;
            const float* xsb = xs + sb * 8U;
            for(uint32_t p2 = 0; p2 < 4; p2++){
                uint32_t j0 = p2 * 2U, j1 = j0 + 1U;
                uint8_t b0 = h[4 + j0], b1 = h[4 + j1];
                float sc0 = d * (float)((b0 & 0x0FU) | (((hi >> (2U * j0)) & 3U) << 4));
                float sc1 = d * (float)((b1 & 0x0FU) | (((hi >> (2U * j1)) & 3U) << 4));
                float mn0 = dmin * (float)((b0 >> 4) | (((hi >> (16U + 2U * j0)) & 3U) << 4));
                float mn1 = dmin * (float)((b1 >> 4) | (((hi >> (16U + 2U * j1)) & 3U) << 4));
                __m128i q0 = _mm_loadu_si128((const __m128i*)(qs + p2 * 32U));
                __m128i q1 = _mm_loadu_si128((const __m128i*)(qs + p2 * 32U + 16U));
                __m128i lo0 = _mm_and_si128(q0, m0f), lo1 = _mm_and_si128(q1, m0f);
                __m128i hi0 = _mm_and_si128(_mm_srli_epi16(q0, 4), m0f), hi1 = _mm_and_si128(_mm_srli_epi16(q1, 4), m0f);
                __m128i x00 = _mm_loadu_si128((const __m128i*)(xb + p2 * 64U));
                __m128i x01 = _mm_loadu_si128((const __m128i*)(xb + p2 * 64U + 16U));
                __m128i x10 = _mm_loadu_si128((const __m128i*)(xb + p2 * 64U + 32U));
                __m128i x11 = _mm_loadu_si128((const __m128i*)(xb + p2 * 64U + 48U));
                __m128i p_0 = _mm_add_epi32(_mm_madd_epi16(_mm_maddubs_epi16(lo0, x00), one16), _mm_madd_epi16(_mm_maddubs_epi16(lo1, x01), one16));
                __m128i p_1 = _mm_add_epi32(_mm_madd_epi16(_mm_maddubs_epi16(hi0, x10), one16), _mm_madd_epi16(_mm_maddubs_epi16(hi1, x11), one16));
                __m128i s_0 = _mm_add_epi32(_mm_madd_epi16(_mm_maddubs_epi16(one8, x00), one16), _mm_madd_epi16(_mm_maddubs_epi16(one8, x01), one16));
                __m128i s_1 = _mm_add_epi32(_mm_madd_epi16(_mm_maddubs_epi16(one8, x10), one16), _mm_madd_epi16(_mm_maddubs_epi16(one8, x11), one16));
                int32_t t0[4], t1[4], u0[4], u1[4];
                _mm_storeu_si128((__m128i*)t0, p_0); _mm_storeu_si128((__m128i*)t1, p_1);
                _mm_storeu_si128((__m128i*)u0, s_0); _mm_storeu_si128((__m128i*)u1, s_1);
                int32_t dot0 = t0[0]+t0[1]+t0[2]+t0[3], dot1 = t1[0]+t1[1]+t1[2]+t1[3];
                int32_t sum0 = u0[0]+u0[1]+u0[2]+u0[3], sum1 = u1[0]+u1[1]+u1[2]+u1[3];
                acc += xsb[j0] * (sc0 * (float)dot0 - mn0 * (float)sum0) + xsb[j1] * (sc1 * (float)dot1 - mn1 * (float)sum1);
            }
        }
        out[r] = acc;
    }
}


static volatile uint32_t g_job_col_s = 0, g_job_col_e = 0;
__attribute__((target("ssse3"))) static void matmul_col_ssse3(const void* W, const uint8_t* xq_u, const uint8_t* xs_u, float* out, uint32_t K, uint32_t cs, uint32_t ce, uint32_t r0, uint32_t r1, uint32_t wt){
    const int8_t* xq = (const int8_t*)xq_u; const float* xs = (const float*)xs_u;
    __m128i m0f = _mm_set1_epi8(0x0F), one16 = _mm_set1_epi16(1), one8 = _mm_set1_epi8(1);
    if (wt == 0) {
        size_t rstr = (size_t)K + ((size_t)K >> 4); uint32_t b0 = cs >> 5, b1 = ce >> 5;
        for (uint32_t r = r0; r < r1; r++) {
            const uint8_t* row = (const uint8_t*)W + (size_t)r * rstr; const uint16_t* sc = (const uint16_t*)(row + K); float acc = 0.0f;
            for (uint32_t b = b0; b < b1; b++) {
                __m128i w0 = _mm_loadu_si128((const __m128i*)(row + b*32U)), w1 = _mm_loadu_si128((const __m128i*)(row + b*32U + 16U));
                __m128i x0 = _mm_loadu_si128((const __m128i*)(xq + b*32U)), x1 = _mm_loadu_si128((const __m128i*)(xq + b*32U + 16U));
                __m128i p = _mm_add_epi32(_mm_madd_epi16(_mm_maddubs_epi16(_mm_xor_si128(w0,_mm_set1_epi8(-128)), x0), one16), _mm_madd_epi16(_mm_maddubs_epi16(_mm_xor_si128(w1,_mm_set1_epi8(-128)), x1), one16));
                __m128i u = _mm_add_epi32(_mm_madd_epi16(_mm_maddubs_epi16(one8, x0), one16), _mm_madd_epi16(_mm_maddubs_epi16(one8, x1), one16));
                int32_t tp[4], tu[4]; _mm_storeu_si128((__m128i*)tp, p); _mm_storeu_si128((__m128i*)tu, u);
                int32_t dot = (tp[0]+tp[1]+tp[2]+tp[3]) - 128*(tu[0]+tu[1]+tu[2]+tu[3]);
                acc += w_f16_f32(sc[b]) * xs[b] * (float)dot;
            }
            out[r] = acc;
        }
    } else if (wt == 1) {
        size_t rstr = ((size_t)K >> 1) + ((size_t)K >> 4); uint32_t p0 = cs >> 6, p1 = ce >> 6;
        for (uint32_t r = r0; r < r1; r++) {
            const uint8_t* row = (const uint8_t*)W + (size_t)r * rstr; const uint16_t* sc = (const uint16_t*)(row + (K >> 1)); float acc = 0.0f;
            for (uint32_t p = p0; p < p1; p++) {
                __m128i q0 = _mm_loadu_si128((const __m128i*)(row + p*32U)), q1 = _mm_loadu_si128((const __m128i*)(row + p*32U + 16U));
                __m128i lo0 = _mm_and_si128(q0, m0f), lo1 = _mm_and_si128(q1, m0f);
                __m128i hi0 = _mm_and_si128(_mm_srli_epi16(q0, 4), m0f), hi1 = _mm_and_si128(_mm_srli_epi16(q1, 4), m0f);
                __m128i x00 = _mm_loadu_si128((const __m128i*)(xq + p*64U)), x01 = _mm_loadu_si128((const __m128i*)(xq + p*64U + 16U));
                __m128i x10 = _mm_loadu_si128((const __m128i*)(xq + p*64U + 32U)), x11 = _mm_loadu_si128((const __m128i*)(xq + p*64U + 48U));
                __m128i p_0 = _mm_add_epi32(_mm_madd_epi16(_mm_maddubs_epi16(lo0, x00), one16), _mm_madd_epi16(_mm_maddubs_epi16(lo1, x01), one16));
                __m128i p_1 = _mm_add_epi32(_mm_madd_epi16(_mm_maddubs_epi16(hi0, x10), one16), _mm_madd_epi16(_mm_maddubs_epi16(hi1, x11), one16));
                __m128i s_0 = _mm_add_epi32(_mm_madd_epi16(_mm_maddubs_epi16(one8, x00), one16), _mm_madd_epi16(_mm_maddubs_epi16(one8, x01), one16));
                __m128i s_1 = _mm_add_epi32(_mm_madd_epi16(_mm_maddubs_epi16(one8, x10), one16), _mm_madd_epi16(_mm_maddubs_epi16(one8, x11), one16));
                int32_t t0[4], t1[4], u0[4], u1[4]; _mm_storeu_si128((__m128i*)t0, p_0); _mm_storeu_si128((__m128i*)t1, p_1); _mm_storeu_si128((__m128i*)u0, s_0); _mm_storeu_si128((__m128i*)u1, s_1);
                int32_t d0 = (t0[0]+t0[1]+t0[2]+t0[3]) - 8*(u0[0]+u0[1]+u0[2]+u0[3]);
                int32_t d1 = (t1[0]+t1[1]+t1[2]+t1[3]) - 8*(u1[0]+u1[1]+u1[2]+u1[3]);
                acc += w_f16_f32(sc[p*2])*xs[p*2]*(float)d0 + w_f16_f32(sc[p*2+1])*xs[p*2+1]*(float)d1;
            }
            out[r] = acc;
        }
    } else {
        size_t rstr = ((size_t)K >> 1) + ((size_t)K >> 4); uint32_t sb0 = cs >> 8, sb1 = ce >> 8;
        for (uint32_t r = r0; r < r1; r++) {
            const uint8_t* row = (const uint8_t*)W + (size_t)r * rstr; const uint8_t* hdr = row + (K >> 1); float acc = 0.0f;
            for (uint32_t sb = sb0; sb < sb1; sb++) {
                const uint8_t* h = hdr + sb * 16U; float d = w_f16_f32(*(const uint16_t*)h), dmin = w_f16_f32(*(const uint16_t*)(h+2)); uint32_t hi = *(const uint32_t*)(h+12);
                const uint8_t* qs = row + sb*128U; const int8_t* xb = xq + sb*256U; const float* xsb = xs + sb*8U;
                for (uint32_t p2 = 0; p2 < 4; p2++) {
                    uint32_t j0 = p2*2U, j1 = j0+1U; uint8_t b0 = h[4+j0], b1 = h[4+j1];
                    float sc0 = d*(float)((b0&0xFU)|(((hi>>(2U*j0))&3U)<<4)), sc1 = d*(float)((b1&0xFU)|(((hi>>(2U*j1))&3U)<<4));
                    float mn0 = dmin*(float)((b0>>4)|(((hi>>(16U+2U*j0))&3U)<<4)), mn1 = dmin*(float)((b1>>4)|(((hi>>(16U+2U*j1))&3U)<<4));
                    __m128i q0 = _mm_loadu_si128((const __m128i*)(qs+p2*32U)), q1 = _mm_loadu_si128((const __m128i*)(qs+p2*32U+16U));
                    __m128i lo0 = _mm_and_si128(q0,m0f), lo1 = _mm_and_si128(q1,m0f), hi0 = _mm_and_si128(_mm_srli_epi16(q0,4),m0f), hi1 = _mm_and_si128(_mm_srli_epi16(q1,4),m0f);
                    __m128i x00 = _mm_loadu_si128((const __m128i*)(xb+p2*64U)), x01 = _mm_loadu_si128((const __m128i*)(xb+p2*64U+16U)), x10 = _mm_loadu_si128((const __m128i*)(xb+p2*64U+32U)), x11 = _mm_loadu_si128((const __m128i*)(xb+p2*64U+48U));
                    __m128i p_0 = _mm_add_epi32(_mm_madd_epi16(_mm_maddubs_epi16(lo0,x00),one16),_mm_madd_epi16(_mm_maddubs_epi16(lo1,x01),one16));
                    __m128i p_1 = _mm_add_epi32(_mm_madd_epi16(_mm_maddubs_epi16(hi0,x10),one16),_mm_madd_epi16(_mm_maddubs_epi16(hi1,x11),one16));
                    __m128i s_0 = _mm_add_epi32(_mm_madd_epi16(_mm_maddubs_epi16(one8,x00),one16),_mm_madd_epi16(_mm_maddubs_epi16(one8,x01),one16));
                    __m128i s_1 = _mm_add_epi32(_mm_madd_epi16(_mm_maddubs_epi16(one8,x10),one16),_mm_madd_epi16(_mm_maddubs_epi16(one8,x11),one16));
                    int32_t t0[4],t1[4],u0[4],u1[4]; _mm_storeu_si128((__m128i*)t0,p_0); _mm_storeu_si128((__m128i*)t1,p_1); _mm_storeu_si128((__m128i*)u0,s_0); _mm_storeu_si128((__m128i*)u1,s_1);
                    acc += xsb[j0]*(sc0*(float)(t0[0]+t0[1]+t0[2]+t0[3]) - mn0*(float)(u0[0]+u0[1]+u0[2]+u0[3])) + xsb[j1]*(sc1*(float)(t1[0]+t1[1]+t1[2]+t1[3]) - mn1*(float)(u1[0]+u1[1]+u1[2]+u1[3]));
                }
            }
            out[r] = acc;
        }
    }
}

static inline void exec_slice_any(const void* W, const uint8_t* xq, const uint8_t* xs, float* out, uint32_t K, uint32_t r0, uint32_t r1, uint64_t flags){
    if (g_job_col_e > g_job_col_s) matmul_col_ssse3(W, xq, xs, out, K, g_job_col_s, g_job_col_e, r0, r1, (uint32_t)(flags & 0xFFULL));
    else if ((flags & 0xFFULL) == 2ULL) matmul_q4k_sse2_range(W, xq, xs, out, K, r0, r1);
    else g_remote_slice(W, xq, xs, out, K, r0, r1, flags);
}

static DWORD WINAPI remote_worker_thread(LPVOID param) {
    int tid = (int)(intptr_t)param;
    LONG my_gen = 0;

    uint32_t spins = 0;

    while (1) {
        LONG cur = g_pool_gen;
        if (cur == my_gen) {
            if (++spins > 50000) {
                WaitOnAddress((volatile void*)&g_pool_gen, &my_gen, sizeof(LONG), INFINITE);
                spins = 0;
            } else {
                _mm_pause();
            }
            continue;
        }
        spins = 0;
        my_gen = cur;

        uint32_t s_row, e_row;
        calc_subslice(tid, g_num_threads, g_job_start_row, g_job_end_row, &s_row, &e_row);

        if (e_row > s_row) {
            exec_slice_any(
                g_job_W,
                g_job_xq,
                g_job_xs,
                g_job_out,
                g_job_K,
                s_row,
                e_row,
                g_job_flags
            );
        }

        // Sinaliza conclusão para a thread principal (tid 0)
        MemoryBarrier();
        g_slots[tid].done_gen = my_gen;
    }
    return 0;
}

static void dispatch_multicore_slice(
    const void* W, const uint8_t* xq, const uint8_t* xs, float* out,
    uint32_t K, uint32_t start_row, uint32_t end_row, uint64_t flags
) {
    if (g_num_threads <= 1 || (end_row - start_row) < 16) {
        exec_slice_any(W, xq, xs, out, K, start_row, end_row, flags);
        return;
    }

    g_job_W         = W;
    g_job_xq        = xq;
    g_job_xs        = xs;
    g_job_out       = out;
    g_job_K         = K;
    g_job_start_row = start_row;
    g_job_end_row   = end_row;
    g_job_flags     = flags;

    // Acorda workers 1..N-1 simultaneamente
    LONG next_gen = g_pool_gen + 1;
    MemoryBarrier();
    g_pool_gen = next_gen;
    WakeByAddressAll((PVOID)&g_pool_gen);

    // Thread 0 executa sua própria sub-fatia
    uint32_t s0, e0;
    calc_subslice(0, g_num_threads, start_row, end_row, &s0, &e0);
    if (e0 > s0) {
        exec_slice_any(W, xq, xs, out, K, s0, e0, flags);
    }

    // Spin-wait aguardando todos os workers terminarem
    for (int t = 1; t < g_num_threads; t++) {
        while (g_slots[t].done_gen != next_gen) {
            _mm_pause();
        }
    }
}

static WorkerCapsPacket g_caps;

static void detect_hardware_and_benchmark(const void* anchor, uint8_t* x_staging, float* y_out) {
    memset(&g_caps, 0, sizeof(g_caps));
    g_caps.pkt_type = PKT_TYPE_HANDSHAKE_RES;

    // 1. Nome da CPU via CPUID (0x80000002 .. 0x80000004)
    unsigned int regs[4];
    uint32_t* brand_ptr = (uint32_t*)g_caps.cpu_brand;
    for (unsigned int i = 0; i < 3; i++) {
        __cpuid(0x80000002 + i, regs[0], regs[1], regs[2], regs[3]);
        brand_ptr[i * 4 + 0] = regs[0];
        brand_ptr[i * 4 + 1] = regs[1];
        brand_ptr[i * 4 + 2] = regs[2];
        brand_ptr[i * 4 + 3] = regs[3];
    }
    g_caps.cpu_brand[47] = '\0';

    // Verifica suporte a AVX2 (EBX bit 5 da folha 7)
    unsigned int eax, ebx, ecx, edx;
    if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
        g_caps.has_avx2 = (ebx & (1 << 5)) ? 1 : 0;
    }

    // 2. Threads suportadas e habilitadas no Windows
    g_caps.logical_threads = (uint16_t)GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    g_caps.active_threads  = (uint16_t)g_num_threads;

    // 3. Memória RAM total e disponível
    MEMORYSTATUSEX mem;
    mem.dwLength = sizeof(mem);
    if (GlobalMemoryStatusEx(&mem)) {
        g_caps.ram_total_mb = mem.ullTotalPhys / (1024ULL * 1024ULL);
        g_caps.ram_avail_mb = mem.ullAvailPhys / (1024ULL * 1024ULL);
    }

    // 4. Micro-benchmark real no kernel AVX2 (1024 linhas x 1024 cols, 50 iterações)
    memset(x_staging, 1, 1024);
    float* xs_ptr = (float*)(x_staging + 1024);
    for (int i = 0; i < 32; i++) xs_ptr[i] = 0.01f;

    // Warmup (5 iterações)
    for (int w = 0; w < 5; w++) {
        dispatch_multicore_slice(anchor, x_staging, (uint8_t*)xs_ptr, y_out, 1024, 0, 1024, 1);
    }

    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t0);

    const int ITERS = 50;
    for (int it = 0; it < ITERS; it++) {
        dispatch_multicore_slice(anchor, x_staging, (uint8_t*)xs_ptr, y_out, 1024, 0, 1024, 1);
    }

    QueryPerformanceCounter(&t1);
    double elapsed_s = (double)(t1.QuadPart - t0.QuadPart) / (double)freq.QuadPart;
    double us_per_op = (elapsed_s * 1e6) / ITERS;
    double total_ops = (double)ITERS * 1024.0 * 1024.0 * 2.0;

    g_caps.bench_us   = (uint32_t)(us_per_op + 0.5);
    g_caps.bench_gops = (total_ops / elapsed_s) / 1e9;

    printf("=== Telemetria do Worker Remoto ===\n");
    printf("CPU      : %s (AVX2=%s)\n", g_caps.cpu_brand, g_caps.has_avx2 ? "SIM" : "NAO");
    printf("Threads  : %u habilitadas / %u suportadas\n", g_caps.active_threads, g_caps.logical_threads);
    printf("Memoria  : %llu MB livres / %llu MB totais\n", g_caps.ram_avail_mb, g_caps.ram_total_mb);
    printf("Benchmark: %u us (1024x1024) | %.2f GOPS\n", g_caps.bench_us, g_caps.bench_gops);
    printf("===================================\n");
    fflush(stdout);
}

static const uint8_t* g_model_base = NULL;
static float* g_pipe_kv_k = NULL;
static float* g_pipe_kv_v = NULL;
static uint32_t g_pipe_kv_layers = 0;

static void quantize_f32_to_q8(const float* x, uint8_t* xq, float* xs, uint32_t K) {
    uint32_t nb = K >> 5;
    for (uint32_t b = 0; b < nb; b++) {
        const float* blk = x + (b << 5);
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            float v = fabsf(blk[i]);
            if (v > amax) amax = v;
        }
        float d = amax / 127.0f;
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        xs[b] = d;
        int8_t* dst = (int8_t*)(xq + (b << 5));
        for (int i = 0; i < 32; i++) {
            int q = (int)roundf(blk[i] * inv_d);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            dst[i] = (int8_t)q;
        }
    }
}

/*static void rmsnorm_f32(float* out, const float* x, const float* w, uint32_t n, float eps) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf((ss / (float)n) + eps);
    for (uint32_t i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
}*/
static void rmsnorm_f32(float* out, const float* x, const float* w, uint32_t n, float eps) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    float mean = (float)(ss / (double)n) + eps;
    float root = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(mean)));
    float inv = (root > 0.0f) ? (1.0f / root) : 0.0f;
    for (uint32_t i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
}

static uint32_t run_pipeline_stage1_range(float* x_in, uint32_t pos, uint32_t split_layer, uint32_t end_layer) {
    const uint32_t* hdr_u32 = (const uint32_t*)g_model_base;
    uint32_t dim        = hdr_u32[2];
    uint32_t hidden_dim = hdr_u32[3];
    uint32_t n_layers   = hdr_u32[4];
    uint32_t n_heads    = hdr_u32[5];
    uint32_t n_kv_heads = hdr_u32[6];
    uint32_t head_dim   = hdr_u32[7];
    uint32_t vocab_size = hdr_u32[8];
	uint32_t stop_layer = (end_layer > split_layer && end_layer < n_layers) ? end_layer : n_layers;
    uint32_t max_seq    = 2048; if (pos >= max_seq) return 0;
    float    rms_eps    = *(const float*)&hdr_u32[10];
    float    rope_theta = *(const float*)&hdr_u32[11];
    uint32_t flags      = hdr_u32[15];

    uint64_t off_embed      = *(const uint64_t*)(g_model_base + 72);
    uint64_t off_layers     = *(const uint64_t*)(g_model_base + 80);
    uint64_t layer_stride   = *(const uint64_t*)(g_model_base + 88);
    uint64_t off_final_norm = *(const uint64_t*)(g_model_base + 96);

    uint32_t rem_layers = (split_layer < n_layers) ? (n_layers - split_layer) : 0;
    uint32_t kv_dim = n_kv_heads * head_dim;
    if (!g_pipe_kv_k || g_pipe_kv_layers != rem_layers) {
        if (g_pipe_kv_k) { VirtualFree(g_pipe_kv_k, 0, MEM_RELEASE); VirtualFree(g_pipe_kv_v, 0, MEM_RELEASE); }
        size_t kv_bytes = (size_t)rem_layers * max_seq * kv_dim * sizeof(float);
        g_pipe_kv_k = (float*)VirtualAlloc(NULL, kv_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        g_pipe_kv_v = (float*)VirtualAlloc(NULL, kv_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        g_pipe_kv_layers = rem_layers;
    }

    static float x[4096], xb[4096], q[4096], k[4096], v[4096], hb[16384], att[16384];
    static uint8_t xq[16384];
    static float xs[512];
    memcpy(x, x_in, dim * sizeof(float));

    uint32_t version = ((const uint32_t*)g_model_base)[1];
    uint32_t wtype_layers  = (version >= 4) ? ((flags & 8) ? ((flags & 32) ? 2 : 1) : 0) : 0;
    uint32_t is_fp16_scale = (version >= 4) ? ((flags >> 2) & 1) : (flags & 1);
    uint64_t off_lm_head   = ((version >= 4) && !(flags & 1)) ? *(const uint64_t*)(g_model_base + 112) : off_embed;
    uint64_t q8_lm_bytes   = (uint64_t)vocab_size * (dim + (dim >> 4));
    uint32_t wtype_embed   = ((off_layers > off_lm_head) && (off_layers - off_lm_head < q8_lm_bytes)) ? 1 : 0;
    uint64_t mm_flags   = ((uint64_t)is_fp16_scale << 32) | wtype_layers;
    uint64_t mat_stride = ((wtype_layers != 0) ? (dim >> 1) : dim) + (dim >> 4);

    #define ALIGN64_U64(x) (((uint64_t)(x) + 63ULL) & ~63ULL)

    for (uint32_t l = split_layer; l < stop_layer; l++) {
        uint64_t off = off_layers + (uint64_t)l * layer_stride;
        const float* in_norm   = (const float*)(g_model_base + off); off += dim * 4;
        const float* q_norm    = (const float*)(g_model_base + off); off += head_dim * 4;
        const float* k_norm    = (const float*)(g_model_base + off); off += head_dim * 4;
        const float* post_norm = (const float*)(g_model_base + off); off += dim * 4;

        uint64_t q_dim  = (uint64_t)n_heads * head_dim;
        uint64_t kv_dim64 = (uint64_t)n_kv_heads * head_dim;
        uint64_t o_stride = ((wtype_layers != 0) ? (q_dim >> 1) : q_dim) + (q_dim >> 4);

        off = ALIGN64_U64(off);
        const uint8_t* wq = g_model_base + off; off += q_dim * mat_stride;

        off = ALIGN64_U64(off);
        const uint8_t* wk = g_model_base + off; off += kv_dim64 * mat_stride;

        off = ALIGN64_U64(off);
        const uint8_t* wv = g_model_base + off; off += kv_dim64 * mat_stride;

        off = ALIGN64_U64(off);
        const uint8_t* wo = g_model_base + off; off += (uint64_t)dim * o_stride;

        off = ALIGN64_U64(off);
        const uint8_t* wg = g_model_base + off; off += (uint64_t)hidden_dim * mat_stride;

        off = ALIGN64_U64(off);
        const uint8_t* wu = g_model_base + off; off += (uint64_t)hidden_dim * mat_stride;

        off = ALIGN64_U64(off);
        const uint8_t* wd = g_model_base + off;

        rmsnorm_f32(xb, x, in_norm, dim, rms_eps);
        quantize_f32_to_q8(xb, xq, xs, dim);

        dispatch_multicore_slice(wq, xq, (uint8_t*)xs, q, dim, 0, n_heads * head_dim, mm_flags);
        dispatch_multicore_slice(wk, xq, (uint8_t*)xs, k, dim, 0, n_kv_heads * head_dim, mm_flags);
        dispatch_multicore_slice(wv, xq, (uint8_t*)xs, v, dim, 0, n_kv_heads * head_dim, mm_flags);

        for (uint32_t h = 0; h < n_heads; h++) rmsnorm_f32(q + h * head_dim, q + h * head_dim, q_norm, head_dim, rms_eps);
        for (uint32_t h = 0; h < n_kv_heads; h++) rmsnorm_f32(k + h * head_dim, k + h * head_dim, k_norm, head_dim, rms_eps);

        uint32_t half = head_dim >> 1;
        for (uint32_t i = 0; i < half; i++) {
            float freq = 1.0f / powf(rope_theta, (float)(2 * i) / (float)head_dim);
            float ang = (float)pos * freq;
            float cs = cosf(ang), sn = sinf(ang);
            for (uint32_t h = 0; h < n_heads; h++) {
                float* qh = q + h * head_dim;
                float q0 = qh[i], q1 = qh[i + half];
                qh[i] = q0 * cs - q1 * sn;
                qh[i + half] = q0 * sn + q1 * cs;
            }
            for (uint32_t h = 0; h < n_kv_heads; h++) {
                float* kh = k + h * head_dim;
                float k0 = kh[i], k1 = kh[i + half];
                kh[i] = k0 * cs - k1 * sn;
                kh[i + half] = k0 * sn + k1 * cs;
            }
        }

        uint32_t loc_l = l - split_layer;
        float* kl_cache = g_pipe_kv_k + ((size_t)loc_l * max_seq + pos) * kv_dim;
        float* vl_cache = g_pipe_kv_v + ((size_t)loc_l * max_seq + pos) * kv_dim;
        memcpy(kl_cache, k, kv_dim * sizeof(float));
        memcpy(vl_cache, v, kv_dim * sizeof(float));

        uint32_t kv_mul = n_heads / n_kv_heads;
        float scale = 1.0f / sqrtf((float)head_dim);
        for (uint32_t h = 0; h < n_heads; h++) {
            const float* qh = q + h * head_dim;
            uint32_t kvh = h / kv_mul;
            float max_s = -1e30f;
            for (uint32_t t = 0; t <= pos; t++) {
                const float* kt = g_pipe_kv_k + ((size_t)loc_l * max_seq + t) * kv_dim + kvh * head_dim;
                float s = 0.0f;
                for (uint32_t d = 0; d < head_dim; d++) s += qh[d] * kt[d];
                s *= scale;
                att[t] = s;
                if (s > max_s) max_s = s;
            }
            float sum_e = 0.0f;
            for (uint32_t t = 0; t <= pos; t++) { att[t] = expf(att[t] - max_s); sum_e += att[t]; }
            float inv_e = 1.0f / sum_e;
            float* out_h = xb + h * head_dim;
            memset(out_h, 0, head_dim * sizeof(float));
            for (uint32_t t = 0; t <= pos; t++) {
                float w_att = att[t] * inv_e;
                const float* vt = g_pipe_kv_v + ((size_t)loc_l * max_seq + t) * kv_dim + kvh * head_dim;
                for (uint32_t d = 0; d < head_dim; d++) out_h[d] += w_att * vt[d];
            }
        }

        quantize_f32_to_q8(xb, xq, xs, n_heads * head_dim);
        dispatch_multicore_slice(wo, xq, (uint8_t*)xs, hb, n_heads * head_dim, 0, dim, mm_flags);
        for (uint32_t i = 0; i < dim; i++) x[i] += hb[i];

        rmsnorm_f32(xb, x, post_norm, dim, rms_eps);
        quantize_f32_to_q8(xb, xq, xs, dim);
        dispatch_multicore_slice(wg, xq, (uint8_t*)xs, hb, dim, 0, hidden_dim, mm_flags);
        dispatch_multicore_slice(wu, xq, (uint8_t*)xs, att, dim, 0, hidden_dim, mm_flags);
        for (uint32_t i = 0; i < hidden_dim; i++) {
            float g_val = hb[i];
            hb[i] = (g_val / (1.0f + expf(-g_val))) * att[i];
        }
        quantize_f32_to_q8(hb, xq, xs, hidden_dim);
        dispatch_multicore_slice(wd, xq, (uint8_t*)xs, xb, hidden_dim, 0, dim, mm_flags);
        for (uint32_t i = 0; i < dim; i++) x[i] += xb[i];
        if (stop_layer < n_layers) { memcpy(x_in, x, dim * sizeof(float)); return 0; }
	}
	
    rmsnorm_f32(xb, x, (const float*)(g_model_base + off_final_norm), dim, rms_eps);
	
	quantize_f32_to_q8(xb, xq, xs, dim);

    static float* logits = NULL;
    if (!logits) logits = (float*)VirtualAlloc(NULL, vocab_size * sizeof(float), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    uint64_t lm_flags = ((uint64_t)is_fp16_scale << 32) | wtype_embed;
	dispatch_multicore_slice(g_model_base + off_lm_head, xq, (uint8_t*)xs, logits, dim, 0, vocab_size, lm_flags);

    uint32_t best_id = 0;
    float best_v = logits[0];
    for (uint32_t i = 1; i < vocab_size; i++) {
        if (logits[i] > best_v) { best_v = logits[i]; best_id = i; }
    }

    return best_id;
}

static void run_megatron_block(uint8_t sub_op, uint16_t l, uint32_t pos, uint16_t s_start, uint16_t s_count, const float* x_norm, float* y_dim) {
    if (!g_model_base) { memset(y_dim, 0, 4096 * sizeof(float)); return; }
    const uint32_t* hdr_u32 = (const uint32_t*)g_model_base;
    uint32_t version = hdr_u32[1], dim = hdr_u32[2], hidden_dim = hdr_u32[3], n_layers = hdr_u32[4], n_heads = hdr_u32[5], n_kv_heads = hdr_u32[6], head_dim = hdr_u32[7], max_seq = 2048; if (pos >= max_seq) return;
    float rms_eps = *(const float*)&hdr_u32[10], rope_theta = *(const float*)&hdr_u32[11];
    uint32_t flags = hdr_u32[15];
    uint64_t off_layers = *(const uint64_t*)(g_model_base + 80), l_stride = *(const uint64_t*)(g_model_base + 88);
    uint32_t wtype_layers = (version >= 4) ? ((flags & 8) ? ((flags & 32) ? 2 : 1) : 0) : 0;
    uint32_t is_fp16_scale = (version >= 4) ? ((flags >> 2) & 1) : (flags & 1);
    uint64_t kv_dim = (uint64_t)n_kv_heads * head_dim;
    if (!g_pipe_kv_k || g_pipe_kv_layers != n_layers) {
        if (g_pipe_kv_k) { VirtualFree(g_pipe_kv_k, 0, MEM_RELEASE); VirtualFree(g_pipe_kv_v, 0, MEM_RELEASE); }
        size_t kv_bytes = (size_t)n_layers * max_seq * kv_dim * sizeof(float);
        g_pipe_kv_k = (float*)VirtualAlloc(NULL, kv_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        g_pipe_kv_v = (float*)VirtualAlloc(NULL, kv_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        g_pipe_kv_layers = n_layers;
    }
    static float q[8192], k[2048], v[2048], xb[8192], hb[32768], att[32768];
    static int8_t xq[32768]; static float xs[1024];
    uint64_t mm_flags = ((uint64_t)is_fp16_scale << 32) | wtype_layers;
    uint64_t off = off_layers + (uint64_t)l * l_stride;
    const float* q_norm = (const float*)(g_model_base + off + dim * 4);
    const float* k_norm = (const float*)(g_model_base + off + dim * 4 + head_dim * 4);
    off += 2 * dim * 4 + 2 * head_dim * 4;
    uint64_t mat_stride = ((wtype_layers != 0) ? ((uint64_t)dim >> 1) : (uint64_t)dim) + ((uint64_t)dim >> 4);
    uint64_t q_dim = (uint64_t)n_heads * head_dim, kv_dim64 = (uint64_t)n_kv_heads * head_dim;
    uint64_t o_stride = ((wtype_layers != 0) ? (q_dim >> 1) : q_dim) + (q_dim >> 4);
    off = ALIGN64_U64(off); const uint8_t* wq = g_model_base + off; off += q_dim * mat_stride;
    off = ALIGN64_U64(off); const uint8_t* wk = g_model_base + off; off += kv_dim64 * mat_stride;
    off = ALIGN64_U64(off); const uint8_t* wv = g_model_base + off; off += kv_dim64 * mat_stride;
    off = ALIGN64_U64(off); const uint8_t* wo = g_model_base + off; off += (uint64_t)dim * o_stride;
    off = ALIGN64_U64(off); const uint8_t* wg = g_model_base + off; off += (uint64_t)hidden_dim * mat_stride;
    off = ALIGN64_U64(off); const uint8_t* wu = g_model_base + off; off += (uint64_t)hidden_dim * mat_stride;
    off = ALIGN64_U64(off); const uint8_t* wd = g_model_base + off;
    quantize_f32_to_q8(x_norm, xq, xs, dim);
    if (sub_op == 0) {
        uint32_t kv_mul = n_heads / n_kv_heads, q_s = s_start * kv_mul, q_e = (s_start + s_count) * kv_mul, kv_s = s_start, kv_e = s_start + s_count;
        dispatch_multicore_slice(wq, xq, (uint8_t*)xs, q, dim, q_s * head_dim, q_e * head_dim, mm_flags);
        dispatch_multicore_slice(wk, xq, (uint8_t*)xs, k, dim, kv_s * head_dim, kv_e * head_dim, mm_flags);
        dispatch_multicore_slice(wv, xq, (uint8_t*)xs, v, dim, kv_s * head_dim, kv_e * head_dim, mm_flags);
        for (uint32_t h = q_s; h < q_e; h++) rmsnorm_f32(q + h * head_dim, q + h * head_dim, q_norm, head_dim, rms_eps);
        for (uint32_t h = kv_s; h < kv_e; h++) rmsnorm_f32(k + h * head_dim, k + h * head_dim, k_norm, head_dim, rms_eps);
        uint32_t half = head_dim >> 1;
        for (uint32_t i = 0; i < half; i++) {
            float ang = (float)pos / powf(rope_theta, (float)(2 * i) / (float)head_dim), cs = cosf(ang), sn = sinf(ang);
            for (uint32_t h = q_s; h < q_e; h++) { float* qh = q + h * head_dim; float q0 = qh[i], q1 = qh[i + half]; qh[i] = q0 * cs - q1 * sn; qh[i + half] = q0 * sn + q1 * cs; }
            for (uint32_t h = kv_s; h < kv_e; h++) { float* kh = k + h * head_dim; float k0 = kh[i], k1 = kh[i + half]; kh[i] = k0 * cs - k1 * sn; kh[i + half] = k0 * sn + k1 * cs; }
        }
        float* kl_c = g_pipe_kv_k + ((size_t)l * max_seq + pos) * kv_dim;
        float* vl_c = g_pipe_kv_v + ((size_t)l * max_seq + pos) * kv_dim;
        memcpy(kl_c + kv_s * head_dim, k + kv_s * head_dim, (size_t)s_count * head_dim * sizeof(float));
        memcpy(vl_c + kv_s * head_dim, v + kv_s * head_dim, (size_t)s_count * head_dim * sizeof(float));
        memset(xb, 0, q_dim * sizeof(float));
        float scale = 1.0f / sqrtf((float)head_dim);
        for (uint32_t h = q_s; h < q_e; h++) {
            const float* qh = q + h * head_dim; uint32_t kvh = h / kv_mul; float max_s = -1e30f;
            for (uint32_t t = 0; t <= pos; t++) { const float* kt = g_pipe_kv_k + ((size_t)l * max_seq + t) * kv_dim + kvh * head_dim; float s = 0.0f; for (uint32_t d = 0; d < head_dim; d++) s += qh[d] * kt[d]; s *= scale; att[t] = s; if (s > max_s) max_s = s; }
            float sum_e = 0.0f; for (uint32_t t = 0; t <= pos; t++) { att[t] = expf(att[t] - max_s); sum_e += att[t]; }
            float inv_e = 1.0f / sum_e; float* oh = xb + h * head_dim;
            for (uint32_t t = 0; t <= pos; t++) { float wa = att[t] * inv_e; const float* vt = g_pipe_kv_v + ((size_t)l * max_seq + t) * kv_dim + kvh * head_dim; for (uint32_t d = 0; d < head_dim; d++) oh[d] += wa * vt[d]; }
        }
        uint32_t qc_s = q_s * head_dim, qc_e = q_e * head_dim;
        memset(xq, 0, q_dim);
        memset(xs, 0, (q_dim >> 5) * sizeof(float));
        quantize_f32_to_q8(xb + qc_s, (int8_t*)xq + qc_s, xs + (qc_s >> 5), qc_e - qc_s);
        g_job_col_s = qc_s; g_job_col_e = qc_e;
        dispatch_multicore_slice(wo, xq, (uint8_t*)xs, y_dim, (uint32_t)q_dim, 0, dim, mm_flags);
        g_job_col_s = 0; g_job_col_e = 0;
    } else {
        uint32_t h_s = s_start, h_e = s_start + s_count;
        memset(hb, 0, hidden_dim * sizeof(float));
        dispatch_multicore_slice(wg, xq, (uint8_t*)xs, hb, dim, h_s, h_e, mm_flags);
        dispatch_multicore_slice(wu, xq, (uint8_t*)xs, att, dim, h_s, h_e, mm_flags);
        for (uint32_t i = h_s; i < h_e; i++) { float gv = hb[i]; hb[i] = (gv / (1.0f + expf(-gv))) * att[i]; }
        memset(xq, 0, hidden_dim);
        memset(xs, 0, (hidden_dim >> 5) * sizeof(float));
        quantize_f32_to_q8(hb + h_s, (int8_t*)xq + h_s, xs + (h_s >> 5), h_e - h_s);
        g_job_col_s = h_s; g_job_col_e = h_e;
        dispatch_multicore_slice(wd, xq, (uint8_t*)xs, y_dim, hidden_dim, 0, dim, mm_flags);
        g_job_col_s = 0; g_job_col_e = 0;
    }
}

int main(int argc, char** argv) {
    const char* model_path = (argc > 1) ? argv[1] : "models/qwen3-0.6b-q4_0.asmbin";

    SYSTEM_INFO sysinfo;
    GetSystemInfo(&sysinfo);
    g_num_threads = (argc > 2) ? atoi(argv[2]) : (int)sysinfo.dwNumberOfProcessors;
    if (g_num_threads < 1) g_num_threads = 1;
    if (g_num_threads > MAX_WORKER_THREADS) g_num_threads = MAX_WORKER_THREADS;

    HMODULE hDll = LoadLibraryA("llm_core.dll");
    pfn_llm_init   llm_init   = (pfn_llm_init)GetProcAddress(hDll, "llm_init");
    pfn_get_anchor get_anchor = (pfn_get_anchor)GetProcAddress(hDll, "llm_get_weights_anchor");
    g_remote_slice            = (pfn_remote_slice)GetProcAddress(hDll, "llm_remote_matmul_slice");

    HANDLE hFile = CreateFileA(model_path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    HANDLE hMap = NULL;
    uint8_t* anchor = NULL;

    if (hFile != INVALID_HANDLE_VALUE) {
        hMap = CreateFileMappingA(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
        uint8_t* base = (uint8_t*)MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
        if (base) {
            g_model_base = base;
            if (llm_init(model_path, 512, 1) == 0) {
                anchor = (uint8_t*)get_anchor();
            } else {
                uint64_t off_embed = *(uint64_t*)(base + 72);
                anchor = base + off_embed;
            }
        }
    }

    // Cria as threads auxiliares do pool remoto
    for (int t = 1; t < g_num_threads; t++) {
        g_slots[t].done_gen = 0;
        HANDLE hTh = CreateThread(NULL, 65536, remote_worker_thread, (LPVOID)(intptr_t)t, 0, NULL);
        if (hTh) CloseHandle(hTh);
    }

    printf("[Worker Multi-Core] Modelo=%s | Threads=%d | Porta UDP=9000\n",
           anchor ? model_path : "(aguardando via rede)", g_num_threads);
    fflush(stdout);

    uint8_t* x_staging = (uint8_t*)VirtualAlloc(NULL, 4 * 1024 * 1024, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    float*   y_out     = (float*)VirtualAlloc(NULL, 4 * 1024 * 1024, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    uint8_t* bench_ptr = anchor ? anchor : x_staging;
    detect_hardware_and_benchmark(bench_ptr, x_staging, y_out);

    WSADATA wsa;
    WSAStartup(MAKEWORD(2, 2), &wsa);
    SOCKET sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);

    u_long nb = 1;
    ioctlsocket(sock, FIONBIO, &nb);

    int buf_sz = 2 * 1024 * 1024;
    setsockopt(sock, SOL_SOCKET, SO_RCVBUF, (const char*)&buf_sz, sizeof(buf_sz));
    setsockopt(sock, SOL_SOCKET, SO_SNDBUF, (const char*)&buf_sz, sizeof(buf_sz));

    struct sockaddr_in srv = {0};
    srv.sin_family = AF_INET;
    srv.sin_addr.s_addr = INADDR_ANY;
    srv.sin_port = htons(9000);
    bind(sock, (struct sockaddr*)&srv, sizeof(srv));

    SetPriorityClass(GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS);

    static uint8_t recv_pkt[sizeof(UdpReqPacket) + 8192];
    static uint8_t send_pkt[sizeof(UdpResPacket) + MAX_UDP_PAYLOAD];
    struct sockaddr_in client_addr;
    int addr_len = sizeof(client_addr);

    uint32_t cur_gen = 0;
    uint32_t chunk_mask = 0;
    uint32_t idle_spins = 0;

    while (1) {
        int r = recvfrom(sock, (char*)recv_pkt, sizeof(recv_pkt), 0, (struct sockaddr*)&client_addr, &addr_len);
        if (r <= 0) {
            if (++idle_spins > 5000000) {
                fd_set rfds;
                FD_ZERO(&rfds);
                FD_SET(sock, &rfds);
                select(0, &rfds, NULL, NULL, NULL); // Dorme no kernel (0% CPU) até chegar pacote
                idle_spins = 0;
            } else {
                _mm_pause();
            }
            continue;
        }
        idle_spins = 0;

        if (r == 1 && recv_pkt[0] == PKT_TYPE_HANDSHAKE_REQ) {
            sendto(sock, (const char*)&g_caps, sizeof(WorkerCapsPacket), 0,
                   (struct sockaddr*)&client_addr, addr_len);
            continue;
        }
	
        if (r == sizeof(LoadModelReqPacket) && recv_pkt[0] == PKT_TYPE_LOAD_REQ) {
            LoadModelReqPacket* lreq = (LoadModelReqPacket*)recv_pkt;
            lreq->model_name[sizeof(lreq->model_name) - 1] = '\0';
            char full_path[256];
            snprintf(full_path, sizeof(full_path), "models/%s", lreq->model_name);

            LoadModelResPacket lres;
            lres.pkt_type = PKT_TYPE_LOAD_RES;
            lres.status = -1;

            HANDLE hNewFile = CreateFileA(full_path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
            if (hNewFile != INVALID_HANDLE_VALUE) {
                HANDLE hNewMap = CreateFileMappingA(hNewFile, NULL, PAGE_READONLY, 0, 0, NULL);
                uint8_t* new_base = (uint8_t*)MapViewOfFile(hNewMap, FILE_MAP_READ, 0, 0, 0);
                if (new_base) {
                    if (g_model_base) UnmapViewOfFile(g_model_base);
                    if (hMap) CloseHandle(hMap);
                    if (hFile != INVALID_HANDLE_VALUE) CloseHandle(hFile);
                    hFile = hNewFile;
                    hMap = hNewMap;
                    g_model_base = new_base;
                    uint64_t off_embed = *(uint64_t*)(new_base + 72);
                    anchor = new_base + off_embed;
                    g_pipe_kv_layers = 0; // Força realocação do KV cache remoto para o novo modelo
                    lres.status = 0;
                    printf("[Worker] Modelo trocado para: %s\n", full_path);
                    fflush(stdout);
                } else {
                    CloseHandle(hNewMap);
                    CloseHandle(hNewFile);
                }
            } else {
                printf("[Worker] Falha ao abrir: %s\n", full_path);
                fflush(stdout);
            }
            sendto(sock, (const char*)&lres, sizeof(lres), 0,
                   (struct sockaddr*)&client_addr, addr_len);
            continue;
        }
	
        if (r >= (int)sizeof(MegatronReqPacket) && recv_pkt[0] == PKT_TYPE_MEGATRON_REQ) {
            MegatronReqPacket* mreq = (MegatronReqPacket*)recv_pkt;
            static uint8_t meg_rx[32768], meg_tx[32768]; static float mx_in[4096], my_out[4096];
            static uint32_t meg_gen = 0xFFFFFFFFU, meg_mask = 0;
            if (mreq->job_gen != meg_gen) { meg_gen = mreq->job_gen; meg_mask = 0; }
            uint32_t off = (uint32_t)mreq->chunk_idx * 1400U;
            if (off + mreq->chunk_bytes <= sizeof(meg_rx)) memcpy(meg_rx + off, recv_pkt + sizeof(MegatronReqPacket), mreq->chunk_bytes);
            meg_mask |= (1U << mreq->chunk_idx);
            uint32_t fmask = (mreq->total_chunks >= 32) ? 0xFFFFFFFFU : ((1U << mreq->total_chunks) - 1U);
            if (meg_mask == fmask) {
                meg_mask = 0; uint16_t dim = mreq->dim; uint8_t dt = mreq->dtype;
                if (dt == PIPE_DTYPE_DELTA_Q4) {
                    uint32_t nb = dim >> 5;
                    for (uint32_t b = 0; b < nb; b++) {
                        const uint8_t* blk = meg_rx + b * 20U;
                        float d4; memcpy(&d4, blk, 4);
                        const uint8_t* qs = blk + 4;
                        for (uint32_t j = 0; j < 16; j++) {
                            uint8_t byte = qs[j];
                            mx_in[(b << 5) + j]      = (float)((int)(byte & 0x0F) - 8) * d4;
                            mx_in[(b << 5) + j + 16] = (float)((int)(byte >> 4)   - 8) * d4;
                        }
                    }
                } else if (dt == PIPE_DTYPE_FP16) {
                    const uint16_t* s16 = (const uint16_t*)meg_rx;
                    for (uint32_t i = 0; i < dim; i++) { uint32_t h16 = s16[i], s = (h16 & 0x8000U) << 16, e = (h16 >> 10) & 0x1FU, m = h16 & 0x3FFU, f = (e == 0) ? 0U : ((e == 31) ? (s | 0x7F800000U) : (s | ((e + 112U) << 23) | (m << 13))); memcpy(&mx_in[i], &f, 4); }
                } else if (dt == PIPE_DTYPE_Q8) {
                    const int8_t* q8 = (const int8_t*)meg_rx; const float* qs = (const float*)(meg_rx + dim);
                    for (uint32_t i = 0; i < dim; i++) mx_in[i] = (float)q8[i] * qs[i >> 5];
                } else {
                    memcpy(mx_in, meg_rx, dim * 4U);
                }
                run_megatron_block(mreq->sub_op, mreq->layer_idx, mreq->pos, mreq->slice_start, mreq->slice_count, mx_in, my_out);
                uint8_t res_dt = (dt == PIPE_DTYPE_DELTA_Q4) ? PIPE_DTYPE_Q8 : dt;
                uint32_t out_b = 0;
                if (res_dt == PIPE_DTYPE_FP16) { out_b = dim * 2U; uint16_t* d16 = (uint16_t*)meg_tx; for (uint32_t i = 0; i < dim; i++) { uint32_t f; memcpy(&f, &my_out[i], 4); uint32_t s = (f >> 16) & 0x8000U; int32_t ex = (int32_t)((f >> 23) & 0xFFU) - 112; uint32_t m = (f >> 13) & 0x3FFU; d16[i] = (uint16_t)((ex <= 0) ? s : ((ex >= 31) ? (s | 0x7C00U) : (s | ((uint32_t)ex << 10) | m))); } }
                else if (res_dt == PIPE_DTYPE_Q8) { uint32_t nb = (dim + 31U) >> 5; out_b = dim + nb * 4U; int8_t* q8 = (int8_t*)meg_tx; float* qs = (float*)(meg_tx + dim); for (uint32_t bb = 0; bb < nb; bb++) { uint32_t bs = bb << 5, cn = (dim - bs < 32U) ? (dim - bs) : 32U; float am = 0.0f; for (uint32_t j = 0; j < cn; j++) { float v = my_out[bs + j]; if (v < 0) v = -v; if (v > am) am = v; } float d = am / 127.0f, iv = (am > 0) ? (127.0f / am) : 0.0f; qs[bb] = d; for (uint32_t j = 0; j < cn; j++) { float vl = my_out[bs + j] * iv; int qv = (int)(vl + (vl >= 0 ? 0.5f : -0.5f)); if (qv > 127) qv = 127; if (qv < -127) qv = -127; q8[bs + j] = (int8_t)qv; } } }
                else { out_b = dim * 4U; memcpy(meg_tx, my_out, out_b); }
                uint16_t tc = (uint16_t)((out_b + 1399U) / 1400U);
                MegatronResPacket* mres = (MegatronResPacket*)send_pkt;
                mres->pkt_type = PKT_TYPE_MEGATRON_RES; mres->dtype = res_dt; mres->total_chunks = tc; mres->job_gen = mreq->job_gen;
                for (uint16_t c = 0; c < tc; c++) { uint32_t o2 = c * 1400U; uint16_t ln = (uint16_t)((out_b - o2 > 1400U) ? 1400U : (out_b - o2)); mres->chunk_idx = c; mres->chunk_bytes = ln; memcpy(send_pkt + sizeof(MegatronResPacket), meg_tx + o2, ln); sendto(sock, (const char*)send_pkt, sizeof(MegatronResPacket) + ln, 0, (struct sockaddr*)&client_addr, addr_len); }
            }
            continue;
        }

        if (r >= (int)sizeof(PipelineReqPacket) && recv_pkt[0] == PKT_TYPE_PIPELINE_REQ) {
            PipelineReqPacket* preq = (PipelineReqPacket*)recv_pkt;
            uint16_t dim = preq->dim;
            static uint8_t  pipe_body[16384];
            static float    p_x[4096];
            static uint32_t pipe_cur_seq = 0;
            static uint32_t pipe_chunk_mask = 0;

            if (dim <= 4096 && preq->total_chunks > 0 && preq->total_chunks <= 16 &&
                preq->chunk_idx < preq->total_chunks && preq->total_bytes <= 16384 &&
                r == (int)(sizeof(PipelineReqPacket) + preq->payload_bytes)) {

                if (preq->seq_id != pipe_cur_seq) {
                    pipe_cur_seq = preq->seq_id;
                    pipe_chunk_mask = 0;
                }
                uint32_t off = (uint32_t)preq->chunk_idx * 1400U;
                if (off + preq->payload_bytes <= 16384U) {
                    memcpy(pipe_body + off, recv_pkt + sizeof(PipelineReqPacket), preq->payload_bytes);
                    pipe_chunk_mask |= (1U << preq->chunk_idx);
                }

                uint32_t full_pipe_mask = (1U << preq->total_chunks) - 1U;
                if (pipe_chunk_mask == full_pipe_mask) {

                    int valid = 0;
                    uint16_t dim = preq->dim;
                    if (preq->dtype == PIPE_DTYPE_FP32 && preq->total_bytes == dim * 4) {
                        memcpy(p_x, pipe_body, dim * 4);
                        valid = 1;
                    } else if (preq->dtype == PIPE_DTYPE_FP16 && preq->total_bytes == dim * 2) {
                        const uint16_t* s16 = (const uint16_t*)pipe_body;
                        for (uint16_t i = 0; i < dim; i++) {
                            uint32_t h16 = s16[i], s = (h16 & 0x8000U) << 16, e = (h16 >> 10) & 0x1FU, m = h16 & 0x3FFU;
                            uint32_t f = (e == 0) ? 0U : ((e == 31) ? (s | 0x7F800000U) : (s | ((e + 112U) << 23) | (m << 13)));
                            memcpy(&p_x[i], &f, 4);
                        }
                        valid = 1;
                    } else if (preq->dtype == PIPE_DTYPE_Q8 && preq->total_bytes == dim + (dim >> 3)) {
                        const int8_t* xq = (const int8_t*)pipe_body;
                        const float*  xs = (const float*)(pipe_body + dim);
                        uint32_t nb = dim >> 5;
                        for (uint32_t b = 0; b < nb; b++) {
                            float scale = xs[b];
                            const int8_t* src = xq + (b << 5);
                            float* dst = p_x + (b << 5);
                            for (int i = 0; i < 32; i++) dst[i] = (float)src[i] * scale;
                        }
                        valid = 1;
                    }

                    if (valid) {
                        pipe_chunk_mask = 0;
                        typedef struct {
                            int ready;
                            uint32_t seq_id;
                            uint32_t pos;
                            uint16_t split_layer;
                            uint16_t end_layer;
                            uint16_t dim;
                            float x[4096];
                        } PipeSlot;
                        static PipeSlot p_ring[16];
                        static uint32_t expected_pos = 0;

                        if (preq->pos == 0) {
                            expected_pos = 0;
                            for (int s = 0; s < 16; s++) p_ring[s].ready = 0;
                        }

                        uint32_t nl_m = g_model_base ? ((const uint32_t*)g_model_base)[4] : 0;
                        uint16_t el = (preq->end_layer > 0 && preq->end_layer < nl_m) ? preq->end_layer : 0;

                        if (preq->pos >= expected_pos && (preq->pos - expected_pos) < 16U) {
                            uint32_t slot = preq->pos & 15U;
                            p_ring[slot].ready       = 1;
                            p_ring[slot].seq_id      = preq->seq_id;
                            p_ring[slot].pos         = preq->pos;
                            p_ring[slot].split_layer = preq->split_layer;
                            p_ring[slot].end_layer   = el;
                            p_ring[slot].dim         = dim;
                            memcpy(p_ring[slot].x, p_x, dim * sizeof(float));
                        }

                        while (p_ring[expected_pos & 15U].ready && p_ring[expected_pos & 15U].pos == expected_pos) {
                            PipeSlot* ps = &p_ring[expected_pos & 15U];
                            uint32_t res_tok = run_pipeline_stage1_range(ps->x, ps->pos, ps->split_layer, ps->end_layer);
                            if (ps->end_layer > 0) {
                                static uint8_t ptx[sizeof(PipelineResPacket) + 16384];
                                PipelineResPacket* pres = (PipelineResPacket*)ptx;
                                pres->pkt_type   = PKT_TYPE_PIPELINE_RES;
                                pres->has_hidden = 1;
                                pres->seq_id     = ps->seq_id;
                                pres->next_token = 0;
                                memcpy(ptx + sizeof(PipelineResPacket), ps->x, ps->dim * sizeof(float));
                                sendto(sock, (const char*)ptx, sizeof(PipelineResPacket) + ps->dim * sizeof(float), 0,
                                       (struct sockaddr*)&client_addr, addr_len);
                            } else {
                                PipelineResPacket pres;
                                pres.pkt_type   = PKT_TYPE_PIPELINE_RES;
                                pres.has_hidden = 0;
                                pres.seq_id     = ps->seq_id;
                                pres.next_token = res_tok;
                                sendto(sock, (const char*)&pres, sizeof(pres), 0,
                                       (struct sockaddr*)&client_addr, addr_len);
                            }
                            ps->ready = 0;
                            expected_pos++;
                        }
                    }
                }
            }
            continue;
        }

        if (r < (int)sizeof(UdpReqPacket) || recv_pkt[0] != PKT_TYPE_MATMUL_REQ) continue;

        UdpReqPacket* req = (UdpReqPacket*)recv_pkt;
        if (req->chunk_idx >= 512 || req->total_chunks == 0 || req->total_chunks > 512) continue;
        uint16_t w_max = (req->max_payload >= 512 && req->max_payload <= MAX_UDP_PAYLOAD) ? req->max_payload : 1400;
        if ((uint32_t)req->chunk_idx * w_max + req->chunk_bytes > 4 * 1024 * 1024) continue;
        static uint64_t rx_bits[8]; static uint16_t rx_chunk_cnt = 0;
        if (req->job_gen != cur_gen) { cur_gen = req->job_gen; memset(rx_bits, 0, sizeof(rx_bits)); rx_chunk_cnt = 0; }
        int reuse_x = ((req->flags >> 56) & 1ULL) != 0;
        if (!reuse_x) {
            uint16_t ci = req->chunk_idx; uint64_t bm = 1ULL << (ci & 63U);
            if (!(rx_bits[ci >> 6] & bm)) { memcpy(x_staging + (ci * w_max), recv_pkt + sizeof(UdpReqPacket), req->chunk_bytes); rx_bits[ci >> 6] |= bm; rx_chunk_cnt++; }
        } else {
            rx_chunk_cnt = req->total_chunks;
        }
        if (rx_chunk_cnt == req->total_chunks) {
            memset(rx_bits, 0, sizeof(rx_bits)); rx_chunk_cnt = 0;
            uint8_t net_dt   = (uint8_t)((req->flags >> 40) & 3ULL);
            uint32_t batch_n = (uint32_t)((req->flags >> 48) & 0xFFULL);
            if (batch_n == 0) batch_n = 1U;
            int zero_skip    = ((req->flags >> 57) & 1ULL) != 0;
            uint64_t clean_flags = req->flags & 0x000000FFFFFFFFFFULL;

            const void* local_W = anchor + req->w_offset;
            uint32_t nb         = req->K >> 5;
            uint32_t mask_bytes = (nb + 7U) >> 3;
            uint32_t n_rows     = req->end_row - req->start_row;

            static float  xs_f32_buf[16384];
            static int8_t xq_dec_buf[65536];
            static float  tp_pred_f32[16][65536];
            const uint8_t* src_cursor = x_staging;

            for (uint32_t bi = 0; bi < batch_n; bi++) {
                if (zero_skip) {
                    memset(xq_dec_buf, 0, req->K);
                    memset(xs_f32_buf, 0, nb * sizeof(float));
                    const uint8_t* mask_ptr = src_cursor;
                    src_cursor += mask_bytes;

                    for (uint32_t b = 0; b < nb; b++) {
                        if (!(mask_ptr[b >> 3] & (1U << (b & 7U)))) continue;
                        if (net_dt == PIPE_DTYPE_DELTA_Q4) {
                            float d4; memcpy(&d4, src_cursor, 4);
                            xs_f32_buf[b] = d4;
                            const uint8_t* qs = src_cursor + 4;
                            for (uint32_t j = 0; j < 16; j++) {
                                uint8_t byte = qs[j];
                                xq_dec_buf[(b << 5) + j]      = (int8_t)((int)(byte & 0x0F) - 8);
                                xq_dec_buf[(b << 5) + j + 16] = (int8_t)((int)(byte >> 4)   - 8);
                            }
                            src_cursor += 20U;
                        } else {
                            memcpy(&xs_f32_buf[b], src_cursor, 4);
                            memcpy(xq_dec_buf + (b << 5), src_cursor + 4, 32);
                            src_cursor += 36U;
                        }
                    }
                    dispatch_multicore_slice(local_W, xq_dec_buf, (const uint8_t*)xs_f32_buf, (y_out + bi * n_rows) - req->start_row, req->K, req->start_row, req->end_row, clean_flags);
                } else {
                    uint32_t one_xs_bytes = (net_dt == PIPE_DTYPE_FP16) ? (nb * 2U) : (nb * 4U);
                    uint32_t one_x_bytes  = req->K + one_xs_bytes;
                    const uint8_t* bx     = x_staging + bi * one_x_bytes;
                    const uint8_t* xs_in  = bx + req->K;
                    if (net_dt == PIPE_DTYPE_FP16) {
                        const uint16_t* xs16 = (const uint16_t*)xs_in;
                        for (uint32_t b = 0; b < nb; b++) {
                            uint32_t h = xs16[b], s = (h & 0x8000U) << 16, e = (h >> 10) & 0x1FU, m = h & 0x3FFU;
                            uint32_t f = (e == 0) ? 0U : ((e == 31) ? (s | 0x7F800000U) : (s | ((e + 112U) << 23) | (m << 13)));
                            memcpy(&xs_f32_buf[b], &f, 4);
                        }
                        xs_in = (const uint8_t*)xs_f32_buf;
                    }
                    dispatch_multicore_slice(local_W, bx, xs_in, (y_out + bi * n_rows) - req->start_row, req->K, req->start_row, req->end_row, clean_flags);
                }
            }
            n_rows *= batch_n;
            uint32_t out_bytes = n_rows * sizeof(float);

            UdpResPacket* rhdr = (UdpResPacket*)send_pkt;
			rhdr->pkt_type = PKT_TYPE_MATMUL_RES;
            rhdr->job_gen = cur_gen;

            if (req->end_row > 32768) {
                typedef struct { uint32_t id; float val; } TopCand;
                TopCand top[128];
                uint32_t k_cap = (n_rows < 128) ? n_rows : 128;

                for (uint32_t i = 0; i < k_cap; i++) {
                    top[i].id  = req->start_row + i;
                    top[i].val = y_out[i];
                }
                uint32_t min_idx = 0;
                for (uint32_t j = 1; j < k_cap; j++) {
                    if (top[j].val < top[min_idx].val) min_idx = j;
                }
                for (uint32_t i = k_cap; i < n_rows; i++) {
                    float v = y_out[i];
                    if (v > top[min_idx].val) {
                        top[min_idx].id  = req->start_row + i;
                        top[min_idx].val = v;
                        min_idx = 0;
                        for (uint32_t j = 1; j < k_cap; j++) {
                            if (top[j].val < top[min_idx].val) min_idx = j;
                        }
                    }
                }

                uint16_t payload_len = (uint16_t)(k_cap * sizeof(TopCand));
                rhdr->total_chunks = 1;
                rhdr->chunk_idx    = 0;
                rhdr->chunk_bytes  = payload_len;
                memcpy(send_pkt + sizeof(UdpResPacket), top, payload_len);

                sendto(sock, (const char*)send_pkt, sizeof(UdpResPacket) + payload_len, 0,
                       (struct sockaddr*)&client_addr, addr_len);
            } else {
                static uint8_t tx_buf[1024 * 1024];
                uint8_t out_dt = (net_dt == PIPE_DTYPE_DELTA_Q4) ? PIPE_DTYPE_Q8 : net_dt;
                if (out_dt == PIPE_DTYPE_FP16) {
                    out_bytes = n_rows * 2U;
                    uint16_t* d16 = (uint16_t*)tx_buf;
                    for (uint32_t q = 0; q < n_rows; q++) {
                        uint32_t f; memcpy(&f, &y_out[q], 4);
                        uint32_t s = (f >> 16) & 0x8000U; int32_t ex = (int32_t)((f >> 23) & 0xFFU) - 112; uint32_t m = (f >> 13) & 0x3FFU;
                        d16[q] = (uint16_t)((ex <= 0) ? s : ((ex >= 31) ? (s | 0x7C00U) : (s | ((uint32_t)ex << 10) | m)));
                    }
                } else if (out_dt == PIPE_DTYPE_Q8) {
                    uint32_t nb_o = (n_rows + 31U) >> 5;
                    out_bytes = n_rows + nb_o * 4U;
                    int8_t* q8 = (int8_t*)tx_buf; float* qs = (float*)(tx_buf + n_rows);
                    for (uint32_t bb = 0; bb < nb_o; bb++) {
                        uint32_t bs = bb << 5, cn = (n_rows - bs < 32U) ? (n_rows - bs) : 32U;
                        float am = 0.0f;
                        for (uint32_t j2 = 0; j2 < cn; j2++) { float v = y_out[bs + j2]; if (v < 0) v = -v; if (v > am) am = v; }
                        float d = am / 127.0f, iv = (am > 0) ? (127.0f / am) : 0.0f;
                        qs[bb] = d;
                        for (uint32_t j2 = 0; j2 < cn; j2++) {
                            float vl = y_out[bs + j2] * iv;
                            int qv = (int)(vl + (vl >= 0 ? 0.5f : -0.5f));
                            if (qv > 127) qv = 127; if (qv < -127) qv = -127;
                            q8[bs + j2] = (int8_t)qv;
                        }
                    }
                } else {
                    out_bytes = n_rows * 4U;
                    memcpy(tx_buf, y_out, out_bytes);
                }
                uint16_t res_chunks = (uint16_t)((out_bytes + w_max - 1) / w_max);
                rhdr->total_chunks = res_chunks;
                const uint8_t* src_bytes = tx_buf;
                for (uint16_t c = 0; c < res_chunks; c++) {
                    uint32_t off = c * w_max;
                    uint16_t len = (uint16_t)((out_bytes - off > w_max) ? w_max : (out_bytes - off));

                    rhdr->chunk_idx   = c;
                    rhdr->chunk_bytes = len;
                    memcpy(send_pkt + sizeof(UdpResPacket), src_bytes + off, len);

                    sendto(sock, (const char*)send_pkt, sizeof(UdpResPacket) + len, 0,
                           (struct sockaddr*)&client_addr, addr_len);
                    if (c + 1 < res_chunks) {
                        for (volatile int p = 0; p < 2000; p++) _mm_pause();
                    }
                }
            }
        }
    }
    return 0;
}
