#pragma once
#include <stdint.h>

#define PKT_TYPE_HANDSHAKE_REQ 0x01
#define PKT_TYPE_HANDSHAKE_RES 0x02
#define PKT_TYPE_MATMUL_REQ    0x03
#define PKT_TYPE_MATMUL_RES    0x04

#pragma pack(push, 1)
typedef struct {
    uint8_t  pkt_type;         // PKT_TYPE_HANDSHAKE_RES
    char     cpu_brand[48];    // String CPUID (ex: "Intel(R) Core(TM) i5-8250U...")
    uint8_t  has_avx2;         // 1 se suporta AVX2 + FMA, 0 caso contrário
    uint16_t logical_threads;  // Threads suportadas pelo SO
    uint16_t active_threads;   // Threads habilitadas no pool do worker
    uint64_t ram_total_mb;     // RAM física total em MB
    uint64_t ram_avail_mb;     // RAM livre disponível em MB
    double   bench_gops;       // Vazão medida no micro-benchmark AVX2 (Giga-ops/s)
    uint32_t bench_us;         // Tempo em microssegundos para calcular o bloco padrão
} WorkerCapsPacket;
#pragma pack(pop)

#define PKT_TYPE_PIPELINE_REQ  0x05
#define PKT_TYPE_PIPELINE_RES  0x06

#pragma pack(push, 1)
#define PIPE_DTYPE_FP32 0
#define PIPE_DTYPE_FP16 1
#define PIPE_DTYPE_Q8   2
#define PIPE_DTYPE_DELTA_Q4 3

typedef struct {
    uint8_t  pkt_type;      // PKT_TYPE_PIPELINE_REQ (0x05)
    uint8_t  dtype;         // 0=FP32, 1=FP16, 2=Q8_0
    uint32_t seq_id;
    uint32_t pos;
    uint16_t split_layer;
    uint16_t end_layer;     // 0 ou n_layers = ultimo estagio (calcula LM_HEAD); < n_layers = estagio intermediario
    uint16_t dim;
    uint16_t payload_bytes;
    uint16_t chunk_idx;
    uint16_t total_chunks;
    uint16_t total_bytes;
} PipelineReqPacket;

typedef struct {
    uint8_t  pkt_type;      // PKT_TYPE_PIPELINE_RES (0x06)
    uint8_t  has_hidden;    // 0 = final (next_token valido), 1 = estagio intermediario (payload float[dim] apos header)
    uint32_t seq_id;
    uint32_t next_token;
} PipelineResPacket;
#pragma pack(pop)

#define PKT_TYPE_LOAD_REQ 0x07
#define PKT_TYPE_LOAD_RES 0x08

#pragma pack(push, 1)
typedef struct {
    uint8_t pkt_type;          // PKT_TYPE_LOAD_REQ (0x07)
    char    model_name[128];   // Nome do arquivo dentro de models/ (ex: "qwen3-1.7b-q4_0.asmbin")
} LoadModelReqPacket;

typedef struct {
    uint8_t pkt_type;          // PKT_TYPE_LOAD_RES (0x08)
    int32_t status;            // 0 = sucesso, -1 = arquivo nao encontrado
} LoadModelResPacket;
#pragma pack(pop)


#define PKT_TYPE_MEGATRON_REQ 0x09
#define PKT_TYPE_MEGATRON_RES 0x0A

#pragma pack(push, 1)
typedef struct {
    uint8_t  pkt_type;
    uint8_t  sub_op;
    uint8_t  dtype;
    uint8_t  reserved;
    uint32_t job_gen;
    uint32_t pos;
    uint16_t layer_idx;
    uint16_t slice_start;
    uint16_t slice_count;
    uint16_t dim;
    uint16_t chunk_idx;
    uint16_t total_chunks;
    uint16_t chunk_bytes;
} MegatronReqPacket;

typedef struct {
    uint8_t  pkt_type;
    uint8_t  dtype;
    uint16_t chunk_idx;
    uint16_t total_chunks;
    uint16_t chunk_bytes;
    uint32_t job_gen;
} MegatronResPacket;
#pragma pack(pop)
