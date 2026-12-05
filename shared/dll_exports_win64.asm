; ============================================================================
; dll_exports_win64.asm - Windows x64 DLL Bridge (100% Native Performance)
; ============================================================================

bits 64
default rel

%include "constants.inc"

extern g_ctx
extern model_init
extern model_free
extern tp_init
extern tp_shutdown
extern tok_build_chat_prompt
extern tok_encode_bpe
extern transformer_forward
extern transformer_prefill
extern argmax_f32
extern sample_top_p
extern rmsnorm_avx2
extern tp_matmul_q8_0
extern matmul_set_wq4
extern quantize_x_q8_0_to
extern q8b_xq
extern q8b_xs
extern q8b_n
extern q8b_out_stride
extern rmsnorm_avx2
extern tp_matmul_q8_0
extern matmul_set_wq4

section .text

global DllMain
global llm_init
global llm_shutdown
global llm_build_chat_prompt
global llm_encode_bpe
global llm_decode_token
global llm_forward
global llm_prefill
global llm_forward_batch4
global llm_forward_batch4_logits
global llm_sample_greedy
global llm_sample_top_p
global llm_get_vocab_size
global llm_get_max_seq
global llm_get_eos
global llm_save_kv
global llm_load_kv
global llm_forward_batchN_logits

DllMain:
    mov     eax, 1
    ret

; int64 llm_init(const char *model_path, uint64 max_ctx, uint64 n_threads)
; Win64: rcx = model_path, rdx = max_ctx, r8 = n_threads
llm_init:
    push    rbx
    push    rdi
    push    rsi
    sub     rsp, 32                     ; 3*8 + 32 + 8(ret) = 64 (16B aligned)

    mov     rbx, r8                     ; salva n_threads em rbx
    mov     rdi, rcx                    ; SysV arg1 = model_path
    mov     rsi, rdx                    ; SysV arg2 = max_ctx
    call    model_init
    test    rax, rax
    js      .done

    mov     rdi, rbx                    ; SysV arg1 = n_threads
    call    tp_init
    xor     eax, eax
.done:
    add     rsp, 32
    pop     rsi
    pop     rdi
    pop     rbx
    ret

; void llm_shutdown(void)
llm_shutdown:
    push    rdi
    push    rsi
    sub     rsp, 40
    call    tp_shutdown
    call    model_free
    add     rsp, 40
    pop     rsi
    pop     rdi
    ret

; uint64 llm_build_chat_prompt(const char *prompt, uint32 *out_toks, uint64 max_toks, int raw, int think)
llm_build_chat_prompt:
    push    rdi
    push    rsi
    sub     rsp, 40
    mov     eax, [rsp + 40 + 56]
    mov     rdi, rcx
    mov     rsi, rdx
    mov     rdx, r8
    mov     ecx, r9d
    mov     r8d, eax
    call    tok_build_chat_prompt
    add     rsp, 40
    pop     rsi
    pop     rdi
    ret

; uint64 llm_encode_bpe(const uint8 *text, uint64 len, uint32 *out_toks, uint64 max_toks)
llm_encode_bpe:
    push    rdi
    push    rsi
    sub     rsp, 40
    mov     rdi, rcx
    mov     rsi, rdx
    mov     rdx, r8
    mov     rcx, r9
    call    tok_encode_bpe
    add     rsp, 40
    pop     rsi
    pop     rdi
    ret

; int64 llm_decode_token(uint32 token_id, uint8 *out_buf, uint64 max_len)
llm_decode_token:
    push    rdi
    push    rsi

    lea     rax, [rel g_ctx]
    mov     r9, [rax + CTX_VOCAB_SIZE]
    mov     ecx, ecx
    cmp     rcx, r9
    jae     .invalid

    mov     r10, [rax + CTX_TOK_OFFS_PTR]
    mov     r11, [rax + CTX_TOK_BYTES_PTR]
    mov     edi, [r10 + rcx*4]
    mov     esi, [r10 + rcx*4 + 4]
    sub     esi, edi
    mov     rax, rsi

    test    rdx, rdx
    jz      .done
    cmp     rax, r8
    cmova   rax, r8

    lea     rsi, [r11 + rdi]
    mov     rdi, rdx
    mov     rcx, rax
    rep movsb

.done:
    pop     rsi
    pop     rdi
    ret
.invalid:
    xor     eax, eax
    pop     rsi
    pop     rdi
    ret

; float* llm_forward(uint32 token_id, uint64 pos, uint32 compute_logits)
llm_forward:
    push    rdi
    push    rsi
    sub     rsp, 40
    mov     edi, ecx
    mov     rsi, rdx
    mov     edx, r8d
    call    transformer_forward
    lea     rax, [rel g_ctx]
    mov     rax, [rax + CTX_BUF_LOGITS]
    add     rsp, 40
    pop     rsi
    pop     rdi
    ret

; float* llm_prefill(const uint32 *toks, uint64 n_toks, uint64 pos_start)
llm_prefill:
    push    rdi
    push    rsi
    sub     rsp, 40
    mov     rdi, rcx
    mov     rsi, rdx
    mov     rdx, r8
    call    transformer_prefill
    lea     rax, [rel g_ctx]
    mov     rax, [rax + CTX_BUF_LOGITS]
    add     rsp, 40
    pop     rsi
    pop     rdi
    ret

; void llm_forward_batch4(const uint32 *toks4, uint64 pos_start)
llm_forward_batch4:
    push    rdi
    push    rsi
    sub     rsp, 40
    mov     rdi, rcx
    mov     rsi, 4
    call    transformer_prefill
    add     rsp, 40
    pop     rsi
    pop     rdi
    ret

; void llm_forward_batch4_logits(const uint32 *toks4, uint64 pos_start, float **logits4_out)
; Win64: rcx = toks4, rdx = pos_start, r8 = logits4_out (4 vetores contiguos de vocab_size)
llm_forward_batch4_logits:
    push    rbx
    push    rbp
    push    rdi
    push    rsi
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40

    mov     r12, rcx                    ; toks4
    mov     r13, rdx                    ; pos_start
    mov     r14, r8                     ; logits4_out
    lea     rbx, [rel g_ctx]

    cmp     qword [rbx + CTX_BB_X], 0
    je      .fallback_q4
    cmp     dword [rbx + CTX_Q4_LAYERS], 0
    jne     .fallback_q4
    cmp     dword [rbx + CTX_Q4_EMBED], 0
    jne     .fallback_q4

    ; 1. 1 passada nas 28 camadas para os 4 tokens -> BX[0..3]
    mov     rdi, r12
    mov     rsi, 4
    mov     rdx, r13
    call    transformer_prefill

    ; 2. RMSNorm + quantizacao Q8_0 dos 4 vetores -> q8b_xq / q8b_xs
    mov     r15, [rbx + CTX_DIM]
    shl     r15, 2                      ; SX = dim * 4
    xor     ebp, ebp                    ; b = 0..3
.norm_q_lp:
    cmp     rbp, 4
    jae     .lmhead_batch

    mov     rdi, rbp
    imul    rdi, r15
    mov     rsi, rdi
    add     rdi, [rbx + CTX_BB_XB]      ; dst = BB_XB[b]
    add     rsi, [rbx + CTX_BB_X]       ; src = BX[b]
    mov     rdx, [rbx + CTX_FINAL_NORM_PTR]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2

    mov     rdi, rbp
    imul    rdi, r15
    add     rdi, [rbx + CTX_BB_XB]      ; src_b = BB_XB[b]
    mov     rsi, [rbx + CTX_DIM]        ; K = dim
    imul    rdx, rbp, Q8B_XQ_STRIDE
    lea     rax, [rel q8b_xq]
    add     rdx, rax                    ; dst_q
    imul    rcx, rbp, Q8B_XS_STRIDE
    lea     rax, [rel q8b_xs]
    add     rcx, rax                    ; dst_s
    call    quantize_x_q8_0_to

    inc     rbp
    jmp     .norm_q_lp

.lmhead_batch:
    ; 3. 1 unica leitura da matriz LM-head para os 4 tokens simultaneamente
    xor     edi, edi
    call    matmul_set_wq4

    mov     rax, [rbx + CTX_VOCAB_SIZE]
    shl     rax, 2                      ; out_stride = vocab_size * 4
    mov     [rel q8b_out_stride], rax
    mov     qword [rel q8b_n], 4

    mov     rdi, [rbx + CTX_LMHEAD_PTR] ; W
    mov     rsi, [rbx + CTX_BB_XB]      ; src (nao usado quando q8b_n=4, mas valido)
    mov     rdx, [r14]                  ; out = logits4_out[0] (4x vocab contiguo)
    mov     rcx, [rbx + CTX_VOCAB_SIZE] ; M = vocab_size
    mov     r8,  [rbx + CTX_DIM]        ; K = dim
    call    tp_matmul_q8_0

    mov     qword [rel q8b_n], 0
    jmp     .done

.fallback_q4:
    xor     ebp, ebp                    ; b = 0..3
.q4_lp:
    cmp     rbp, 4
    jae     .done

    mov     edi, [r12 + rbp * 4]
    mov     rsi, r13
    add     rsi, rbp
    mov     edx, 1
    call    transformer_forward

    mov     rsi, [rbx + CTX_BUF_LOGITS]
    mov     rdi, [r14 + rbp * 8]
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    rep     movsd

    inc     rbp
    jmp     .q4_lp

.done:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rsi
    pop     rdi
    pop     rbp
    pop     rbx
    ret


; void llm_forward_batchN_logits(const uint32 *toks, uint64 n_toks, uint64 pos_start, float **logits_out)
; Win64: rcx = toks, rdx = n_toks (1..16), r8 = pos_start, r9 = logits_out
llm_forward_batchN_logits:
    push    rbx
    push    rbp
    push    rdi
    push    rsi
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40

    mov     r12, rcx                    ; toks
    mov     r13, rdx                    ; n_toks
    mov     r14, r8                     ; pos_start
    mov     r15, r9                     ; logits_out
    lea     rbx, [rel g_ctx]

    cmp     qword [rbx + CTX_BB_X], 0
    je      .fb_q4
    cmp     dword [rbx + CTX_Q4_LAYERS], 0
    jne     .fb_q4
    cmp     dword [rbx + CTX_Q4_EMBED], 0
    jne     .fb_q4

    ; 1. 1 passada nas camadas para todos os n_toks -> BX[0..n_toks-1]
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, r14
    call    transformer_prefill

    ; 2. RMSNorm + quantizacao Q8_0 dos n_toks vetores -> q8b_xq / q8b_xs
    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2
    mov     [rsp + 32], rax             ; SX = dim * 4
    xor     ebp, ebp                    ; b = 0..n_toks-1
.nq_lp:
    cmp     rbp, r13
    jae     .lm_batch

    mov     rdi, rbp
    imul    rdi, [rsp + 32]
    mov     rsi, rdi
    add     rdi, [rbx + CTX_BB_XB]
    add     rsi, [rbx + CTX_BB_X]
    mov     rdx, [rbx + CTX_FINAL_NORM_PTR]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2

    mov     rdi, rbp
    imul    rdi, [rsp + 32]
    add     rdi, [rbx + CTX_BB_XB]
    mov     rsi, [rbx + CTX_DIM]
    imul    rdx, rbp, Q8B_XQ_STRIDE
    lea     rax, [rel q8b_xq]
    add     rdx, rax
    imul    rcx, rbp, Q8B_XS_STRIDE
    lea     rax, [rel q8b_xs]
    add     rcx, rax
    call    quantize_x_q8_0_to

    inc     rbp
    jmp     .nq_lp

.lm_batch:
    xor     edi, edi
    call    matmul_set_wq4

    mov     rax, [rbx + CTX_VOCAB_SIZE]
    shl     rax, 2
    mov     [rel q8b_out_stride], rax
    mov     [rel q8b_n], r13

    mov     rdi, [rbx + CTX_LMHEAD_PTR]
    mov     rsi, [rbx + CTX_BB_XB]
    mov     rdx, [r15]                  ; logits_out[0] (n_toks x vocab contiguo)
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    mov     r8,  [rbx + CTX_DIM]
    call    tp_matmul_q8_0

    mov     qword [rel q8b_n], 0
    jmp     .done

.fb_q4:
    xor     ebp, ebp
.q4_lp:
    cmp     rbp, r13
    jae     .done

    mov     edi, [r12 + rbp * 4]
    mov     rsi, r14
    add     rsi, rbp
    mov     edx, 1
    call    transformer_forward

    mov     rsi, [rbx + CTX_BUF_LOGITS]
    mov     rdi, [r15 + rbp * 8]
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    rep     movsd

    inc     rbp
    jmp     .q4_lp

.done:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rsi
    pop     rdi
    pop     rbp
    pop     rbx
    ret


; uint64 llm_sample_greedy(void)
llm_sample_greedy:
    push    rdi
    push    rsi
    sub     rsp, 40
    lea     rax, [rel g_ctx]
    mov     rdi, [rax + CTX_BUF_LOGITS]
    mov     rsi, [rax + CTX_VOCAB_SIZE]
    call    argmax_f32
    add     rsp, 40
    pop     rsi
    pop     rdi
    ret

; uint64 llm_sample_top_p(float temp, float topp, uint64 *rng_state)
llm_sample_top_p:
    push    rdi
    push    rsi
    sub     rsp, 40
    lea     rax, [rel g_ctx]
    mov     rdi, [rax + CTX_BUF_LOGITS]
    mov     rsi, [rax + CTX_BUF_PROBS]
    mov     rdx, [rax + CTX_VOCAB_SIZE]
    mov     rcx, r8
    call    sample_top_p
    add     rsp, 40
    pop     rsi
    pop     rdi
    ret

llm_get_vocab_size:
    lea     rax, [rel g_ctx]
    mov     rax, [rax + CTX_VOCAB_SIZE]
    ret

llm_get_max_seq:
    lea     rax, [rel g_ctx]
    mov     rax, [rax + CTX_MAX_SEQ]
    ret

llm_get_eos:
    lea     rax, [rel g_ctx]
    mov     r8, [rax + CTX_EOS_1]
    mov     [rcx], r8
    mov     r8, [rax + CTX_EOS_2]
    mov     [rdx], r8
    ret

; ----------------------------------------------------------------------------
; uint64 llm_save_kv(void *dst_buf, uint64 pos)
; Layout Linux/Win64: [K|V][layer][kv_head][pos][head_dim] via block 0.
; Win64: rcx = dst_buf (NULL = query byte size), rdx = pos
; ----------------------------------------------------------------------------
llm_save_kv:
    push    rbx
    push    rbp
    push    rdi
    push    rsi
    push    r12
    push    r13
    push    r14
    push    r15

    lea     rbx, [rel g_ctx]
    mov     r8,  [rbx + CTX_N_LAYERS]
    mov     r9,  [rbx + CTX_N_KV_HEADS]
    mov     r10, [rbx + CTX_HEAD_DIM]

    ; row_bytes_per_head = pos * head_dim * 4
    mov     r11, rdx
    imul    r11, r10
    shl     r11, 2

    ; total_bytes = n_layers * n_kv_heads * row_bytes_per_head * 2
    mov     rax, r11
    imul    rax, r9
    imul    rax, r8
    shl     rax, 1

    test    rcx, rcx
    jz      .ret

    mov     rbp, [rbx + CTX_KV_TABLE]
    test    rbp, rbp
    jz      .zero_ret
    mov     rbp, [rbp]                  ; block 0 base (contiguous virtual arena)
    test    rbp, rbp
    jz      .zero_ret

    mov     rdi, rcx
    mov     r15, rax                    ; total_bytes
    xor     r12d, r12d                  ; layer = 0

.layer_lp:
    cmp     r12, r8
    jae     .done

    mov     rax, r12
    imul    rax, [rbx + CTX_KV_LAYER_BYTES]
    lea     r13, [rbp + rax]            ; K_layer_base
    xor     r14d, r14d                  ; kv_head = 0

.head_lp:
    cmp     r14, r9
    jae     .next_layer

    mov     rax, r14
    imul    rax, [rbx + CTX_KV_HEAD_BYTES]
    lea     rsi, [r13 + rax]            ; K[layer][kv_head][0..pos-1]
    mov     rcx, r11
    shr     rcx, 3
    rep movsq

    mov     rax, r14
    imul    rax, [rbx + CTX_KV_HEAD_BYTES]
    add     rax, [rbx + CTX_KV_V_OFF]
    lea     rsi, [r13 + rax]            ; V[layer][kv_head][0..pos-1]
    mov     rcx, r11
    shr     rcx, 3
    rep movsq

    inc     r14
    jmp     .head_lp

.next_layer:
    inc     r12
    jmp     .layer_lp

.done:
    mov     rax, r15
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rsi
    pop     rdi
    pop     rbp
    pop     rbx
    ret
.zero_ret:
    xor     eax, eax
    jmp     .ret

; ----------------------------------------------------------------------------
; uint64 llm_load_kv(const void *src_buf, uint64 pos)
; Restaura [0..pos-1] de [K|V][layer][kv_head] a partir de src_buf.
; Win64: rcx = src_buf, rdx = pos
; ----------------------------------------------------------------------------
llm_load_kv:
    push    rbx
    push    rbp
    push    rdi
    push    rsi
    push    r12
    push    r13
    push    r14
    push    r15

    lea     rbx, [rel g_ctx]
    mov     r8,  [rbx + CTX_N_LAYERS]
    mov     r9,  [rbx + CTX_N_KV_HEADS]
    mov     r10, [rbx + CTX_HEAD_DIM]

    mov     r11, rdx
    imul    r11, r10
    shl     r11, 2

    mov     rbp, [rbx + CTX_KV_TABLE]
    test    rbp, rbp
    jz      .zero_ret
    mov     rbp, [rbp]
    test    rbp, rbp
    jz      .zero_ret

    mov     rsi, rcx
    xor     r12d, r12d

.layer_lp:
    cmp     r12, r8
    jae     .done

    mov     rax, r12
    imul    rax, [rbx + CTX_KV_LAYER_BYTES]
    lea     r13, [rbp + rax]
    xor     r14d, r14d

.head_lp:
    cmp     r14, r9
    jae     .next_layer

    mov     rax, r14
    imul    rax, [rbx + CTX_KV_HEAD_BYTES]
    lea     rdi, [r13 + rax]
    mov     rcx, r11
    shr     rcx, 3
    rep movsq

    mov     rax, r14
    imul    rax, [rbx + CTX_KV_HEAD_BYTES]
    add     rax, [rbx + CTX_KV_V_OFF]
    lea     rdi, [r13 + rax]
    mov     rcx, r11
    shr     rcx, 3
    rep movsq

    inc     r14
    jmp     .head_lp

.next_layer:
    inc     r12
    jmp     .layer_lp

.done:
    mov     rax, rdx
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rsi
    pop     rdi
    pop     rbp
    pop     rbx
    ret
.zero_ret:
    xor     eax, eax
    jmp     .ret
