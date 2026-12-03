; ============================================================================
; dll_exports_win64.asm — Windows x64 DLL Bridge (100% Native Performance)
; ============================================================================

bits 64
default rel

%include "constants.inc"

extern transformer_forward_batch4
global llm_forward_batch4

extern g_ctx
extern model_init
extern model_free
extern tp_init
extern tp_shutdown
extern tok_build_chat_prompt
extern tok_encode_bpe
extern transformer_forward
extern argmax_f32
extern sample_top_p

extern transformer_forward_batch4_logits
global llm_forward_batch4_logits

section .text

global DllMain
global llm_init
global llm_shutdown
global llm_build_chat_prompt
global llm_encode_bpe
global llm_decode_token
global llm_forward
global llm_sample_greedy
global llm_sample_top_p
global llm_get_vocab_size
global llm_get_max_seq
global llm_get_eos

global llm_save_kv
global llm_load_kv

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

    mov     rbx, r8                     ; salva n_threads em rbx (nao-volatil)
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
    sub     rsp, 40                     ; 2*8 + 40 + 8(ret) = 64 (16B aligned)
    call    tp_shutdown
    call    model_free
    add     rsp, 40
    pop     rsi
    pop     rdi
    ret

; uint64 llm_build_chat_prompt(const char *prompt, uint32 *out_toks, uint64 max_toks, int raw, int think)
; Win64: rcx=prompt, rdx=out_toks, r8=max_toks, r9d=raw, [rsp+40]=think
llm_build_chat_prompt:
    push    rdi
    push    rsi
    sub     rsp, 40                     ; 2*8 + 40 + 8(ret) = 64 (16B aligned)
    mov     eax, [rsp + 40 + 56]        ; 5o arg da Win64 ABI ([rsp_entrada + 40])
    mov     rdi, rcx                    ; SysV arg1 = prompt
    mov     rsi, rdx                    ; SysV arg2 = out_toks
    mov     rdx, r8                     ; SysV arg3 = max_toks
    mov     ecx, r9d                    ; SysV arg4 = raw
    mov     r8d, eax                    ; SysV arg5 = think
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
; Copia [0..pos-1] do K_CACHE e V_CACHE de todas as camadas para dst_buf.
; Win64: rcx = dst_buf (ou NULL para consultar o tamanho em bytes), rdx = pos
; ----------------------------------------------------------------------------
llm_save_kv:
    push    rbx
    push    rdi
    push    rsi
    push    r12
    push    r13
    push    r14
    push    r15

    lea     rbx, [rel g_ctx]
    mov     r8,  [rbx + CTX_N_LAYERS]
    mov     r9,  [rbx + CTX_MAX_SEQ]
    mov     r10, [rbx + CTX_KV_DIM]

    ; bytes_por_camada_ativo = pos * kv_dim * 4
    mov     r11, rdx
    imul    r11, r10
    shl     r11, 2

    ; total_bytes = n_layers * bytes_por_camada_ativo * 2 (K + V)
    mov     rax, r11
    imul    rax, r8
    shl     rax, 1

    test    rcx, rcx
    jz      .ret                        ; se dst_buf == NULL, apenas retorna tamanho

    ; stride_camada_kv = max_seq * kv_dim * 4
    mov     r12, r9
    imul    r12, r10
    shl     r12, 2

    mov     rsi, [rbx + CTX_BUF_K_CACHE]
    mov     r13, [rbx + CTX_BUF_V_CACHE]
    mov     rdi, rcx                    ; dst
    xor     r14d, r14d                  ; layer = 0
    mov     r15, rax                    ; salva total_bytes

.lp:
    cmp     r14, r8
    jae     .done

    ; Copia K[layer][0..pos-1]
    push    rsi
    mov     rcx, r11
    shr     rcx, 3                      ; qwords
    rep movsq
    pop     rsi
    add     rsi, r12

    ; Copia V[layer][0..pos-1]
    mov     rax, rsi
    mov     rsi, r13
    mov     rcx, r11
    shr     rcx, 3
    rep movsq
    mov     rsi, rax
    add     r13, r12

    inc     r14
    jmp     .lp

.done:
    mov     rax, r15
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rsi
    pop     rdi
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint64 llm_load_kv(const void *src_buf, uint64 pos)
; Restaura [0..pos-1] do K_CACHE e V_CACHE a partir de src_buf.
; Win64: rcx = src_buf, rdx = pos
; ----------------------------------------------------------------------------
llm_load_kv:
    push    rbx
    push    rdi
    push    rsi
    push    r12
    push    r13
    push    r14
    push    r15

    lea     rbx, [rel g_ctx]
    mov     r8,  [rbx + CTX_N_LAYERS]
    mov     r9,  [rbx + CTX_MAX_SEQ]
    mov     r10, [rbx + CTX_KV_DIM]

    mov     r11, rdx
    imul    r11, r10
    shl     r11, 2

    mov     r12, r9
    imul    r12, r10
    shl     r12, 2

    mov     rdi, [rbx + CTX_BUF_K_CACHE]
    mov     r13, [rbx + CTX_BUF_V_CACHE]
    mov     rsi, rcx                    ; src
    xor     r14d, r14d

.lp:
    cmp     r14, r8
    jae     .done

    ; Restaura K[layer][0..pos-1]
    push    rdi
    mov     rcx, r11
    shr     rcx, 3
    rep movsq
    pop     rdi
    add     rdi, r12

    ; Restaura V[layer][0..pos-1]
    mov     rax, rdi
    mov     rdi, r13
    mov     rcx, r11
    shr     rcx, 3
    rep movsq
    mov     rdi, rax
    add     r13, r12

    inc     r14
    jmp     .lp

.done:
    mov     rax, rdx
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rsi
    pop     rdi
    pop     rbx
    ret

; void llm_forward_batch4(const uint32 *toks4, uint64 pos_start)
; Win64: rcx = toks4, rdx = pos_start
llm_forward_batch4:
    push    rdi
    push    rsi
    sub     rsp, 40
    mov     rdi, rcx
    mov     rsi, rdx
    call    transformer_forward_batch4
    add     rsp, 40
    pop     rsi
    pop     rdi
    ret

; void llm_forward_batch4_logits(const uint32 *toks4, uint64 pos_start, float **logits4_out)
llm_forward_batch4_logits:
    push    rdi
    push    rsi
    sub     rsp, 40
    mov     rdi, rcx
    mov     rsi, rdx
    mov     rdx, r8
    call    transformer_forward_batch4_logits
    add     rsp, 40
    pop     rsi
    pop     rdi
    ret
