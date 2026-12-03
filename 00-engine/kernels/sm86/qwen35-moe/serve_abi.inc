; ============================================================================
; serve_abi.inc - Engine ABI v1 resident loop for 00-engine/qwen35-moe (qwen35)
;   Reads 16-byte framed commands on stdin, runs Qwen3.5 MoE + Gated DeltaNet
;   on SM86 GPU (dynamic per-request temperature), writes framed token pieces.
; ============================================================================

%include "engine_abi.inc"
%include "engine_abi_io.inc"

section .bss
alignb 8
abi_rx_buf:         resb 8 + ABI_MAX_PROMPT + 8
abi_pay_len:        resq 1
abi_prompt_toks:    resq 1
abi_remaining:      resq 1
abi_req_id:         resq 1
abi_pending_tok:    resd 1
abi_prev_tok:       resd 1
abi_active:         resd 1
abi_need_step:      resd 1
abi_use_sample:     resd 1

section .text
serve_abi_loop:
    mov     dword [rel abi_active], 0
    mov     dword [rel abi_need_step], 0
.cmd_lp:
    lea     rdi, [rel abi_hdr_rx]
    mov     esi, ABI_HEADER
    call    abi_read_exact
    test    rax, rax
    jz      success
    js      .exit_err

    mov     eax, [rel abi_hdr_rx + 0]   ; kind
    mov     edx, [rel abi_hdr_rx + 4]   ; payload len
    mov     rcx, [rel abi_hdr_rx + 8]   ; req_id
    mov     [rel abi_pay_len], rdx
    mov     [rel abi_req_id], rcx

    cmp     eax, ABI_BEGIN
    je      .do_begin
    cmp     eax, ABI_NEXT
    je      .do_next
    cmp     eax, ABI_CANCEL
    je      .do_cancel

    mov     rdx, [rel abi_pay_len]
    cmp     rdx, 8 + ABI_MAX_PROMPT
    ja      .exit_err
    test    rdx, rdx
    jz      .send_err
    lea     rdi, [rel abi_rx_buf]
    mov     rsi, rdx
    call    abi_read_exact
    cmp     rax, 1
    jne     .exit_err
    jmp     .send_err

.do_cancel:
    cmp     qword [rel abi_pay_len], 0
    jne     .exit_err
    mov     dword [rel abi_active], 0
    mov     dword [rel abi_need_step], 0
    mov     edi, ABI_ACK
    xor     esi, esi
    xor     edx, edx
    mov     rcx, [rel abi_req_id]
    call    abi_send_frame
    test    rax, rax
    js      .exit_err
    jmp     .cmd_lp

.do_begin:
    mov     dword [rel abi_active], 0
    mov     dword [rel abi_need_step], 0
    mov     rdx, [rel abi_pay_len]
    cmp     rdx, 8
    jb      .exit_err
    cmp     rdx, 8 + ABI_MAX_PROMPT
    ja      .exit_err
    lea     rdi, [rel abi_rx_buf]
    mov     rsi, rdx
    call    abi_read_exact
    cmp     rax, 1
    jne     .exit_err

    ; Save max_tokens and configure per-request temperature
    mov     eax, [rel abi_rx_buf + 0]
    mov     [rel abi_remaining], rax
    mov     eax, [rel abi_rx_buf + 4]
    and     eax, 0x7fffffff             ; clear -0.0 sign bit
    mov     [rel temperature], eax
    mov     dword [rel abi_use_sample], 0
    test    eax, eax
    jz      .temp_ready
    mov     dword [rel abi_use_sample], 1
    call    init_sampling
.temp_ready:
    ; Reset DeltaNet + KV state cleanly (clobbers r12..r14, so read abi_pay_len from memory!)
    call    clear_state

    ; Encode raw UTF-8 prompt bytes [abi_rx_buf+8 .. +abi_pay_len) via encode_raw
    lea     rdi, [rel text_ids]
    lea     rsi, [rel abi_rx_buf + 8]
    mov     rdx, [rel abi_pay_len]
    sub     rdx, 8
    test    rdx, rdx
    jz      .send_err
    call    encode_raw
    sub     rdi, text_ids
    shr     rdi, 2
    mov     [rel abi_prompt_toks], rdi
    test    rdi, rdi
    jz      .send_err
    cmp     rdi, [rel max_seq]
    ja      .send_err

    ; Record prompt tokens in sample_history if sampling enabled
    cmp     dword [rel abi_use_sample], 0
    je      .do_prefill
    mov     rcx, rdi
    lea     rdi, [rel sample_history]
    lea     rsi, [rel text_ids]
    rep     movsd

.do_prefill:
    lea     rsi, [rel text_ids]
    mov     rdx, [rel abi_prompt_toks]
    call    prefill_ids

    cmp     dword [rel abi_use_sample], 0
    jne     .first_sample
    call    greedy_head
    jmp     .first_ready
.first_sample:
    call    project_head
    call    flush_graph
    call    sample_logits
.first_ready:
    mov     [rel abi_pending_tok], eax
    mov     dword [rel abi_need_step], 0
    mov     dword [rel abi_active], 1

    ; Reply ABI_READY (prompt_tokens, cached_tokens = 0)
    mov     eax, [rel abi_prompt_toks]
    mov     [rel abi_ready_pay + 0], eax
    mov     dword [rel abi_ready_pay + 4], 0
    mov     edi, ABI_READY
    lea     rsi, [rel abi_ready_pay]
    mov     edx, 8
    mov     rcx, [rel abi_req_id]
    call    abi_send_frame
    test    rax, rax
    js      .exit_err
    jmp     .cmd_lp

.do_next:
    cmp     qword [rel abi_pay_len], 0
    jne     .exit_err
    cmp     dword [rel abi_active], 0
    je      .send_err
    cmp     qword [rel abi_remaining], 0
    je      .send_end

    cmp     dword [rel abi_need_step], 0
    je      .have_tok

    mov     rax, [rel position]
    cmp     rax, [rel max_seq]
    jae     .send_end

    mov     edi, [rel abi_prev_tok]
    call    decode_step_and_head
    cmp     dword [rel abi_use_sample], 0
    je      .step_ready
    call    sample_logits
.step_ready:
    mov     [rel abi_pending_tok], eax
    mov     dword [rel abi_need_step], 0

.have_tok:
    mov     eax, [rel abi_pending_tok]
    cmp     eax, [rel tok_end]
    je      .send_end

    cmp     dword [rel abi_use_sample], 0
    je      .no_hist
    mov     rcx, [rel position]
    cmp     rcx, [rel max_seq]
    jae     .no_hist
    lea     rdx, [rel sample_history]
    mov     [rdx + rcx*4], eax
.no_hist:
    mov     edi, eax
    call    decode_token_piece          ; returns rsi = merge_buf, rdx = len
    cmp     rdx, ABI_MAX_PIECE
    jbe     .piece_ok
    mov     rdx, ABI_MAX_PIECE
.piece_ok:
    mov     edi, ABI_TOKEN
    mov     rcx, [rel abi_req_id]
    call    abi_send_frame
    test    rax, rax
    js      .exit_err

    mov     eax, [rel abi_pending_tok]
    mov     [rel abi_prev_tok], eax
    mov     dword [rel abi_need_step], 1
    dec     qword [rel abi_remaining]
    jmp     .cmd_lp

.send_end:
    mov     dword [rel abi_active], 0
    mov     dword [rel abi_need_step], 0
    mov     edi, ABI_END
    xor     esi, esi
    xor     edx, edx
    mov     rcx, [rel abi_req_id]
    call    abi_send_frame
    test    rax, rax
    js      .exit_err
    jmp     .cmd_lp

.send_err:
    mov     dword [rel abi_active], 0
    mov     dword [rel abi_need_step], 0
    mov     edi, ABI_ERROR
    xor     esi, esi
    xor     edx, edx
    mov     rcx, [rel abi_req_id]
    call    abi_send_frame
    test    rax, rax
    js      .exit_err
    jmp     .cmd_lp

.exit_err:
    mov     edi, 1
    mov     eax, 231
    syscall
