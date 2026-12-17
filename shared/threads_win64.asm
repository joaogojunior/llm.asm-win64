; ============================================================================
; threads_win64.asm - Zero-libc Win32 CreateThread + WaitOnAddress thread pool
; ============================================================================

bits 64
default rel

%include "constants.inc"

%ifndef FAST_Q8
%define FAST_Q8 1
%endif

%define SPIN_LIMIT  200000

extern CreateThread
extern ExitThread
extern CloseHandle
extern WaitOnAddress
extern WakeByAddressAll

extern win64_matmul_range_any
%if FAST_Q8
extern quantize_x_q8_0
extern gqa_attn_range
extern q8b_n
%endif

global tp_set_remote_worker
global tp_remote_fn
global tp_set_thread_weights


section .text

global tp_init
global tp_shutdown
global tp_matmul_q8_0
%if FAST_Q8
global tp_gqa_attn
%endif

; void tp_set_remote_worker(uint64 n_local_threads, void* remote_fn)
; Win64 ABI: RCX = n_local_threads, RDX = ponteiro para udp_proxy_matmul
tp_set_remote_worker:
    test    rcx, rcx
    jz      .skip_local
    mov     [rel tp_local_threads], rcx
.skip_local:
    mov     [rel tp_remote_fn], rdx
    ret
	
; void tp_set_thread_weights(const uint32* weights, uint64 n_threads)
; Win64 ABI: RCX = weights array (len N), RDX = N
tp_set_thread_weights:
    test    rcx, rcx
    jz      .disable
    cmp     rdx, 1
    jle     .disable
    cmp     rdx, MAX_THREADS
    jg      .disable

    ; 1. Soma todos os pesos em R8
    xor     r8d, r8d
    xor     r9d, r9d
.sum_lp:
    cmp     r9, rdx
    jae     .sum_done
    mov     eax, [rcx + r9 * 4]
    add     r8, rax
    inc     r9
    jmp     .sum_lp
.sum_done:
    test    r8, r8
    jz      .disable

    ; 2. Preenche tp_split_cum[0..N] em escala 0..65536
    lea     r10, [rel tp_split_cum]
    mov     dword [r10], 0
    xor     r11, r11                    ; soma parcial
    xor     r9d, r9d
.cum_lp:
    cmp     r9, rdx
    jae     .cum_done
    mov     eax, [rcx + r9 * 4]
    add     r11, rax
    mov     rax, r11
    shl     rax, 16                     ; * 65536
    push    rdx
    xor     edx, edx
    div     r8                          ; / total_weight
    pop     rdx
    mov     [r10 + r9 * 4 + 4], eax
    inc     r9
    jmp     .cum_lp
.cum_done:
    mov     dword [r10 + rdx * 4], 65536
    mov     dword [rel tp_use_weights], 1
    ret

.disable:
    mov     dword [rel tp_use_weights], 0
    ret

; ----------------------------------------------------------------------------
; void tp_init(uint64 n_threads)
; rdi = requested total thread count
; ----------------------------------------------------------------------------
tp_init:
    push    rbx
    push    r12
    push    rdi
    push    rsi
    sub     rsp, 56                     ; 4 pushes (32) + 56 + 8 = 96 (16B aligned)

    cmp     rdi, 1
    jge     .chk_max
    mov     rdi, 1
.chk_max:
    cmp     rdi, MAX_THREADS
    jle     .store_n
    mov     rdi, MAX_THREADS
.store_n:
    mov     [rel tp_n_threads], rdi
    mov     [rel tp_local_threads], rdi
	mov     qword [rel tp_remote_fn], 0
	mov     dword [rel tp_use_weights], 0
    mov     dword [rel tp_gen], 0
    mov     dword [rel tp_stop], 0
    mov     dword [rel tp_waiters], 0

    lea     rax, [rel tp_done_arr]
    xor     ecx, ecx
.clr_lp:
    cmp     rcx, MAX_THREADS
    jae     .clr_done
    mov     rdx, rcx
    shl     rdx, 6
    mov     dword [rax + rdx], 0
    inc     rcx
    jmp     .clr_lp
.clr_done:

    cmp     rdi, 1
    jle     .done

    mov     r12, rdi
    mov     rbx, 1                      ; tid = 1 .. n_threads - 1
.spawn_lp:
    cmp     rbx, r12
    jae     .done

    xor     ecx, ecx                    ; lpThreadAttributes = NULL
    mov     edx, WORKER_STACK_SIZE      ; dwStackSize
    lea     r8, [rel .worker_entry]     ; lpStartAddress (Win64 ABI)
    mov     r9, rbx                     ; lpParameter = tid (passed in RCX!)
    mov     qword [rsp + 32], 0         ; dwCreationFlags = 0
    mov     qword [rsp + 40], 0         ; lpThreadId = NULL
    call    CreateThread
    test    rax, rax
    jz      .spawn_fail

    mov     rcx, rax
    call    CloseHandle                 ; close handle immediately; thread keeps running
    inc     rbx
    jmp     .spawn_lp

.spawn_fail:
    mov     [rel tp_n_threads], rbx
.done:
    add     rsp, 56
    pop     rsi
    pop     rdi
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; DWORD WINAPI worker_entry(LPVOID lpParameter)
; Windows x64 ABI: rcx = tid (1 .. n_threads-1)
; ----------------------------------------------------------------------------
.worker_entry:
    push    rbx
    push    rbp
    push    rdi
    push    rsi
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; 8 pushes (64) + 40 + 8(ret) = 112 (16B aligned)

    mov     r12, rcx                    ; r12 = worker tid
    xor     r13d, r13d                  ; r13d = my_gen = 0

.worker_wait:
    mov     ecx, SPIN_LIMIT
.spin_lp:
    mov     eax, [rel tp_gen]
    cmp     eax, r13d
    jne     .got_job
    pause
    dec     ecx
    jnz     .spin_lp

    lock inc dword [rel tp_waiters]
    mov     eax, [rel tp_gen]
    cmp     eax, r13d
    jne     .unwait

    ; WaitOnAddress(&tp_gen, &my_gen, 4, INFINITE)
    mov     [rsp + 32], r13d
    lea     rcx, [rel tp_gen]           ; Address
    lea     rdx, [rsp + 32]             ; CompareAddress
    mov     r8d, 4                      ; AddressSize = 4 bytes
    mov     r9d, -1                     ; dwMilliseconds = INFINITE
    call    WaitOnAddress

.unwait:
    lock dec dword [rel tp_waiters]
    jmp     .worker_wait

.got_job:
    cmp     dword [rel tp_stop], 0
    jne     .worker_exit
    mov     r13d, eax

    mov     rcx, [rel tp_M]
    mov     r8, [rel tp_n_threads]

    cmp     qword [rel tp_K], 0
    jne     .calc_bounds
    mov     r8, [rel tp_local_threads]
    test    r8, r8
    cmovz   r8, [rel tp_n_threads]
    cmp     r12, r8
    jae     .job_done

.calc_bounds:
    cmp     qword [rel tp_K], 0
    je      .uniform_bounds
    cmp     dword [rel tp_use_weights], 0
    je      .uniform_bounds

    ; Weighted bounds: start = ((M * cum[tid]) >> 16) & ~1
    lea     r9, [rel tp_split_cum]
    mov     eax, [r9 + r12 * 4]
    imul    rax, rcx
    shr     rax, 16
    and     rax, -2
    mov     r14, rax

    lea     rax, [r12 + 1]
    cmp     rax, r8
    je      .last_slice
    mov     eax, [r9 + rax * 4]
    imul    rax, rcx
    shr     rax, 16
    and     rax, -2
    mov     r15, rax
    jmp     .run_slice

.uniform_bounds:
%if FAST_Q8
    lea     r9, [r8 - 1]
    mov     rax, rcx
    imul    rax, r12
    add     rax, r9
    xor     edx, edx
    div     r8
    mov     r14, rax

    lea     rax, [r12 + 1]
    cmp     rax, r8
    je      .last_slice
    imul    rax, rcx
    add     rax, r9
    xor     edx, edx
    div     r8
    mov     r15, rax
    jmp     .run_slice
%else
    mov     r9, rcx
    shr     r9, 2
    mov     rax, r9
    imul    rax, r12
    xor     edx, edx
    div     r8
    shl     rax, 2
    mov     r14, rax

    lea     rax, [r12 + 1]
    cmp     rax, r8
    je      .last_slice
    imul    rax, r9
    xor     edx, edx
    div     r8
    shl     rax, 2
    mov     r15, rax
    jmp     .run_slice
%endif
.last_slice:
    mov     r15, rcx

.run_slice:
    cmp     r15, r14
    jle     .job_done

    mov     rdi, [rel tp_W]
    mov     rsi, [rel tp_x]
    mov     rdx, [rel tp_out]
    mov     rcx, [rel tp_K]
%if FAST_Q8
    test    rcx, rcx
    jz      .run_attn
%endif

    cmp     r12, [rel tp_local_threads]
    jb      .local_matmul
    cmp     qword [rel tp_remote_fn], 0
    jne     .run_remote_matmul

.local_matmul:
    mov     r8, r14
    mov     r9, r15
    call    win64_matmul_range_any
    jmp     .job_done

.run_remote_matmul:
    sub     rsp, 32
    mov     ecx, r13d                   ; job_gen
    mov     rdx, [rel tp_W]             ; tp_W
    mov     r8,  [rel tp_out]           ; tp_out
    mov     r9,  [rel tp_K]             ; tp_K
    mov     [rsp + 32], r14d            ; start_row
    mov     [rsp + 40], r15d            ; end_row
    call    [rel tp_remote_fn]
    add     rsp, 32
    jmp     .job_done

%if FAST_Q8
.run_attn:
    mov     rcx, r14
    mov     r8, r15
    call    gqa_attn_range
%endif

.job_done:
    lea     rax, [rel tp_done_arr]
    mov     rcx, r12
    shl     rcx, 6
    mov     [rax + rcx], r13d
    jmp     .worker_wait

.worker_exit:
    xor     ecx, ecx
    call    ExitThread
    hlt

; ----------------------------------------------------------------------------
; void tp_shutdown(void)
; ----------------------------------------------------------------------------
tp_shutdown:
    cmp     qword [rel tp_n_threads], 1
    jle     .ret
    push    rdi
    push    rsi
    sub     rsp, 40
    mov     dword [rel tp_stop], 1
    lock inc dword [rel tp_gen]
    lea     rcx, [rel tp_gen]
    call    WakeByAddressAll
    add     rsp, 40
    pop     rsi
    pop     rdi
.ret:
    ret

; ----------------------------------------------------------------------------
; void tp_matmul_q8_0(...) & tp_gqa_attn(...)
; ----------------------------------------------------------------------------
tp_matmul_q8_0:
%if FAST_Q8
    cmp     qword [rel q8b_n], 0         ; batched: activations already quantized
    jne     .quant_done
    push    rdi
    push    rsi
    push    rdx
    push    rcx
    push    r8
    mov     rdi, rsi
    mov     rsi, r8
    call    quantize_x_q8_0
    pop     r8
    pop     rcx
    pop     rdx
    pop     rsi
    pop     rdi
.quant_done:
%endif
    mov     rax, [rel tp_n_threads]
    cmp     rax, 1
    jle     .single_thread

    push    rbx
    push    r12
    push    rdi
    push    rsi
    sub     rsp, 40                     ; 4 pushes (32) + 40 + 8 = 80 (16B aligned)
    mov     rbx, rax

    mov     [rel tp_W], rdi
    mov     [rel tp_x], rsi
    mov     [rel tp_out], rdx
    mov     [rel tp_M], rcx
    mov     [rel tp_K], r8

    mov     r12d, 1
    lock xadd dword [rel tp_gen], r12d
    inc     r12d

    cmp     dword [rel tp_waiters], 0
    je      .run_main_slice
    lea     rcx, [rel tp_gen]
    call    WakeByAddressAll

.run_main_slice:
    mov     rax, [rel tp_M]
    cmp     qword [rel tp_K], 0
    je      .main_uniform
    cmp     dword [rel tp_use_weights], 0
    je      .main_uniform

    ; Weighted end_row for tid 0: ((M * tp_split_cum[1]) >> 16) & ~1
    lea     rdx, [rel tp_split_cum]
    mov     ecx, [rdx + 4]
    imul    rax, rcx
    shr     rax, 16
    and     rax, -2
    jmp     .chk_main_zero

.main_uniform:
%if FAST_Q8
    lea     rax, [rax + rbx - 1]
    xor     edx, edx
    div     rbx
%else
    shr     rax, 2
    xor     edx, edx
    div     rbx
    shl     rax, 2
%endif
.chk_main_zero:
    test    rax, rax
    jz      .wait_workers

    mov     rdi, [rel tp_W]
    mov     rsi, [rel tp_x]
    mov     rdx, [rel tp_out]
    mov     rcx, [rel tp_K]
%if FAST_Q8
    test    rcx, rcx
    jz      .main_attn
%endif
    xor     r8d, r8d
    mov     r9, rax
    call    win64_matmul_range_any
    jmp     .wait_workers
%if FAST_Q8
.main_attn:
    xor     ecx, ecx
    mov     r8, rax
    call    gqa_attn_range
%endif

.wait_workers:
    mov     rbx, [rel tp_n_threads]
    lea     rdi, [rel tp_done_arr]
    mov     rcx, 1
.wait_tid:
    cmp     rcx, rbx
    jae     .all_done
    mov     rdx, rcx
    shl     rdx, 6
.spin_tid:
    cmp     dword [rdi + rdx], r12d
    je      .next_tid
    pause
    jmp     .spin_tid
.next_tid:
    inc     rcx
    jmp     .wait_tid

.all_done:
    lfence
    add     rsp, 40
    pop     rsi
    pop     rdi
    pop     r12
    pop     rbx
    ret

.single_thread:
    mov     r9, rcx
    mov     rcx, r8
    xor     r8d, r8d
    jmp     win64_matmul_range_any

%if FAST_Q8
tp_gqa_attn:
    mov     rax, [rel tp_n_threads]
    cmp     rax, 1
    jle     .attn_single

    push    rbx
    push    r12
    push    rdi
    push    rsi
    sub     rsp, 40
    mov     rbx, [rel tp_local_threads]
    test    rbx, rbx
    cmovz   rbx, rax

    mov     [rel tp_W], rdi
    mov     [rel tp_x], rsi
    mov     [rel tp_out], rdx
    mov     [rel tp_M], rcx
    mov     qword [rel tp_K], 0

    mov     r12d, 1
    lock xadd dword [rel tp_gen], r12d
    inc     r12d

    cmp     dword [rel tp_waiters], 0
    je      tp_matmul_q8_0.run_main_slice
    lea     rcx, [rel tp_gen]
    call    WakeByAddressAll
    jmp     tp_matmul_q8_0.run_main_slice

.attn_single:
    mov     r8, rcx
    xor     ecx, ecx
    jmp     gqa_attn_range
%endif

section .bss
alignb 64
tp_gen:       resd 1
tp_stop:      resd 1
tp_n_threads: resq 1
tp_local_threads: resq 1
tp_remote_fn:     resq 1
tp_use_weights:   resd 1
tp_split_cum:     resd MAX_THREADS + 1
tp_W:         resq 1
tp_x:         resq 1
tp_out:       resq 1
tp_M:         resq 1
tp_K:         resq 1

alignb 64
tp_waiters:   resd 1
resb 60

alignb 64
tp_done_arr:  resb MAX_THREADS * 64
