bits 64
default rel

extern matmul_q8_0_range_any

global sse2_matmul_q4_0_range
global sse2_matmul_q8_0_range
global sse2_matmul_q4_k_range
global matmul_set_wq4
global dequant_row_q4_0
global win64_matmul_range_any
global q8_xq_ptr
global q8_xs_ptr
global q8b_xq
global q8b_xs
global q8b_out_stride
global quantize_x_q8_0_to

section .rodata
align 16
s2_mask0f:      times 16 db 0x0F
s2_eight16:     times 8  dw 8
s2_one16:       times 8  dw 1
s2_h2f_8000:    times 4  dd 0x00008000
s2_h2f_7c00:    times 4  dd 0x00007C00
s2_h2f_7f800000:times 4  dd 0x7F800000
s2_h2f_2p112:   times 4  dd 0x77800000
s2_h2f_bias:    times 4  dd 0x38000000

q8_xq_ptr:      dq s2_xq
q8_xs_ptr:      dq s2_xs

section .data
align 4
g_s2_wq4:       dd 0

section .rodata
align 16
s2_abs_mask:    times 4 dd 0x7FFFFFFF
s2_127:         times 4 dd 127.0
s2_inv127:      times 4 dd 0.007874015748031496  ; 1.0 / 127.0

section .text

; void matmul_set_wq4(uint64 wtype) -> edi = 0 (Q8_0), 1 (Q4_0), 2 (Q4_K)
matmul_set_wq4:
    mov     [rel g_s2_wq4], edi
    ret

quantize_x_q8_0_to:
    ret

; void s2_quantize_x_q8(const float* x rdi, uint64 K rsi)
; Quantiza x[0..K-1] para s2_xq (int8) e s2_xs (float32) em blocos de 32 (SSE2 puro)
s2_quantize_x_q8:
    test    rsi, rsi
    jz      .qx_ret

    lea     r8, [rel s2_xq]
    lea     r9, [rel s2_xs]
    movaps  xmm4, [rel s2_abs_mask]
    movaps  xmm5, [rel s2_127]
    shr     rsi, 5                      ; K / 32 blocos

.qx_blk:
    ; 1. Encontra amax nos 32 floats ([rdi .. rdi + 124])
    movups  xmm0, [rdi]
    andps   xmm0, xmm4
    movups  xmm1, [rdi + 16]
    andps   xmm1, xmm4
    maxps   xmm0, xmm1
    movups  xmm1, [rdi + 32]
    andps   xmm1, xmm4
    maxps   xmm0, xmm1
    movups  xmm1, [rdi + 48]
    andps   xmm1, xmm4
    maxps   xmm0, xmm1
    movups  xmm1, [rdi + 64]
    andps   xmm1, xmm4
    maxps   xmm0, xmm1
    movups  xmm1, [rdi + 80]
    andps   xmm1, xmm4
    maxps   xmm0, xmm1
    movups  xmm1, [rdi + 96]
    andps   xmm1, xmm4
    maxps   xmm0, xmm1
    movups  xmm1, [rdi + 112]
    andps   xmm1, xmm4
    maxps   xmm0, xmm1

    movaps  xmm1, xmm0
    shufps  xmm1, xmm1, 0x4E
    maxps   xmm0, xmm1
    movaps  xmm1, xmm0
    shufps  xmm1, xmm1, 0xB1
    maxss   xmm0, xmm1                  ; amax em xmm0[0]

    ; 2. d = amax / 127.0, inv_d = (amax > 0) ? (127.0 / amax) : 0.0
    movss   xmm1, xmm0
    mulss   xmm1, [rel s2_inv127]       ; d = amax * (1/127)
    movss   [r9], xmm1

    xorps   xmm2, xmm2
    ucomiss xmm0, xmm2
    jbe     .qx_zero_blk

    movss   xmm2, xmm5
    divss   xmm2, xmm0                  ; inv_d = 127.0 / amax
    shufps  xmm2, xmm2, 0x00            ; broadcast inv_d

    ; 3. Quantiza 32 floats -> 32 int8 (cvtps2dq arredonda para o inteiro mais próximo)
    movups  xmm0, [rdi]
    mulps   xmm0, xmm2
    cvtps2dq xmm0, xmm0

    movups  xmm1, [rdi + 16]
    mulps   xmm1, xmm2
    cvtps2dq xmm1, xmm1
    packssdw xmm0, xmm1                 ; 8 x int16

    movups  xmm1, [rdi + 32]
    mulps   xmm1, xmm2
    cvtps2dq xmm1, xmm1

    movups  xmm3, [rdi + 48]
    mulps   xmm3, xmm2
    cvtps2dq xmm3, xmm3
    packssdw xmm1, xmm3                 ; 8 x int16
    packsswb xmm0, xmm1                 ; 16 x int8
    movdqu  [r8], xmm0

    movups  xmm0, [rdi + 64]
    mulps   xmm0, xmm2
    cvtps2dq xmm0, xmm0

    movups  xmm1, [rdi + 80]
    mulps   xmm1, xmm2
    cvtps2dq xmm1, xmm1
    packssdw xmm0, xmm1

    movups  xmm1, [rdi + 96]
    mulps   xmm1, xmm2
    cvtps2dq xmm1, xmm1

    movups  xmm3, [rdi + 112]
    mulps   xmm3, xmm2
    cvtps2dq xmm3, xmm3
    packssdw xmm1, xmm3
    packsswb xmm0, xmm1
    movdqu  [r8 + 16], xmm0
    jmp     .qx_next

.qx_zero_blk:
    pxor    xmm0, xmm0
    movdqu  [r8], xmm0
    movdqu  [r8 + 16], xmm0

.qx_next:
    add     rdi, 128
    add     r8, 32
    add     r9, 4
    dec     rsi
    jnz     .qx_blk

.qx_ret:
    ret

; ----------------------------------------------------------------------------
; void dequant_row_q4_0(const void *row_ptr rdi, float *out rsi, uint64 K rdx)
; Desempacota K pesos Q4_0 (K % 64 == 0): nibbles em [rdi], scales fp16 em [rdi + K/2]
; ----------------------------------------------------------------------------
dequant_row_q4_0:
    push    rbx
    sub     rsp, 32
    movups  [rsp], xmm6
    movups  [rsp + 16], xmm7

    mov     r8, rdx
    shr     r8, 1
    add     r8, rdi                     ; scales_ptr = row_ptr + K/2
    mov     rcx, rdx
    shr     rcx, 6                      ; groups = K / 64
    xor     eax, eax                    ; g = 0
    movdqa  xmm6, [rel s2_mask0f]
    movdqa  xmm7, [rel s2_eight16]

.dq4_lp:
    cmp     rax, rcx
    jae     .dq4_done

    ; Converte scales fp16 do bloco par (d0) e ímpar (d1) -> float32
    movzx   ebx, word [r8 + rax * 4]
    movd    xmm4, ebx
    movdqa  xmm2, xmm4
    pand    xmm2, [rel s2_h2f_8000]
    pxor    xmm4, xmm2
    pslld   xmm2, 16
    movdqa  xmm3, xmm4
    pand    xmm3, [rel s2_h2f_7c00]
    pcmpeqd xmm3, [rel s2_h2f_7c00]
    pand    xmm3, [rel s2_h2f_7f800000]
    pslld   xmm4, 13
    mulps   xmm4, [rel s2_h2f_2p112]
    por     xmm4, xmm3
    por     xmm4, xmm2
    shufps  xmm4, xmm4, 0x00            ; broadcast d0

    movzx   ebx, word [r8 + rax * 4 + 2]
    movd    xmm5, ebx
    movdqa  xmm2, xmm5
    pand    xmm2, [rel s2_h2f_8000]
    pxor    xmm5, xmm2
    pslld   xmm2, 16
    movdqa  xmm3, xmm5
    pand    xmm3, [rel s2_h2f_7c00]
    pcmpeqd xmm3, [rel s2_h2f_7c00]
    pand    xmm3, [rel s2_h2f_7f800000]
    pslld   xmm5, 13
    mulps   xmm5, [rel s2_h2f_2p112]
    por     xmm5, xmm3
    por     xmm5, xmm2
    shufps  xmm5, xmm5, 0x00            ; broadcast d1

    mov     r9, rax
    shl     r9, 5                       ; g * 32
    mov     r10, rax
    shl     r10, 8                      ; g * 256 (out offset)
    pxor    xmm3, xmm3

    ; --- 32 pesos pares (low nibbles -> [rsi + r10 + 0..127]) ---
    movdqu  xmm0, [rdi + r9]
    pand    xmm0, xmm6
    movdqa  xmm1, xmm0
    punpcklbw xmm1, xmm3
    psubw   xmm1, xmm7                  ; 8 x int16 (-8..7)
    movdqa  xmm2, xmm1
    punpcklwd xmm2, xmm2
    psrad   xmm2, 16
    cvtdq2ps xmm2, xmm2
    mulps   xmm2, xmm4
    movups  [rsi + r10], xmm2
    punpckhwd xmm1, xmm1
    psrad   xmm1, 16
    cvtdq2ps xmm1, xmm1
    mulps   xmm1, xmm4
    movups  [rsi + r10 + 16], xmm1

    punpckhbw xmm0, xmm3
    psubw   xmm0, xmm7
    movdqa  xmm2, xmm0
    punpcklwd xmm2, xmm2
    psrad   xmm2, 16
    cvtdq2ps xmm2, xmm2
    mulps   xmm2, xmm4
    movups  [rsi + r10 + 32], xmm2
    punpckhwd xmm0, xmm0
    psrad   xmm0, 16
    cvtdq2ps xmm0, xmm0
    mulps   xmm0, xmm4
    movups  [rsi + r10 + 48], xmm0

    movdqu  xmm0, [rdi + r9 + 16]
    pand    xmm0, xmm6
    movdqa  xmm1, xmm0
    punpcklbw xmm1, xmm3
    psubw   xmm1, xmm7
    movdqa  xmm2, xmm1
    punpcklwd xmm2, xmm2
    psrad   xmm2, 16
    cvtdq2ps xmm2, xmm2
    mulps   xmm2, xmm4
    movups  [rsi + r10 + 64], xmm2
    punpckhwd xmm1, xmm1
    psrad   xmm1, 16
    cvtdq2ps xmm1, xmm1
    mulps   xmm1, xmm4
    movups  [rsi + r10 + 80], xmm1

    punpckhbw xmm0, xmm3
    psubw   xmm0, xmm7
    movdqa  xmm2, xmm0
    punpcklwd xmm2, xmm2
    psrad   xmm2, 16
    cvtdq2ps xmm2, xmm2
    mulps   xmm2, xmm4
    movups  [rsi + r10 + 96], xmm2
    punpckhwd xmm0, xmm0
    psrad   xmm0, 16
    cvtdq2ps xmm0, xmm0
    mulps   xmm0, xmm4
    movups  [rsi + r10 + 112], xmm0

    ; --- 32 pesos ímpares (high nibbles -> [rsi + r10 + 128..255]) ---
    movdqu  xmm0, [rdi + r9]
    psrlw   xmm0, 4
    pand    xmm0, xmm6
    movdqa  xmm1, xmm0
    punpcklbw xmm1, xmm3
    psubw   xmm1, xmm7
    movdqa  xmm2, xmm1
    punpcklwd xmm2, xmm2
    psrad   xmm2, 16
    cvtdq2ps xmm2, xmm2
    mulps   xmm2, xmm5
    movups  [rsi + r10 + 128], xmm2
    punpckhwd xmm1, xmm1
    psrad   xmm1, 16
    cvtdq2ps xmm1, xmm1
    mulps   xmm1, xmm5
    movups  [rsi + r10 + 144], xmm1

    punpckhbw xmm0, xmm3
    psubw   xmm0, xmm7
    movdqa  xmm2, xmm0
    punpcklwd xmm2, xmm2
    psrad   xmm2, 16
    cvtdq2ps xmm2, xmm2
    mulps   xmm2, xmm5
    movups  [rsi + r10 + 160], xmm2
    punpckhwd xmm0, xmm0
    psrad   xmm0, 16
    cvtdq2ps xmm0, xmm0
    mulps   xmm0, xmm5
    movups  [rsi + r10 + 176], xmm0

    movdqu  xmm0, [rdi + r9 + 16]
    psrlw   xmm0, 4
    pand    xmm0, xmm6
    movdqa  xmm1, xmm0
    punpcklbw xmm1, xmm3
    psubw   xmm1, xmm7
    movdqa  xmm2, xmm1
    punpcklwd xmm2, xmm2
    psrad   xmm2, 16
    cvtdq2ps xmm2, xmm2
    mulps   xmm2, xmm5
    movups  [rsi + r10 + 192], xmm2
    punpckhwd xmm1, xmm1
    psrad   xmm1, 16
    cvtdq2ps xmm1, xmm1
    mulps   xmm1, xmm5
    movups  [rsi + r10 + 208], xmm1

    punpckhbw xmm0, xmm3
    psubw   xmm0, xmm7
    movdqa  xmm2, xmm0
    punpcklwd xmm2, xmm2
    psrad   xmm2, 16
    cvtdq2ps xmm2, xmm2
    mulps   xmm2, xmm5
    movups  [rsi + r10 + 224], xmm2
    punpckhwd xmm0, xmm0
    psrad   xmm0, 16
    cvtdq2ps xmm0, xmm0
    mulps   xmm0, xmm5
    movups  [rsi + r10 + 240], xmm0

    inc     rax
    jmp     .dq4_lp

.dq4_done:
    movups  xmm6, [rsp]
    movups  xmm7, [rsp + 16]
    add     rsp, 32
    pop     rbx
    ret

; Chamado por tp_matmul_q8_0 em cada worker thread local
win64_matmul_range_any:
    mov     eax, [rel g_s2_wq4]
    test    eax, eax
    jz      matmul_q8_0_range_any

    push    rdi
    push    rsi
    push    rdx
    push    rcx
    push    r8
    push    r9
    mov     rdi, rsi                    ; float* x
    mov     rsi, rcx                    ; K
    call    s2_quantize_x_q8
    pop     r9
    pop     r8
    pop     rcx
    pop     rdx
    pop     rsi
    pop     rdi

    cmp     dword [rel g_s2_wq4], 2
    je      sse2_matmul_q4_k_range
    jmp     sse2_matmul_q4_0_range
	
; ----------------------------------------------------------------------------
; void sse2_matmul_q8_0_range(W rdi, x rsi, out rdx, K rcx, r0 r8, r1 r9)
; Q8_0 v2 (fp16 scales): row_stride = K + (K >> 4)
; ----------------------------------------------------------------------------
sse2_matmul_q8_0_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
	sub     rsp, 32
	movups  [rsp], xmm6
	movups  [rsp + 16], xmm7

    mov     r12, r9
    sub     r12, r8
    jle     .q8_done

    lea     rdx, [rdx + r8 * 4]
    lea     r11, [rel s2_xq]
    lea     rbp, [rel s2_xs]

    mov     rbx, rcx                    ; rbx = K (offset das escalas fp16)
    mov     r13, rcx
    shr     r13, 4
    add     r13, rbx                    ; row_stride = K + (K >> 4)

    mov     rax, r8
    imul    rax, r13
    add     rdi, rax
    mov     r14, rcx                    ; K

.q8_row_lp:
    xorps   xmm7, xmm7
    xor     r15d, r15d                  ; col = 0 (32 pesos por bloco)

.q8_blk_lp:
    cmp     r15, r14
    jae     .q8_row_end

    lea     r8, [rdi + r15]             ; 32 int8 weights
    mov     rax, r15
    shr     rax, 4
    lea     r9, [rdi + rbx]
    add     r9, rax                     ; 1 fp16 scale (2 bytes)
    lea     r10, [r11 + r15]            ; 32 int8 xq
    mov     rax, r15
    shr     rax, 3
    lea     rcx, [rbp + rax]            ; 1 float32 xs

    ; Converte 1 escala fp16 ([r9]) -> float32 e faz broadcast nos 4 lanes de xmm6
    movzx   eax, word [r9]
    movd    xmm6, eax
    movdqa  xmm4, xmm6
    pand    xmm4, [rel s2_h2f_8000]
    pxor    xmm6, xmm4
    pslld   xmm4, 16
    movdqa  xmm3, xmm6
    pand    xmm3, [rel s2_h2f_7c00]
    pcmpeqd xmm3, [rel s2_h2f_7c00]
    pand    xmm3, [rel s2_h2f_7f800000]
    pslld   xmm6, 13
    mulps   xmm6, [rel s2_h2f_2p112]
    por     xmm6, xmm3
    por     xmm6, xmm4
    mulss   xmm6, [rcx]                 ; d * xs
    shufps  xmm6, xmm6, 0x00            ; broadcast nas 4 pistas

    ; Dot product SSE2 de 32 bytes int8 x int8 em 4 pistas int32 (xmm4)
    movdqu  xmm0, [r8]
    movdqu  xmm1, [r10]
    movdqa  xmm4, xmm0
    punpcklbw xmm4, xmm4
    psraw   xmm4, 8
    movdqa  xmm3, xmm1
    punpcklbw xmm3, xmm3
    psraw   xmm3, 8
    pmaddwd xmm4, xmm3

    punpckhbw xmm0, xmm0
    psraw   xmm0, 8
    punpckhbw xmm1, xmm1
    psraw   xmm1, 8
    pmaddwd xmm0, xmm1
    paddd   xmm4, xmm0

    movdqu  xmm0, [r8 + 16]
    movdqu  xmm1, [r10 + 16]
    movdqa  xmm2, xmm0
    punpcklbw xmm2, xmm2
    psraw   xmm2, 8
    movdqa  xmm3, xmm1
    punpcklbw xmm3, xmm3
    psraw   xmm3, 8
    pmaddwd xmm2, xmm3
    paddd   xmm4, xmm2

    punpckhbw xmm0, xmm0
    psraw   xmm0, 8
    punpckhbw xmm1, xmm1
    psraw   xmm1, 8
    pmaddwd xmm0, xmm1
    paddd   xmm4, xmm0

    ; Acumulação paralela nas 4 pistas float32 de xmm7
    cvtdq2ps xmm4, xmm4
    mulps   xmm4, xmm6
    addps   xmm7, xmm4

    add     r15, 32
    jmp     .q8_blk_lp

.q8_row_end:
    ; Redução horizontal única das 4 pistas da linha
    movaps  xmm0, xmm7
    shufps  xmm0, xmm0, 0x4E
    addps   xmm7, xmm0
    movaps  xmm0, xmm7
    shufps  xmm0, xmm0, 0xB1
    addss   xmm7, xmm0
    movss   [rdx], xmm7
    add     rdx, 4
    add     rdi, r13
    dec     r12
    jnz     .q8_row_lp

.q8_done:
	movups  xmm6, [rsp]
	movups  xmm7, [rsp + 16]
	add     rsp, 32
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void sse2_matmul_q4_0_range(W rdi, x rsi, out rdx, K rcx, r0 r8, r1 r9)
; Q4_0 v4 (fp16 scales): row_stride = (K >> 1) + (K >> 4)
; ----------------------------------------------------------------------------
sse2_matmul_q4_0_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
	sub     rsp, 32
	movups  [rsp], xmm6
	movups  [rsp + 16], xmm7

    mov     r12, r9
    sub     r12, r8
    jle     .done

    lea     rdx, [rdx + r8 * 4]
    lea     r11, [rel s2_xq]
    lea     rbp, [rel s2_xs]

    mov     rbx, rcx
    shr     rbx, 1
    mov     r13, rcx
    shr     r13, 4
    add     r13, rbx

    mov     rax, r8
    imul    rax, r13
    add     rdi, rax
    mov     r14, rcx

.row_lp:
    xorps   xmm7, xmm7
    xor     r15d, r15d

.grp64_lp:
    cmp     r15, r14
    jae     .row_end

    mov     rax, r15
    shr     rax, 1
    lea     r8, [rdi + rax]

    mov     rax, r15
    shr     rax, 4
    lea     r9, [rdi + rbx]
    add     r9, rax

    lea     r10, [r11 + r15]
    mov     rax, r15
    shr     rax, 3
    lea     rcx, [rbp + rax]

    movd    xmm6, [r9]
    pxor    xmm5, xmm5
    punpcklwd xmm6, xmm5
    movdqa  xmm4, xmm6
    pand    xmm4, [rel s2_h2f_8000]
    pxor    xmm6, xmm4
    pslld   xmm4, 16
    movdqa  xmm3, xmm6
    pand    xmm3, [rel s2_h2f_7c00]
    pcmpeqd xmm3, [rel s2_h2f_7c00]
    pand    xmm3, [rel s2_h2f_7f800000]
    pslld   xmm6, 13
    mulps   xmm6, [rel s2_h2f_2p112]
    por     xmm6, xmm3
    por     xmm6, xmm4

    movlps  xmm5, [rcx]
    mulps   xmm6, xmm5

    ; Carrega [r8] uma única vez: calcula par (xmm4) e ímpar (xmm5) em paralelo
    movdqu  xmm0, [r8]
    movdqu  xmm1, [r10]
    movdqa  xmm2, xmm0
    pand    xmm2, [rel s2_mask0f]
    pxor    xmm3, xmm3
    movdqa  xmm4, xmm2
    punpcklbw xmm4, xmm3
    psubw   xmm4, [rel s2_eight16]
    movdqa  xmm3, xmm1
    punpcklbw xmm3, xmm3
    psraw   xmm3, 8
    pmaddwd xmm4, xmm3

    pxor    xmm3, xmm3
    punpckhbw xmm2, xmm3
    psubw   xmm2, [rel s2_eight16]
    punpckhbw xmm1, xmm1
    psraw   xmm1, 8
    pmaddwd xmm2, xmm1
    paddd   xmm4, xmm2

    psrlw   xmm0, 4
    pand    xmm0, [rel s2_mask0f]
    movdqu  xmm1, [r10 + 32]
    pxor    xmm3, xmm3
    movdqa  xmm5, xmm0
    punpcklbw xmm5, xmm3
    psubw   xmm5, [rel s2_eight16]
    movdqa  xmm3, xmm1
    punpcklbw xmm3, xmm3
    psraw   xmm3, 8
    pmaddwd xmm5, xmm3

    pxor    xmm3, xmm3
    punpckhbw xmm0, xmm3
    psubw   xmm0, [rel s2_eight16]
    punpckhbw xmm1, xmm1
    psraw   xmm1, 8
    pmaddwd xmm0, xmm1
    paddd   xmm5, xmm0

    ; Carrega [r8 + 16] uma única vez e acumula nos 4 lanes de xmm4 e xmm5
    movdqu  xmm0, [r8 + 16]
    movdqu  xmm1, [r10 + 16]
    movdqa  xmm2, xmm0
    pand    xmm2, [rel s2_mask0f]
    pxor    xmm3, xmm3
    movdqa  xmm3, xmm2
    pxor    xmm2, xmm2
    punpcklbw xmm3, xmm2
    psubw   xmm3, [rel s2_eight16]
    movdqa  xmm2, xmm1
    punpcklbw xmm2, xmm2
    psraw   xmm2, 8
    pmaddwd xmm3, xmm2
    paddd   xmm4, xmm3

    movdqa  xmm2, xmm0
    pand    xmm2, [rel s2_mask0f]
    pxor    xmm3, xmm3
    punpckhbw xmm2, xmm3
    psubw   xmm2, [rel s2_eight16]
    punpckhbw xmm1, xmm1
    psraw   xmm1, 8
    pmaddwd xmm2, xmm1
    paddd   xmm4, xmm2

    psrlw   xmm0, 4
    pand    xmm0, [rel s2_mask0f]
    movdqu  xmm1, [r10 + 48]
    pxor    xmm2, xmm2
    movdqa  xmm3, xmm0
    punpcklbw xmm3, xmm2
    psubw   xmm3, [rel s2_eight16]
    movdqa  xmm2, xmm1
    punpcklbw xmm2, xmm2
    psraw   xmm2, 8
    pmaddwd xmm3, xmm2
    paddd   xmm5, xmm3

    pxor    xmm3, xmm3
    punpckhbw xmm0, xmm3
    psubw   xmm0, [rel s2_eight16]
    punpckhbw xmm1, xmm1
    psraw   xmm1, 8
    pmaddwd xmm0, xmm1
    paddd   xmm5, xmm0

    ; Acumulação paralela em 4 lanes float32 (128 bits cheios em xmm7)
    cvtdq2ps xmm4, xmm4
    cvtdq2ps xmm5, xmm5
    movaps  xmm0, xmm6
    shufps  xmm0, xmm0, 0x00
    mulps   xmm4, xmm0
    addps   xmm7, xmm4
    shufps  xmm6, xmm6, 0x55
    mulps   xmm5, xmm6
    addps   xmm7, xmm5

    add     r15, 64
    jmp     .grp64_lp

.row_end:
    ; Redução horizontal única das 4 pistas da linha
    movaps  xmm0, xmm7
    shufps  xmm0, xmm0, 0x4E
    addps   xmm7, xmm0
    movaps  xmm0, xmm7
    shufps  xmm0, xmm0, 0xB1
    addss   xmm7, xmm0
    movss   [rdx], xmm7
    add     rdx, 4
    add     rdi, r13
    dec     r12
    jnz     .row_lp

.done:
	movups  xmm6, [rsp]
	movups  xmm7, [rsp + 16]
	add     rsp, 32
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void sse2_matmul_q4_k_range(W rdi, x rsi, out rdx, K rcx, r0 r8, r1 r9)
; Q4_K (asm layout, wtype=2): K % 256 == 0, row_stride = (K >> 1) + (K >> 4)
; Super-block header (16B): [fp16 d][fp16 dmin][8 x (sc_lo | m_lo<<4)][u32 hi]
; ----------------------------------------------------------------------------
sse2_matmul_q4_k_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 160                    ; [0..31]=xmm6..7, [32..63]=sc[8], [64..95]=m[8], [96..159]=locals
    movups  [rsp], xmm6
    movups  [rsp + 16], xmm7

    mov     r12, r9
    sub     r12, r8                     ; rows_left
    jle     .q4k_done

    lea     rdx, [rdx + r8 * 4]         ; out_ptr
    mov     [rsp + 96], rcx             ; K
    mov     rbx, rcx
    shr     rbx, 1                      ; rbx = K >> 1 (offset dos headers de 16B)
    mov     r13, rcx
    shr     r13, 4
    add     r13, rbx                    ; row_stride = (K >> 1) + (K >> 4)

    mov     rax, r8
    imul    rax, r13
    add     rdi, rax                    ; row_ptr

.q4k_row_lp:
    mov     [rsp + 112], rdx            ; preserva out_ptr antes de edx ser usado em high_bits
    xorps   xmm7, xmm7                  ; acumulador da linha
    xor     r14d, r14d                  ; elem_col = 0 (avança de 256 em 256)

.q4k_sb_lp:
    cmp     r14, [rsp + 96]
    jae     .q4k_row_end

    ; Ponteiro para o header de 16B deste super-bloco: rdi + rbx + (r14 >> 4)
    mov     rax, r14
    shr     rax, 4
    lea     r9, [rdi + rbx]
    add     r9, rax

    ; 1. Converte fp16 d ([r9]) e fp16 dmin ([r9+2]) -> float32 (H2F4 oficial)
    movzx   eax, word [r9]
    movd    xmm6, eax
    movdqa  xmm4, xmm6
    pand    xmm4, [rel s2_h2f_8000]
    pxor    xmm6, xmm4
    pslld   xmm4, 16
    movdqa  xmm3, xmm6
    pand    xmm3, [rel s2_h2f_7c00]
    pcmpeqd xmm3, [rel s2_h2f_7c00]
    pand    xmm3, [rel s2_h2f_7f800000]
    pslld   xmm6, 13
    mulps   xmm6, [rel s2_h2f_2p112]
    por     xmm6, xmm3
    por     xmm6, xmm4
    movss   [rsp + 104], xmm6           ; float d

    movzx   eax, word [r9 + 2]
    movd    xmm6, eax
    movdqa  xmm4, xmm6
    pand    xmm4, [rel s2_h2f_8000]
    pxor    xmm6, xmm4
    pslld   xmm4, 16
    movdqa  xmm3, xmm6
    pand    xmm3, [rel s2_h2f_7c00]
    pcmpeqd xmm3, [rel s2_h2f_7c00]
    pand    xmm3, [rel s2_h2f_7f800000]
    pslld   xmm6, 13
    mulps   xmm6, [rel s2_h2f_2p112]
    por     xmm6, xmm3
    por     xmm6, xmm4
    movss   [rsp + 108], xmm6           ; float dmin

    ; 2. Extrai os 8 pares (d * sc_j) e (dmin * m_j) para [rsp+32..63] e [rsp+64..95]
    mov     edx, dword [r9 + 12]        ; u32 high_bits
    xor     ecx, ecx                    ; j = 0..7
.q4k_dec_scales:
    movzx   eax, byte [r9 + 4 + rcx]
    mov     r8d, eax
    and     r8d, 0x0F                   ; sc_lo
    shr     eax, 4                      ; m_lo

    lea     r10d, [ecx * 2]
    mov     r11d, edx
    push    rcx
    mov     cl, r10b
    shr     r11d, cl
    and     r11d, 3
    shl     r11d, 4
    or      r8d, r11d                   ; sc_j (0..63)

    add     cl, 16
    mov     r11d, edx
    shr     r11d, cl
    pop     rcx
    and     r11d, 3
    shl     r11d, 4
    or      eax, r11d                   ; m_j (0..63)

    cvtsi2ss xmm0, r8d
    mulss   xmm0, [rsp + 104]           ; d * sc_j
    movss   [rsp + 32 + rcx * 4], xmm0

    cvtsi2ss xmm1, eax
    mulss   xmm1, [rsp + 108]           ; dmin * m_j
    movss   [rsp + 64 + rcx * 4], xmm1

    inc     ecx
    cmp     ecx, 8
    jb      .q4k_dec_scales

    ; 3. Processa os 4 grupos de 32 bytes empacotados (8 blocos de 32 pesos)
    ; Ponteiro packed = rdi + (r14 >> 1)
    mov     rax, r14
    shr     rax, 1
    lea     r8, [rdi + rax]             ; r8 = packed group ptr (avança +32 por grupo)
    lea     r10, [rel s2_xq]
    add     r10, r14                    ; r10 = xq ptr (avança +64 por grupo)
    mov     rax, r14
    shr     rax, 3
    lea     r11, [rel s2_xs]
    add     r11, rax                    ; r11 = xs ptr (avança +8 por grupo)

    movdqa  xmm6, [rel s2_mask0f]
    xor     ecx, ecx                    ; g = 0..3

.q4k_grp_lp:
    ; Salva os 32B empacotados uma única vez em [rsp + 128..159] para reuso par/ímpar
    movdqu  xmm0, [r8]
    movdqu  xmm1, [r8 + 16]
    movdqu  [rsp + 128], xmm0
    movdqu  [rsp + 144], xmm1

    ; --- Bloco par (2*g): 4 lanes int32 paralelos em xmm4 (isum_q) e xmm5 (isum_x) ---
    pand    xmm0, xmm6                  ; q_lo[0..15]
    movdqu  xmm1, [r10]                 ; xq[0..15]

    pxor    xmm3, xmm3
    movdqa  xmm2, xmm0
    punpcklbw xmm2, xmm3
    movdqa  xmm3, xmm1
    punpcklbw xmm3, xmm3
    psraw   xmm3, 8
    movdqa  xmm4, xmm3
    pmaddwd xmm4, xmm2
    movdqa  xmm5, xmm3
    pmaddwd xmm5, [rel s2_one16]

    pxor    xmm3, xmm3
    punpckhbw xmm0, xmm3
    punpckhbw xmm1, xmm1
    psraw   xmm1, 8
    movdqa  xmm2, xmm1
    pmaddwd xmm2, xmm0
    paddd   xmm4, xmm2
    pmaddwd xmm1, [rel s2_one16]
    paddd   xmm5, xmm1

    movdqu  xmm0, [rsp + 144]
    pand    xmm0, xmm6                  ; q_lo[16..31]
    movdqu  xmm1, [r10 + 16]            ; xq[16..31]

    pxor    xmm3, xmm3
    movdqa  xmm2, xmm0
    punpcklbw xmm2, xmm3
    movdqa  xmm3, xmm1
    punpcklbw xmm3, xmm3
    psraw   xmm3, 8
    movdqa  xmm0, xmm3
    pmaddwd xmm0, xmm2
    paddd   xmm4, xmm0
    pmaddwd xmm3, [rel s2_one16]
    paddd   xmm5, xmm3

    pxor    xmm3, xmm3
    movdqu  xmm0, [rsp + 144]
    pand    xmm0, xmm6
    punpckhbw xmm0, xmm3
    punpckhbw xmm1, xmm1
    psraw   xmm1, 8
    movdqa  xmm2, xmm1
    pmaddwd xmm2, xmm0
    paddd   xmm4, xmm2
    pmaddwd xmm1, [rel s2_one16]
    paddd   xmm5, xmm1

    ; Acumula os 4 lanes em paralelo em xmm7 (sem redução horizontal no loop)
    cvtdq2ps xmm4, xmm4
    cvtdq2ps xmm5, xmm5
    lea     eax, [ecx * 2]              ; j = 2 * g
    movss   xmm0, [rsp + 32 + rax * 4]
    shufps  xmm0, xmm0, 0x00
    movss   xmm1, [rsp + 64 + rax * 4]
    shufps  xmm1, xmm1, 0x00
    mulps   xmm4, xmm0
    mulps   xmm5, xmm1
    subps   xmm4, xmm5
    movss   xmm0, [r11]
    shufps  xmm0, xmm0, 0x00
    mulps   xmm4, xmm0
    addps   xmm7, xmm4

    ; --- Bloco ímpar (2*g + 1): high nibbles reusando [rsp + 128..159] ---
    movdqu  xmm0, [rsp + 128]
    psrlw   xmm0, 4
    pand    xmm0, xmm6                  ; q_hi[0..15]
    movdqu  xmm1, [r10 + 32]            ; xq[32..47]

    pxor    xmm3, xmm3
    movdqa  xmm2, xmm0
    punpcklbw xmm2, xmm3
    movdqa  xmm3, xmm1
    punpcklbw xmm3, xmm3
    psraw   xmm3, 8
    movdqa  xmm4, xmm3
    pmaddwd xmm4, xmm2
    movdqa  xmm5, xmm3
    pmaddwd xmm5, [rel s2_one16]

    pxor    xmm3, xmm3
    punpckhbw xmm0, xmm3
    punpckhbw xmm1, xmm1
    psraw   xmm1, 8
    movdqa  xmm2, xmm1
    pmaddwd xmm2, xmm0
    paddd   xmm4, xmm2
    pmaddwd xmm1, [rel s2_one16]
    paddd   xmm5, xmm1

    movdqu  xmm0, [rsp + 144]
    psrlw   xmm0, 4
    pand    xmm0, xmm6                  ; q_hi[16..31]
    movdqu  xmm1, [r10 + 48]            ; xq[48..63]

    pxor    xmm3, xmm3
    movdqa  xmm2, xmm0
    punpcklbw xmm2, xmm3
    movdqa  xmm3, xmm1
    punpcklbw xmm3, xmm3
    psraw   xmm3, 8
    movdqa  xmm0, xmm3
    pmaddwd xmm0, xmm2
    paddd   xmm4, xmm0
    pmaddwd xmm3, [rel s2_one16]
    paddd   xmm5, xmm3

    pxor    xmm3, xmm3
    movdqu  xmm0, [rsp + 144]
    psrlw   xmm0, 4
    pand    xmm0, xmm6
    punpckhbw xmm0, xmm3
    punpckhbw xmm1, xmm1
    psraw   xmm1, 8
    movdqa  xmm2, xmm1
    pmaddwd xmm2, xmm0
    paddd   xmm4, xmm2
    pmaddwd xmm1, [rel s2_one16]
    paddd   xmm5, xmm1

    cvtdq2ps xmm4, xmm4
    cvtdq2ps xmm5, xmm5
    lea     eax, [ecx * 2 + 1]          ; j = 2 * g + 1
    movss   xmm0, [rsp + 32 + rax * 4]
    shufps  xmm0, xmm0, 0x00
    movss   xmm1, [rsp + 64 + rax * 4]
    shufps  xmm1, xmm1, 0x00
    mulps   xmm4, xmm0
    mulps   xmm5, xmm1
    subps   xmm4, xmm5
    movss   xmm0, [r11 + 4]
    shufps  xmm0, xmm0, 0x00
    mulps   xmm4, xmm0
    addps   xmm7, xmm4

    add     r8, 32
    add     r10, 64
    add     r11, 8
    inc     ecx
    cmp     ecx, 4
    jb      .q4k_grp_lp

    add     r14, 256
    jmp     .q4k_sb_lp

.q4k_row_end:
    ; Redução horizontal única das 4 pistas da linha
    movaps  xmm0, xmm7
    shufps  xmm0, xmm0, 0x4E
    addps   xmm7, xmm0
    movaps  xmm0, xmm7
    shufps  xmm0, xmm0, 0xB1
    addss   xmm7, xmm0
    mov     rdx, [rsp + 112]
    movss   [rdx], xmm7
    add     rdx, 4
    add     rdi, r13
    dec     r12
    jnz     .q4k_row_lp

.q4k_done:
    movups  xmm6, [rsp]
    movups  xmm7, [rsp + 16]
    add     rsp, 160
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .bss
alignb 16
s2_xq:          resb 16384
s2_xs:          resb 2048
q8b_xq:         resb 64
q8b_xs:         resb 64
q8b_out_stride: resq 1
