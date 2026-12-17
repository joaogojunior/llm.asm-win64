bits 64
default rel

%include "constants.inc"

extern g_ctx
extern q8b_n
extern q8_xq_ptr
extern q8_xs_ptr
extern matmul_q8_0_range_any

global win64_matmul_range_any

%ifndef SSE2
section .rodata
align 32
w64_one16:  times 16 dw 1
w64_mask0f: times 32 db 0x0F
w64_eight:  times 32 db 8

section .text

; ----------------------------------------------------------------------------
; win64_matmul_range_any(W rdi, x rsi, out rdx, K rcx, r0 r8, r1 r9)
; ----------------------------------------------------------------------------
win64_matmul_range_any:
%ifdef SSE2
    jmp     matmul_q8_0_range_any
%endif

    cmp     qword [rel q8b_n], 0
    jne     .upstream
    lea     rax, [rel g_ctx]
    cmp     rdi, [rax + CTX_LMHEAD_PTR]
    je      .check_embed
    cmp     dword [rax + CTX_Q4_LAYERS], 1
    je      win64_matmul_q4_0_2row
    jmp     .upstream
.check_embed:
    cmp     dword [rax + CTX_Q4_EMBED], 1
    je      win64_matmul_q4_0_2row
.upstream:
    jmp     matmul_q8_0_range_any

; ----------------------------------------------------------------------------
; win64_matmul_q4_0_2row(W rdi, x rsi, out rdx, K rcx, r0 r8, r1 r9)
; ----------------------------------------------------------------------------
win64_matmul_q4_0_2row:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40

    mov     rsi, r9
    sub     rsi, r8
    jle     .exit

    lea     rdx, [rdx + r8 * 4]
    vmovdqa ymm15, [rel w64_one16]
    vmovdqa ymm14, [rel w64_mask0f]
    vmovdqa ymm13, [rel w64_eight]
    mov     r11, [rel q8_xq_ptr]
    mov     rbp, [rel q8_xs_ptr]
    mov     [rsp + 0], rcx
    mov     rax, rcx
    and     rax, -128
    mov     [rsp + 8], rax
    mov     r14, rcx
    shr     r14, 4
    mov     rax, rcx
    shr     rax, 1
    mov     [rsp + 24], rax
    add     r14, rax
    mov     [rsp + 16], r14
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi

align 16
.row2:
    cmp     rsi, 2
    jb      .row1_check

    lea     r12, [rax + r14]
    lea     r13, [r12 + r14]
    mov     rcx, [rsp + 24]
    lea     r8,  [rax + rcx]
    lea     r15, [r12 + rcx]

    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    xor     ebx, ebx
    xor     r9d, r9d
    xor     r10d, r10d
    cmp     qword [rsp + 8], 0
    je      .row2_tail

align 16
.row2_blk4:
    prefetcht0 [r13 + r10]

    vmovdqa    ymm4,  [r11 + rbx]
    vmovdqa    ymm10, [r11 + rbx + 32]
    vpabsb     ymm5,  ymm4
    vpabsb     ymm11, ymm10
    vmovups    xmm8,  [rbp + r9 * 2]

    ; Row 0 Group A
    vmovq      xmm12, qword [r8 + r9]
    vcvtph2ps  xmm12, xmm12
    vmulps     xmm12, xmm12, xmm8
    vinsertf128 ymm12, ymm12, xmm12, 1

    vmovdqu    ymm6,  [rax + r10]
    vpsrlw     ymm7,  ymm6, 4
    vpand      ymm6,  ymm6, ymm14
    vpand      ymm7,  ymm7, ymm14
    vpsubb     ymm6,  ymm6, ymm13
    vpsubb     ymm7,  ymm7, ymm13
    vpsignb    ymm6,  ymm6, ymm4
    vpsignb    ymm7,  ymm7, ymm10
    vpmaddubsw ymm6,  ymm5, ymm6
    vpmaddubsw ymm7,  ymm11, ymm7
    vpmaddwd   ymm6,  ymm6, ymm15
    vpmaddwd   ymm7,  ymm7, ymm15
    vcvtdq2ps  ymm6,  ymm6
    vcvtdq2ps  ymm7,  ymm7
    vpermilps  ymm9,  ymm12, 0x00
    vfmadd231ps ymm0, ymm6, ymm9
    vpermilps  ymm9,  ymm12, 0x55
    vfmadd231ps ymm1, ymm7, ymm9

    ; Row 1 Group A
    vmovq      xmm12, qword [r15 + r9]
    vcvtph2ps  xmm12, xmm12
    vmulps     xmm12, xmm12, xmm8
    vinsertf128 ymm12, ymm12, xmm12, 1

    vmovdqu    ymm6,  [r12 + r10]
    vpsrlw     ymm7,  ymm6, 4
    vpand      ymm6,  ymm6, ymm14
    vpand      ymm7,  ymm7, ymm14
    vpsubb     ymm6,  ymm6, ymm13
    vpsubb     ymm7,  ymm7, ymm13
    vpsignb    ymm6,  ymm6, ymm4
    vpsignb    ymm7,  ymm7, ymm10
    vpmaddubsw ymm6,  ymm5, ymm6
    vpmaddubsw ymm7,  ymm11, ymm7
    vpmaddwd   ymm6,  ymm6, ymm15
    vpmaddwd   ymm7,  ymm7, ymm15
    vcvtdq2ps  ymm6,  ymm6
    vcvtdq2ps  ymm7,  ymm7
    vpermilps  ymm9,  ymm12, 0x00
    vfmadd231ps ymm2, ymm6, ymm9
    vpermilps  ymm9,  ymm12, 0x55
    vfmadd231ps ymm3, ymm7, ymm9

    ; Load second 64 activations for Group B
    vmovdqa    ymm4,  [r11 + rbx + 64]
    vmovdqa    ymm10, [r11 + rbx + 96]
    vpabsb     ymm5,  ymm4
    vpabsb     ymm11, ymm10

    ; Row 0 Group B
    vmovq      xmm12, qword [r8 + r9]
    vcvtph2ps  xmm12, xmm12
    vmulps     xmm12, xmm12, xmm8
    vinsertf128 ymm12, ymm12, xmm12, 1

    vmovdqu    ymm6,  [rax + r10 + 32]
    vpsrlw     ymm7,  ymm6, 4
    vpand      ymm6,  ymm6, ymm14
    vpand      ymm7,  ymm7, ymm14
    vpsubb     ymm6,  ymm6, ymm13
    vpsubb     ymm7,  ymm7, ymm13
    vpsignb    ymm6,  ymm6, ymm4
    vpsignb    ymm7,  ymm7, ymm10
    vpmaddubsw ymm6,  ymm5, ymm6
    vpmaddubsw ymm7,  ymm11, ymm7
    vpmaddwd   ymm6,  ymm6, ymm15
    vpmaddwd   ymm7,  ymm7, ymm15
    vcvtdq2ps  ymm6,  ymm6
    vcvtdq2ps  ymm7,  ymm7
    vpermilps  ymm9,  ymm12, 0xAA
    vfmadd231ps ymm0, ymm6, ymm9
    vpermilps  ymm9,  ymm12, 0xFF
    vfmadd231ps ymm1, ymm7, ymm9

    ; Row 1 Group B
    vmovq      xmm12, qword [r15 + r9]
    vcvtph2ps  xmm12, xmm12
    vmulps     xmm12, xmm12, xmm8
    vinsertf128 ymm12, ymm12, xmm12, 1

    vmovdqu    ymm6,  [r12 + r10 + 32]
    vpsrlw     ymm7,  ymm6, 4
    vpand      ymm6,  ymm6, ymm14
    vpand      ymm7,  ymm7, ymm14
    vpsubb     ymm6,  ymm6, ymm13
    vpsubb     ymm7,  ymm7, ymm13
    vpsignb    ymm6,  ymm6, ymm4
    vpsignb    ymm7,  ymm7, ymm10
    vpmaddubsw ymm6,  ymm5, ymm6
    vpmaddubsw ymm7,  ymm11, ymm7
    vpmaddwd   ymm6,  ymm6, ymm15
    vpmaddwd   ymm7,  ymm7, ymm15
    vcvtdq2ps  ymm6,  ymm6
    vcvtdq2ps  ymm7,  ymm7
    vpermilps  ymm9,  ymm12, 0xAA
    vfmadd231ps ymm2, ymm6, ymm9
    vpermilps  ymm9,  ymm12, 0xFF
    vfmadd231ps ymm3, ymm7, ymm9

    add     rbx, 128
    add     r9, 8
    add     r10, 64
    cmp     rbx, [rsp + 8]
    jb      .row2_blk4

.row2_tail:
    cmp     rbx, [rsp + 0]
    jae     .row2_red

    vmovdqa    ymm4,  [r11 + rbx]
    vmovdqa    ymm10, [r11 + rbx + 32]
    vpabsb     ymm5,  ymm4
    vpabsb     ymm11, ymm10
    vmovsd     xmm8,  qword [rbp + r9 * 2]

    vmovd      xmm12, dword [r8 + r9]
    vcvtph2ps  xmm12, xmm12
    vmulps     xmm12, xmm12, xmm8
    vinsertf128 ymm12, ymm12, xmm12, 1
    vmovdqu    ymm6,  [rax + r10]
    vpsrlw     ymm7,  ymm6, 4
    vpand      ymm6,  ymm6, ymm14
    vpand      ymm7,  ymm7, ymm14
    vpsubb     ymm6,  ymm6, ymm13
    vpsubb     ymm7,  ymm7, ymm13
    vpsignb    ymm6,  ymm6, ymm4
    vpsignb    ymm7,  ymm7, ymm10
    vpmaddubsw ymm6,  ymm5, ymm6
    vpmaddubsw ymm7,  ymm11, ymm7
    vpmaddwd   ymm6,  ymm6, ymm15
    vpmaddwd   ymm7,  ymm7, ymm15
    vcvtdq2ps  ymm6,  ymm6
    vcvtdq2ps  ymm7,  ymm7
    vpermilps  ymm9,  ymm12, 0x00
    vfmadd231ps ymm0, ymm6, ymm9
    vpermilps  ymm9,  ymm12, 0x55
    vfmadd231ps ymm1, ymm7, ymm9

    vmovd      xmm12, dword [r15 + r9]
    vcvtph2ps  xmm12, xmm12
    vmulps     xmm12, xmm12, xmm8
    vinsertf128 ymm12, ymm12, xmm12, 1
    vmovdqu    ymm6,  [r12 + r10]
    vpsrlw     ymm7,  ymm6, 4
    vpand      ymm6,  ymm6, ymm14
    vpand      ymm7,  ymm7, ymm14
    vpsubb     ymm6,  ymm6, ymm13
    vpsubb     ymm7,  ymm7, ymm13
    vpsignb    ymm6,  ymm6, ymm4
    vpsignb    ymm7,  ymm7, ymm10
    vpmaddubsw ymm6,  ymm5, ymm6
    vpmaddubsw ymm7,  ymm11, ymm7
    vpmaddwd   ymm6,  ymm6, ymm15
    vpmaddwd   ymm7,  ymm7, ymm15
    vcvtdq2ps  ymm6,  ymm6
    vcvtdq2ps  ymm7,  ymm7
    vpermilps  ymm9,  ymm12, 0x00
    vfmadd231ps ymm2, ymm6, ymm9
    vpermilps  ymm9,  ymm12, 0x55
    vfmadd231ps ymm3, ymm7, ymm9

    add     rbx, 64
    add     r9, 4
    add     r10, 32
    jmp     .row2_tail

.row2_red:
    vaddps  ymm0, ymm0, ymm1
    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
    vmovss  [rdx], xmm0

    vaddps  ymm2, ymm2, ymm3
    vhaddps ymm2, ymm2, ymm2
    vhaddps ymm2, ymm2, ymm2
    vextractf128 xmm3, ymm2, 1
    vaddss  xmm2, xmm2, xmm3
    vmovss  [rdx + 4], xmm2

    add     rdx, 8
    mov     rax, r13
    sub     rsi, 2
    jnz     .row2
    jmp     .exit

.row1_check:
    test    rsi, rsi
    jz      .exit
    mov     rcx, [rsp + 24]
    lea     r8,  [rax + rcx]
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    xor     ebx, ebx
    xor     r9d, r9d
    xor     r10d, r10d
    cmp     qword [rsp + 8], 0
    je      .row1_tail
.row1_blk4:
    vmovdqa    ymm4,  [r11 + rbx]
    vmovdqa    ymm10, [r11 + rbx + 32]
    vpabsb     ymm5,  ymm4
    vpabsb     ymm11, ymm10
    vmovups    xmm8,  [rbp + r9 * 2]
    vmovq      xmm12, qword [r8 + r9]
    vcvtph2ps  xmm12, xmm12
    vmulps     xmm12, xmm12, xmm8
    vinsertf128 ymm12, ymm12, xmm12, 1
    vmovdqu    ymm6,  [rax + r10]
    vpsrlw     ymm7,  ymm6, 4
    vpand      ymm6,  ymm6, ymm14
    vpand      ymm7,  ymm7, ymm14
    vpsubb     ymm6,  ymm6, ymm13
    vpsubb     ymm7,  ymm7, ymm13
    vpsignb    ymm6,  ymm6, ymm4
    vpsignb    ymm7,  ymm7, ymm10
    vpmaddubsw ymm6,  ymm5, ymm6
    vpmaddubsw ymm7,  ymm11, ymm7
    vpmaddwd   ymm6,  ymm6, ymm15
    vpmaddwd   ymm7,  ymm7, ymm15
    vcvtdq2ps  ymm6,  ymm6
    vcvtdq2ps  ymm7,  ymm7
    vpermilps  ymm9,  ymm12, 0x00
    vfmadd231ps ymm0, ymm6, ymm9
    vpermilps  ymm9,  ymm12, 0x55
    vfmadd231ps ymm1, ymm7, ymm9

    vmovdqa    ymm4,  [r11 + rbx + 64]
    vmovdqa    ymm10, [r11 + rbx + 96]
    vpabsb     ymm5,  ymm4
    vpabsb     ymm11, ymm10
    vmovq      xmm12, qword [r8 + r9]
    vcvtph2ps  xmm12, xmm12
    vmulps     xmm12, xmm12, xmm8
    vinsertf128 ymm12, ymm12, xmm12, 1
    vmovdqu    ymm6,  [rax + r10 + 32]
    vpsrlw     ymm7,  ymm6, 4
    vpand      ymm6,  ymm6, ymm14
    vpand      ymm7,  ymm7, ymm14
    vpsubb     ymm6,  ymm6, ymm13
    vpsubb     ymm7,  ymm7, ymm13
    vpsignb    ymm6,  ymm6, ymm4
    vpsignb    ymm7,  ymm7, ymm10
    vpmaddubsw ymm6,  ymm5, ymm6
    vpmaddubsw ymm7,  ymm11, ymm7
    vpmaddwd   ymm6,  ymm6, ymm15
    vpmaddwd   ymm7,  ymm7, ymm15
    vcvtdq2ps  ymm6,  ymm6
    vcvtdq2ps  ymm7,  ymm7
    vpermilps  ymm9,  ymm12, 0xAA
    vfmadd231ps ymm2, ymm6, ymm9
    vpermilps  ymm9,  ymm12, 0xFF
    vfmadd231ps ymm3, ymm7, ymm9

    add     rbx, 128
    add     r9, 8
    add     r10, 64
    cmp     rbx, [rsp + 8]
    jb      .row1_blk4

.row1_tail:
    cmp     rbx, [rsp + 0]
    jae     .row1_red
    vmovdqa    ymm4,  [r11 + rbx]
    vmovdqa    ymm10, [r11 + rbx + 32]
    vpabsb     ymm5,  ymm4
    vpabsb     ymm11, ymm10
    vmovsd     xmm8,  qword [rbp + r9 * 2]
    vmovd      xmm12, dword [r8 + r9]
    vcvtph2ps  xmm12, xmm12
    vmulps     xmm12, xmm12, xmm8
    vinsertf128 ymm12, ymm12, xmm12, 1
    vmovdqu    ymm6,  [rax + r10]
    vpsrlw     ymm7,  ymm6, 4
    vpand      ymm6,  ymm6, ymm14
    vpand      ymm7,  ymm7, ymm14
    vpsubb     ymm6,  ymm6, ymm13
    vpsubb     ymm7,  ymm7, ymm13
    vpsignb    ymm6,  ymm6, ymm4
    vpsignb    ymm7,  ymm7, ymm10
    vpmaddubsw ymm6,  ymm5, ymm6
    vpmaddubsw ymm7,  ymm11, ymm7
    vpmaddwd   ymm6,  ymm6, ymm15
    vpmaddwd   ymm7,  ymm7, ymm15
    vcvtdq2ps  ymm6,  ymm6
    vcvtdq2ps  ymm7,  ymm7
    vpermilps  ymm9,  ymm12, 0x00
    vfmadd231ps ymm0, ymm6, ymm9
    vpermilps  ymm9,  ymm12, 0x55
    vfmadd231ps ymm1, ymm7, ymm9
    add     rbx, 64
    add     r9, 4
    add     r10, 32
    jmp     .row1_tail

.row1_red:
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
    vmovss  [rdx], xmm0

.exit:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif
