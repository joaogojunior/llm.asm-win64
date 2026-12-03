; ============================================================================
; matmul.asm — High-throughput AVX2 + FMA + F16C Q8_0 matmul kernels (zero libc)
;
; Weight layout (per-row split Q8_0, block size = 32, int8 in [-127, 127]):
;   v2 (FP16 scales, HDR_FLAG_FP16_SCALES):
;     row_stride = K + (K / 32) * 2 = K + (K >> 4) bytes
;     [row + 0 .. row + K - 1]         : K int8 weights
;     [row + K .. row + row_stride - 1]: K/32 IEEE-754 fp16 block scales
;   v1 (FP32 scales, legacy):
;     row_stride = K + (K / 32) * 4 = K + (K >> 3) bytes
;     [row + 0 .. row + K - 1]         : K int8 weights
;     [row + K .. row + row_stride - 1]: K/32 fp32 block scales
;
; Compile-time modes:
;   FAST_Q8=1 (default): Q8_0 x Q8_0 INT8xINT8 AVX2 (vpabsb + vpsignb +
;                        vpmaddubsw + vpmaddwd + vcvtdq2ps + vfmadd231ps),
;                        1-row sequential 4-block (128B) unrolled with
;                        next-row software prefetch for max DRAM streaming BW.
;                        Auto-detects v1 (fp32) and v2 (fp16) scales.
;   FAST_Q8=0 (legacy) : Q8_0 x FP32 AVX2+FMA exact FP32-activation matmul,
;                        auto-detects v1 (fp32) and v2 (fp16) scales.
;
; Functions:
;   matmul_set_fp16   : (uint64 is_fp16)
;   quantize_x_q8_0   : (const float *x, uint64 K)  [FAST_Q8=1]
;   dequant_row_q8_0  : (const void *row_ptr, float *out, uint64 K)
;   matmul_q8_0_range : (const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
;   dot_f32_avx2      : (const float *a, const float *b, uint64 n) -> xmm0
;   saxpy_f32_avx2    : (float *dst, const float *src, uint64 n, float alpha)
; ============================================================================

bits 64
default rel

%ifndef FAST_Q8
%define FAST_Q8 1
%endif

%ifndef Q8_PREFETCH
%define Q8_PREFETCH prefetcht0
%endif

%define Q8_MAX_K 16384

section .text

global matmul_set_fp16
global matmul_set_q4

%if FAST_Q8
global quantize_x_q8_0
global quantize_x_q8_0_batch4
global matmul_q8_0_batch4_range
%endif
global dequant_row_q8_0
global matmul_q8_0_range
global dot_f32_avx2
global saxpy_f32_avx2

; ----------------------------------------------------------------------------
; void matmul_set_fp16(uint64 is_fp16)
; rdi = 0 for v1 FP32 scales, non-zero for v2 FP16 scales
; ----------------------------------------------------------------------------
matmul_set_fp16:
    xor     eax, eax
    test    rdi, rdi
    setnz   al
    mov     [rel g_fp16_scales], eax
    ret

matmul_set_q4:
    xor     eax, eax
    test    edi, edi
    setnz   al
    mov     [rel g_is_q4], eax
    ret

; ----------------------------------------------------------------------------
; void dequant_row_q8_0(const void *row_ptr, float *out, uint64 K)
; rdi = row_ptr, rsi = out, rdx = K (multiple of 32)
; Auto-detects v1 FP32 vs v2 FP16 scales via g_fp16_scales.
; ----------------------------------------------------------------------------
dequant_row_q8_0:
    lea     r8, [rdi + rdx]             ; scales_ptr = row_ptr + K
    mov     rcx, rdx
    shr     rcx, 5                      ; nb = K / 32
    mov     r11d, [rel g_fp16_scales]
    xor     eax, eax                    ; b = 0
.lp:
    cmp     rax, rcx
    jae     .done
    test    r11d, r11d
    jnz     .sc_f16
    vbroadcastss ymm4, [r8 + rax*4]     ; v1 fp32 scale[b]
    jmp     .sc_ok
.sc_f16:
    movzx   r10d, word [r8 + rax*2]     ; v2 fp16 scale[b]
    vmovd   xmm4, r10d
    vcvtph2ps xmm4, xmm4
    vbroadcastss ymm4, xmm4
.sc_ok:
    mov     r9, rax
    shl     r9, 5                       ; b * 32 (q offset)
    mov     r10, rax
    shl     r10, 7                      ; b * 128 (out offset)

    vpmovsxbd ymm0, qword [rdi + r9]
    vpmovsxbd ymm1, qword [rdi + r9 + 8]
    vpmovsxbd ymm2, qword [rdi + r9 + 16]
    vpmovsxbd ymm3, qword [rdi + r9 + 24]
    vcvtdq2ps ymm0, ymm0
    vcvtdq2ps ymm1, ymm1
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
    vmulps  ymm0, ymm0, ymm4
    vmulps  ymm1, ymm1, ymm4
    vmulps  ymm2, ymm2, ymm4
    vmulps  ymm3, ymm3, ymm4
    vmovups [rsi + r10], ymm0
    vmovups [rsi + r10 + 32], ymm1
    vmovups [rsi + r10 + 64], ymm2
    vmovups [rsi + r10 + 96], ymm3

    inc     rax
    jmp     .lp
.done:
    ret

%if FAST_Q8
; ----------------------------------------------------------------------------
; void quantize_x_q8_0(const float *x, uint64 K)
; rdi = x (f32), rsi = K (multiple of 32, <= Q8_MAX_K)
; Quantizes x into Q8_0 blocks of 32 ONCE before matmul dispatch:
;   q8_xq[0..K-1]  : int8 in [-127, 127] (32-byte aligned, fits in L1D!)
;   q8_xs[0..K/32] : float32 scale = max_abs / 127.0f
; ----------------------------------------------------------------------------
quantize_x_q8_0:
    mov     rcx, rsi
    shr     rcx, 5                      ; nb = K / 32
    lea     r9, [rel q8_xq]
    lea     r10, [rel q8_xs]

    vpbroadcastd ymm12, [rel q8_abs_mask]
    vmovss  xmm13, [rel q8_inv_127]
    vmovss  xmm14, [rel q8_f127]
    vxorps  xmm15, xmm15, xmm15
    vmovdqa ymm11, [rel q8_pack_perm]
    vpbroadcastb ymm10, [rel q8_min_i8]

    xor     eax, eax                    ; b = 0
    xor     r8d, r8d                    ; x byte offset (b * 128)
    xor     edx, edx                    ; xq byte offset (b * 32)
.qlp:
    cmp     rax, rcx
    jae     .qdone

    vmovups ymm0, [rdi + r8]
    vmovups ymm1, [rdi + r8 + 32]
    vmovups ymm2, [rdi + r8 + 64]
    vmovups ymm3, [rdi + r8 + 96]

    vandps  ymm4, ymm0, ymm12
    vandps  ymm5, ymm1, ymm12
    vandps  ymm6, ymm2, ymm12
    vandps  ymm7, ymm3, ymm12
    vmaxps  ymm4, ymm4, ymm5
    vmaxps  ymm6, ymm6, ymm7
    vmaxps  ymm4, ymm4, ymm6

    vextractf128 xmm5, ymm4, 1
    vmaxps  xmm4, xmm4, xmm5
    vshufps xmm5, xmm4, xmm4, 0x0E
    vmaxps  xmm4, xmm4, xmm5
    vshufps xmm5, xmm4, xmm4, 0x01
    vmaxss  xmm4, xmm4, xmm5            ; xmm4 = max_abs

    vmulss  xmm5, xmm4, xmm13           ; scale_x = max_abs / 127.0f
    vmovss  [r10 + rax*4], xmm5

    vxorps  xmm6, xmm6, xmm6            ; inv_scale = 0.0f if max_abs == 0
    vucomiss xmm4, xmm15
    jbe     .qinv_ok
    vdivss  xmm6, xmm14, xmm4           ; inv_scale = 127.0f / max_abs
.qinv_ok:
    vbroadcastss ymm6, xmm6

    vmulps  ymm0, ymm0, ymm6
    vmulps  ymm1, ymm1, ymm6
    vmulps  ymm2, ymm2, ymm6
    vmulps  ymm3, ymm3, ymm6

    vcvtps2dq ymm0, ymm0
    vcvtps2dq ymm1, ymm1
    vcvtps2dq ymm2, ymm2
    vcvtps2dq ymm3, ymm3

    vpackssdw ymm0, ymm0, ymm1
    vpackssdw ymm2, ymm2, ymm3
    vpacksswb ymm0, ymm0, ymm2
    vpermd  ymm0, ymm11, ymm0           ; restore exact linear [0..31] byte order
    vpmaxsb ymm0, ymm0, ymm10           ; clamp >= -127 (prevents -128 overflow)

    vmovdqa [r9 + rdx], ymm0            ; q8_xq[b*32 .. b*32+31]

    add     r8, 128
    add     rdx, 32
    inc     rax
    jmp     .qlp
.qdone:
    ret

; Macro: 1-row x 4-block (128 bytes = 2 cache lines) INT8xINT8 AVX2 body.
; Preconditions:
;   rax = w (current row), r8 = s_cur = w + K (scales of current row)
;   r11 = q8_xq, rbx = byte offset into weights (multiple of 128)
;   ymm0..ymm3 = 4 independent f32 accumulators (hides FMA latency!)
;   ymm12 = [s0*xs0, s1*xs1, s2*xs2, s3*xs3] duplicated in both 128b lanes
;   ymm15 = 16x int16(1)
; Prefetching [r8 + rbx] (= [w + K + rbx]) streams monotonically across both
; the current row's scales and the entire next row without jumping pages or
; resetting the CPU's L1/L2 hardware stream prefetcher.
%macro INT8_1ROW_4BLK 0
    Q8_PREFETCH [r8 + rbx]
    Q8_PREFETCH [r8 + rbx + 64]

    ; Blocks 0 & 1 (+0, +32)
    vmovdqa    ymm4,  [r11 + rbx]
    vmovdqa    ymm10, [r11 + rbx + 32]
    vpabsb     ymm5,  ymm4
    vpabsb     ymm11, ymm10
    vmovdqu    ymm6,  [rax + rbx]
    vmovdqu    ymm7,  [rax + rbx + 32]
    vpsignb    ymm6,  ymm6, ymm4
    vpsignb    ymm7,  ymm7, ymm10
    vpmaddubsw ymm6,  ymm5, ymm6
    vpmaddubsw ymm7,  ymm11, ymm7
    vpmaddwd   ymm6,  ymm6, ymm15
    vpmaddwd   ymm7,  ymm7, ymm15
    vcvtdq2ps  ymm6,  ymm6
    vcvtdq2ps  ymm7,  ymm7
    vpermilps  ymm8,  ymm12, 0x00
    vpermilps  ymm9,  ymm12, 0x55
    vfmadd231ps ymm0, ymm6, ymm8
    vfmadd231ps ymm1, ymm7, ymm9

    ; Blocks 2 & 3 (+64, +96)
    vmovdqa    ymm4,  [r11 + rbx + 64]
    vmovdqa    ymm10, [r11 + rbx + 96]
    vpabsb     ymm5,  ymm4
    vpabsb     ymm11, ymm10
    vmovdqu    ymm6,  [rax + rbx + 64]
    vmovdqu    ymm7,  [rax + rbx + 96]
    vpsignb    ymm6,  ymm6, ymm4
    vpsignb    ymm7,  ymm7, ymm10
    vpmaddubsw ymm6,  ymm5, ymm6
    vpmaddubsw ymm7,  ymm11, ymm7
    vpmaddwd   ymm6,  ymm6, ymm15
    vpmaddwd   ymm7,  ymm7, ymm15
    vcvtdq2ps  ymm6,  ymm6
    vcvtdq2ps  ymm7,  ymm7
    vpermilps  ymm8,  ymm12, 0xAA
    vpermilps  ymm9,  ymm12, 0xFF
    vfmadd231ps ymm2, ymm6, ymm8
    vfmadd231ps ymm3, ymm7, ymm9
%endmacro

; ----------------------------------------------------------------------------
; void matmul_q8_0_range(const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
; FAST_Q8=1: 1-row sequential 4-block (128B) unrolled AVX2 + FMA + F16C
; INT8xINT8 kernel with monotonic next-row software prefetch.
;   - Linear row-by-row memory traversal maximizes DRAM/L2 streaming BW
;   - 4 independent FP32 accumulators saturate Zen2/Haswell FMA & int pipes
;   - Zero stack accesses inside row/block loops
;   - 100% bit-for-bit identical per row for ANY partitioning (1T..64T)
; ----------------------------------------------------------------------------
matmul_q8_0_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     rsi, r9
    sub     rsi, r8                     ; rsi = rows_left = r1 - r0
    jle     .exit

    lea     rdx, [rdx + r8 * 4]         ; rdx = out_ptr = out + r0 * 4
    vpbroadcastw ymm15, [rel q8_one16]  ; 16x int16(1)
    lea     r11, [rel q8_xq]
    lea     rbp, [rel q8_xs]
    mov     r15, rcx                    ; r15 = K
    mov     r13, rcx
    and     r13, -128                   ; r13 = K_128 = K & ~127

    cmp     dword [rel g_is_q4], 0
    jne     .fast_q4

    cmp     dword [rel g_fp16_scales], 0
    jne     .fast_fp16

    ; ========================================================================
    ; FAST_Q8=1, v1 FP32 scales: row_stride = K + (K >> 3)
    ; ========================================================================
    mov     r14, rcx
    shr     r14, 3
    add     r14, rcx                    ; r14 = row_stride
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi                    ; rax = w_cur = W + r0 * row_stride

align 16
.row_f32:
    lea     r12, [rax + r14]            ; r12 = w_next
    lea     r8,  [rax + r15]            ; r8  = s_cur (fp32)

    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    xor     ebx, ebx                    ; b_q: 0, 128, ...
    xor     r9d, r9d                    ; b_s: 0, 16, ... (fp32 scale & xs offset)
    test    r13, r13
    jz      .tail_f32

align 16
.blk4_f32:
    vmovups    xmm12, [r8 + r9]         ; 4x fp32 scale_w
    vmulps     xmm12, xmm12, [rbp + r9] ; * 4x fp32 scale_x
    vinsertf128 ymm12, ymm12, xmm12, 1

    INT8_1ROW_4BLK

    add     rbx, 128
    add     r9, 16
    cmp     rbx, r13
    jb      .blk4_f32

.tail_f32:
    cmp     rbx, r15
    jae     .red_f32
    vmovdqa    ymm4, [r11 + rbx]
    vpabsb     ymm5, ymm4
    vmovdqu    ymm6, [rax + rbx]
    vpsignb    ymm6, ymm6, ymm4
    vpmaddubsw ymm6, ymm5, ymm6
    vpmaddwd   ymm6, ymm6, ymm15
    vcvtdq2ps  ymm6, ymm6
    vmovss     xmm8, [r8 + r9]
    vmulss     xmm8, xmm8, [rbp + r9]
    vbroadcastss ymm8, xmm8
    vfmadd231ps ymm0, ymm6, ymm8
    add     rbx, 32
    add     r9, 4
    jmp     .tail_f32

.red_f32:
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
    vmovss  [rdx], xmm0
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row_f32
    jmp     .exit

    ; ========================================================================
    ; FAST_Q8=1, v2 FP16 scales: row_stride = K + (K >> 4)
    ; ========================================================================
.fast_fp16:
    mov     r14, rcx
    shr     r14, 4
    add     r14, rcx                    ; r14 = row_stride
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi                    ; rax = w_cur = W + r0 * row_stride

align 16
.row_f16:
    lea     r12, [rax + r14]            ; r12 = w_next
    lea     r8,  [rax + r15]            ; r8  = s_cur (fp16)

    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    xor     ebx, ebx                    ; b_q: 0, 128, ...
    xor     r9d, r9d                    ; b_s: 0, 8, ... (fp16 scale offset; xs = r9*2)
    test    r13, r13
    jz      .tail_f16

align 16
.blk4_f16:
    vmovq      xmm12, qword [r8 + r9]   ; 4x fp16 scale_w
    vcvtph2ps  xmm12, xmm12             ; -> 4x fp32
    vmulps     xmm12, xmm12, [rbp + r9*2] ; * 4x fp32 scale_x
    vinsertf128 ymm12, ymm12, xmm12, 1

    INT8_1ROW_4BLK

    add     rbx, 128
    add     r9, 8
    cmp     rbx, r13
    jb      .blk4_f16

.tail_f16:
    cmp     rbx, r15
    jae     .red_f16
    vmovdqa    ymm4, [r11 + rbx]
    vpabsb     ymm5, ymm4
    vmovdqu    ymm6, [rax + rbx]
    vpsignb    ymm6, ymm6, ymm4
    vpmaddubsw ymm6, ymm5, ymm6
    vpmaddwd   ymm6, ymm6, ymm15
    vcvtdq2ps  ymm6, ymm6
    movzx      ecx, word [r8 + r9]
    vmovd      xmm8, ecx
    vcvtph2ps  xmm8, xmm8
    vmulss     xmm8, xmm8, [rbp + r9*2]
    vbroadcastss ymm8, xmm8
    vfmadd231ps ymm0, ymm6, ymm8
    add     rbx, 32
    add     r9, 2
    jmp     .tail_f16

.red_f16:
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
    vmovss  [rdx], xmm0
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row_f16

    ; ========================================================================
    ; FAST_Q8=1, Q4_0 packed 64 weights per 32B YMM load + 2-row unroll
    ; ========================================================================
.fast_q4:
    mov     r14, rcx
    shr     r14, 1                      ; K / 2
    mov     rax, rcx
    shr     rax, 4                      ; K / 16
    add     r14, rax                    ; r14 = row_stride_q4 = (K>>1) + (K>>4)
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi                    ; rax = w_cur (row 0)
    mov     r10, r15
    shr     r10, 1                      ; r10 = K / 2 (offset das escalas fp16)
    vmovdqu ymm14, [rel q4_mask_0f]
    vmovdqu ymm13, [rel q4_bias_8]

align 16
.row2_q4:
    cmp     rsi, 2
    jb      .row1_q4

    lea     r12, [rax + r14]            ; r12 = w_row1
    lea     r8,  [rax + r10]            ; r8  = s_row0
    lea     rcx, [r12 + r10]            ; rcx = s_row1

    vxorps  ymm0, ymm0, ymm0            ; acumulador row 0
    vxorps  ymm1, ymm1, ymm1            ; acumulador row 1
    xor     ebx, ebx                    ; b_x = 0, 64, 128, ... (offset em q8_xq)
    xor     r9d, r9d                    ; b_idx = 0, 2, 4, ... (par de blocos)

align 16
.blk64_row2:
    Q8_PREFETCH [r8 + r9*2]
    Q8_PREFETCH [rcx + r9*2]

    ; Carrega x quantizado (2 blocos = 64 bytes) uma unica vez para ambas as linhas
    vmovdqu ymm2, [r11 + rbx]           ; x bloco 0 (32 int8)
    vmovdqu ymm3, [r11 + rbx + 32]      ; x bloco 1 (32 int8)
    vpabsb  ymm9, ymm2                  ; |x0|
    vpabsb  ymm10, ymm3                 ; |x1|

    ; Escalas de x para os 2 blocos (2x fp32)
    vmovq   xmm11, qword [rbp + r9*4]   ; [xs0, xs1]

    ; --- ROW 0: carrega 32 bytes = 64 pesos de 4 bits de uma unica vez ---
    mov     rdi, rbx
    shr     rdi, 1                      ; offset q4 = b_x / 2 (32 bytes = 64 pesos)
    vmovdqu ymm6, [rax + rdi]           ; 32 bytes = 64 pesos Q4
    vextracti128 xmm7, ymm6, 1          ; 16 bytes do bloco 1 -> lane baixa

    ; Desempacota bloco 0 (lane baixa de ymm6 -> 32 int8 em [-8..+7])
    vinserti128 ymm4, ymm6, xmm6, 1
    vpsrlw  ymm5, ymm4, 4
    vpblendd ymm4, ymm4, ymm5, 0xF0
    vpand   ymm4, ymm4, ymm14
    vpsubb  ymm4, ymm4, ymm13

    ; Desempacota bloco 1 (xmm7 -> 32 int8 em [-8..+7])
    vinserti128 ymm6, ymm7, xmm7, 1
    vpsrlw  ymm5, ymm6, 4
    vpblendd ymm6, ymm6, ymm5, 0xF0
    vpand   ymm6, ymm6, ymm14
    vpsubb  ymm6, ymm6, ymm13

    ; Carrega 2 escalas FP16 de row 0 de uma vez (dword = 2x fp16)
    mov     edi, dword [r8 + r9*2]
    vmovd   xmm8, edi
    vcvtph2ps xmm8, xmm8
    vmulps  xmm8, xmm8, xmm11           ; [s0_row0 * xs0, s1_row0 * xs1]

    ; Dot bloco 0 (row 0)
    vpsignb    ymm4, ymm4, ymm2
    vpmaddubsw ymm4, ymm9, ymm4
    vpmaddwd   ymm4, ymm4, ymm15
    vcvtdq2ps  ymm4, ymm4
    vbroadcastss ymm5, xmm8
    vfmadd231ps ymm0, ymm4, ymm5

    ; Dot bloco 1 (row 0)
    vpsignb    ymm6, ymm6, ymm3
    vpmaddubsw ymm6, ymm10, ymm6
    vpmaddwd   ymm6, ymm6, ymm15
    vcvtdq2ps  ymm6, ymm6
    vshufps    xmm5, xmm8, xmm8, 0x55
    vinsertf128 ymm5, ymm5, xmm5, 1
    vfmadd231ps ymm0, ymm6, ymm5

    ; --- ROW 1: carrega 32 bytes = 64 pesos de 4 bits de uma unica vez ---
    mov     rdi, rbx
    shr     rdi, 1
    vmovdqu ymm6, [r12 + rdi]           ; 32 bytes = 64 pesos Q4
    vextracti128 xmm7, ymm6, 1

    vinserti128 ymm4, ymm6, xmm6, 1
    vpsrlw  ymm5, ymm4, 4
    vpblendd ymm4, ymm4, ymm5, 0xF0
    vpand   ymm4, ymm4, ymm14
    vpsubb  ymm4, ymm4, ymm13

    vinserti128 ymm6, ymm7, xmm7, 1
    vpsrlw  ymm5, ymm6, 4
    vpblendd ymm6, ymm6, ymm5, 0xF0
    vpand   ymm6, ymm6, ymm14
    vpsubb  ymm6, ymm6, ymm13

    mov     edi, dword [rcx + r9*2]
    vmovd   xmm8, edi
    vcvtph2ps xmm8, xmm8
    vmulps  xmm8, xmm8, xmm11

    vpsignb    ymm4, ymm4, ymm2
    vpmaddubsw ymm4, ymm9, ymm4
    vpmaddwd   ymm4, ymm4, ymm15
    vcvtdq2ps  ymm4, ymm4
    vbroadcastss ymm5, xmm8
    vfmadd231ps ymm1, ymm4, ymm5

    vpsignb    ymm6, ymm6, ymm3
    vpmaddubsw ymm6, ymm10, ymm6
    vpmaddwd   ymm6, ymm6, ymm15
    vcvtdq2ps  ymm6, ymm6
    vshufps    xmm5, xmm8, xmm8, 0x55
    vinsertf128 ymm5, ymm5, xmm5, 1
    vfmadd231ps ymm1, ymm6, ymm5

    add     rbx, 64
    add     r9, 2
    cmp     rbx, r15
    jb      .blk64_row2

    ; Reducao horizontal fundida para row 0 (ymm0) e row 1 (ymm1)
    vhaddps ymm0, ymm0, ymm1
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm2, ymm0, 1
    vaddps  xmm0, xmm0, xmm2
    vmovlps qword [rdx], xmm0           ; grava [out_row0, out_row1] juntos
    add     rdx, 8

    lea     rax, [r12 + r14]            ; avanca 2 linhas
    sub     rsi, 2
    jnz     .row2_q4
    jmp     .exit

align 16
.row1_q4:
    test    rsi, rsi
    jz      .exit
    lea     r12, [rax + r14]
    lea     r8,  [rax + r10]
    vxorps  ymm0, ymm0, ymm0
    xor     ebx, ebx
    xor     r9d, r9d

align 16
.blk_q4_rem:
    mov     rcx, rbx
    shr     rcx, 1
    vmovdqu xmm6, [rax + rcx]
    vinserti128 ymm6, ymm6, xmm6, 1
    vpsrlw  ymm7, ymm6, 4
    vpblendd ymm6, ymm6, ymm7, 0xF0
    vpand   ymm6, ymm6, ymm14
    vpsubb  ymm6, ymm6, ymm13

    vmovdqu    ymm4, [r11 + rbx]
    vpabsb     ymm5, ymm4
    vpsignb    ymm6, ymm6, ymm4
    vpmaddubsw ymm6, ymm5, ymm6
    vpmaddwd   ymm6, ymm6, ymm15
    vcvtdq2ps  ymm6, ymm6

    movzx   ecx, word [r8 + r9*2]
    vmovd   xmm8, ecx
    vcvtph2ps xmm8, xmm8
    vmulss  xmm8, xmm8, [rbp + r9*4]
    vbroadcastss ymm8, xmm8
    vfmadd231ps ymm0, ymm6, ymm8

    add     rbx, 32
    inc     r9
    cmp     rbx, r15
    jb      .blk_q4_rem

    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
    vmovss  [rdx], xmm0
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row1_q4

.exit:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret


; ----------------------------------------------------------------------------
; void quantize_x_q8_0_batch4(const float *x0..x3 in rdi, rsi, rdx, rcx, uint64 K in r8)
; Quantizes 4 activation vectors into q8_xq_b4[slot*Q8_MAX_K] & q8_xs_b4[slot*(Q8_MAX_K/8)]
; ----------------------------------------------------------------------------
quantize_x_q8_0_batch4:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40

    mov     [rsp + 0],  rdi
    mov     [rsp + 8],  rsi
    mov     [rsp + 16], rdx
    mov     [rsp + 24], rcx
    mov     r15, r8                     ; K

    xor     r14d, r14d                  ; slot = 0..3
.slot_lp:
    cmp     r14, 4
    jae     .b4_qdone

    mov     rdi, [rsp + r14*8]          ; x_slot
    mov     rcx, r15
    shr     rcx, 5                      ; nb = K / 32

    mov     rax, r14
    imul    rax, Q8_MAX_K
    lea     r9,  [rel q8_xq_b4]
    add     r9,  rax

    mov     rax, r14
    imul    rax, (Q8_MAX_K / 32) * 4
    lea     r10, [rel q8_xs_b4]
    add     r10, rax

    vpbroadcastd ymm12, [rel q8_abs_mask]
    vmovss  xmm13, [rel q8_inv_127]
    vmovss  xmm14, [rel q8_f127]
    vxorps  xmm15, xmm15, xmm15
    vmovdqu ymm11, [rel q8_pack_perm]
    vpbroadcastb ymm10, [rel q8_min_i8]

    xor     eax, eax
    xor     r8d, r8d
    xor     edx, edx
.qlp4:
    cmp     rax, rcx
    jae     .next_slot

    vmovups ymm0, [rdi + r8]
    vmovups ymm1, [rdi + r8 + 32]
    vmovups ymm2, [rdi + r8 + 64]
    vmovups ymm3, [rdi + r8 + 96]

    vandps  ymm4, ymm0, ymm12
    vandps  ymm5, ymm1, ymm12
    vandps  ymm6, ymm2, ymm12
    vandps  ymm7, ymm3, ymm12
    vmaxps  ymm4, ymm4, ymm5
    vmaxps  ymm6, ymm6, ymm7
    vmaxps  ymm4, ymm4, ymm6

    vextractf128 xmm5, ymm4, 1
    vmaxps  xmm4, xmm4, xmm5
    vshufps xmm5, xmm4, xmm4, 0x0E
    vmaxps  xmm4, xmm4, xmm5
    vshufps xmm5, xmm4, xmm4, 0x01
    vmaxss  xmm4, xmm4, xmm5

    vmulss  xmm5, xmm4, xmm13
    vmovss  [r10 + rax*4], xmm5

    vxorps  xmm6, xmm6, xmm6
    vucomiss xmm4, xmm15
    jbe     .qinv4_ok
    vdivss  xmm6, xmm14, xmm4
.qinv4_ok:
    vbroadcastss ymm6, xmm6

    vmulps  ymm0, ymm0, ymm6
    vmulps  ymm1, ymm1, ymm6
    vmulps  ymm2, ymm2, ymm6
    vmulps  ymm3, ymm3, ymm6

    vcvtps2dq ymm0, ymm0
    vcvtps2dq ymm1, ymm1
    vcvtps2dq ymm2, ymm2
    vcvtps2dq ymm3, ymm3

    vpackssdw ymm0, ymm0, ymm1
    vpackssdw ymm2, ymm2, ymm3
    vpacksswb ymm0, ymm0, ymm2
    vpermd  ymm0, ymm11, ymm0
    vpmaxsb ymm0, ymm0, ymm10

	vmovdqu [r9 + rdx], ymm0

    add     r8, 128
    add     rdx, 32
    inc     rax
    jmp     .qlp4

.next_slot:
    inc     r14
    jmp     .slot_lp

.b4_qdone:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void matmul_q8_0_batch4_range(const void *W, float **outs4, uint64 K, uint64 r0, uint64 r1)
; rdi = W, rsi = float *outs[4], rdx = K, rcx = r0, r8 = r1
; Reads each weight row W[r] ONCE from DRAM and computes dot products for all 4 tokens!
; ----------------------------------------------------------------------------
matmul_q8_0_batch4_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56
    ; [rsp + 0..24] = out0..out3 pointers (+ r0*4)
    ; [rsp + 32]    = rows_left (r1 - r0)
    ; [rsp + 40]    = is_fp16

    mov     rax, r8
    sub     rax, rcx
    jle     .b4_exit
    mov     [rsp + 32], rax

    mov     rax, [rsi + 0]
    lea     rax, [rax + rcx*4]
    mov     [rsp + 0], rax
    mov     rax, [rsi + 8]
    lea     rax, [rax + rcx*4]
    mov     [rsp + 8], rax
    mov     rax, [rsi + 16]
    lea     rax, [rax + rcx*4]
    mov     [rsp + 16], rax
    mov     rax, [rsi + 24]
    lea     rax, [rax + rcx*4]
    mov     [rsp + 24], rax

    mov     r15, rdx                    ; K
	
	cmp     dword [rel g_is_q4], 0
    jne     .b4_fast_q4

    mov     eax, [rel g_fp16_scales]
    mov     [rsp + 40], eax

    mov     r14, r15
    test    eax, eax
    jnz     .b4_st16
    shr     r14, 3
    jmp     .b4_st_ok
.b4_st16:
    shr     r14, 4
.b4_st_ok:
    add     r14, r15                    ; r14 = row_stride
    mov     rax, rcx
    imul    rax, r14
    add     rax, rdi                    ; rax = w_cur

    vpbroadcastw ymm15, [rel q8_one16]
    lea     r10, [rel q8_xq_b4]
    lea     r11, [rel q8_xs_b4]

align 16
.b4_row_lp:
    lea     r12, [rax + r14]            ; w_next
    lea     r8,  [rax + r15]            ; s_cur

    vxorps  ymm0, ymm0, ymm0            ; acc token 0
    vxorps  ymm1, ymm1, ymm1            ; acc token 1
    vxorps  ymm2, ymm2, ymm2            ; acc token 2
    vxorps  ymm3, ymm3, ymm3            ; acc token 3

    xor     ebx, ebx                    ; b_q = 0, 32, 64, ...
    xor     r9d, r9d                    ; b_idx = 0, 1, 2, ...

align 16
.b4_blk_lp:
    Q8_PREFETCH [r8 + rbx]
    vmovdqu ymm4, [rax + rbx]

    cmp     dword [rsp + 40], 0
    jne     .b4_load_f16
    vmovss  xmm12, [r8 + r9*4]
    jmp     .b4_wscale_ok
.b4_load_f16:
    movzx   ecx, word [r8 + r9*2]
    vmovd   xmm12, ecx
    vcvtph2ps xmm12, xmm12
.b4_wscale_ok:

    ; --- Token 0 ---
	vmovdqu     ymm5, [r10 + rbx]
    vpabsb      ymm6, ymm5
    vpsignb     ymm7, ymm4, ymm5
    vpmaddubsw  ymm7, ymm6, ymm7
    vpmaddwd    ymm7, ymm7, ymm15
    vcvtdq2ps   ymm7, ymm7
    vmulss      xmm8, xmm12, [r11 + r9*4]
    vbroadcastss ymm8, xmm8
    vfmadd231ps ymm0, ymm7, ymm8

    ; --- Token 1 ---
	vmovdqu     ymm5, [r10 + rbx + 16384]
    vpabsb      ymm6, ymm5
    vpsignb     ymm7, ymm4, ymm5
    vpmaddubsw  ymm7, ymm6, ymm7
    vpmaddwd    ymm7, ymm7, ymm15
    vcvtdq2ps   ymm7, ymm7
    vmulss      xmm8, xmm12, [r11 + r9*4 + 2048]
    vbroadcastss ymm8, xmm8
    vfmadd231ps ymm1, ymm7, ymm8

    ; --- Token 2 ---
    vmovdqu      ymm5, [r10 + rbx + 32768]
    vpabsb       ymm6, ymm5
    vpsignb      ymm7, ymm4, ymm5
    vpmaddubsw   ymm7, ymm6, ymm7
    vpmaddwd     ymm7, ymm7, ymm15
    vcvtdq2ps    ymm7, ymm7
    vmulss       xmm8, xmm12, [r11 + r9*4 + 4096]
    vbroadcastss ymm8, xmm8
    vfmadd231ps  ymm2, ymm7, ymm8

    ; --- Token 3 ---
	vmovdqu     ymm5, [r10 + rbx + 49152]
    vpabsb      ymm6, ymm5
    vpsignb     ymm7, ymm4, ymm5
    vpmaddubsw  ymm7, ymm6, ymm7
    vpmaddwd    ymm7, ymm7, ymm15
    vcvtdq2ps   ymm7, ymm7
    vmulss      xmm8, xmm12, [r11 + r9*4 + 6144]
    vbroadcastss ymm8, xmm8
    vfmadd231ps ymm3, ymm7, ymm8

    add     rbx, 32
    inc     r9
    cmp     rbx, r15
    jb      .b4_blk_lp

    ; Horizontal reduce all 4 tokens and store
    vhaddps ymm0, ymm0, ymm1            ; [t0_01, t0_23, t1_01, t1_23 | ...]
    vhaddps ymm2, ymm2, ymm3            ; [t2_01, t2_23, t3_01, t3_23 | ...]
    vhaddps ymm0, ymm0, ymm2            ; [t0_lo, t1_lo, t2_lo, t3_lo | t0_hi, t1_hi, t2_hi, t3_hi]
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1            ; xmm0 = [sum_t0, sum_t1, sum_t2, sum_t3]!

    mov     rcx, [rsp + 0]
    vmovss  [rcx], xmm0
    add     qword [rsp + 0], 4

    mov     rcx, [rsp + 8]
    vextractps [rcx], xmm0, 1
    add     qword [rsp + 8], 4

    mov     rcx, [rsp + 16]
    vextractps [rcx], xmm0, 2
    add     qword [rsp + 16], 4

    mov     rcx, [rsp + 24]
    vextractps [rcx], xmm0, 3
    add     qword [rsp + 24], 4

    mov     rax, r12
    dec     qword [rsp + 32]
    jnz     .b4_row_lp

    jmp     .b4_exit

.b4_fast_q4:
    mov     r14, r15
    shr     r14, 1
    mov     rax, r15
    shr     rax, 4
    add     r14, rax                    ; row_stride_q4 = (K>>1) + (K>>4)
    mov     rax, rcx
    imul    rax, r14
    add     rax, rdi                    ; w_cur
    mov     [rsp + 48], rax

    vpbroadcastw ymm15, [rel q8_one16]
    lea     r10, [rel q8_xq_b4]
    lea     r11, [rel q8_xs_b4]
    vmovdqu ymm14, [rel q4_mask_0f]
    vmovdqu ymm13, [rel q4_bias_8]

align 16
.b4_q4_row:
    mov     rax, [rsp + 48]
    lea     r12, [rax + r14]
    mov     [rsp + 48], r12
    mov     r8,  r15
    shr     r8,  1
    add     r8,  rax                    ; s_cur = w_cur + K/2

    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3

    xor     ebx, ebx                    ; b_x = 0, 64, 128, ...
    xor     r9d, r9d                    ; b_idx = 0, 2, 4, ...

align 16
.b4_q4_blk:
    Q8_PREFETCH [r8 + r9*2]

    ; Carrega 32 bytes = 64 pesos Q4 de uma unica vez!
    mov     rcx, rbx
    shr     rcx, 1
    vmovdqu ymm4, [rax + rcx]           ; 32 bytes = bloco 0 (lo 16B) + bloco 1 (hi 16B)
    vextracti128 xmm9, ymm4, 1          ; 16 bytes do bloco 1 -> lane baixa de xmm9

    ; Desempacota bloco 0 -> ymm4 (32 int8 [-8..+7])
    vinserti128 ymm4, ymm4, xmm4, 1
    vpsrlw  ymm7, ymm4, 4
    vpblendd ymm4, ymm4, ymm7, 0xF0
    vpand   ymm4, ymm4, ymm14
    vpsubb  ymm4, ymm4, ymm13

    ; Desempacota bloco 1 -> ymm9 (32 int8 [-8..+7])
    vinserti128 ymm9, ymm9, xmm9, 1
    vpsrlw  ymm7, ymm9, 4
    vpblendd ymm9, ymm9, ymm7, 0xF0
    vpand   ymm9, ymm9, ymm14
    vpsubb  ymm9, ymm9, ymm13

    ; Converte 2 escalas FP16 de uma unica vez -> xmm12 = [s0, s1, 0, 0]
    mov     ecx, dword [r8 + r9*2]
    vmovd   xmm12, ecx
    vcvtph2ps xmm12, xmm12
    ;vshufps xmm13_tmp, xmm12, xmm12, 0x55 ; s1 em lane 0 (usaremos xmm12 diretamente abaixo)

    ; --- Token 0 (bloco 0 + bloco 1) ---
    vmovq       xmm10, qword [r11 + r9*4]
    vmulps      xmm10, xmm10, xmm12     ; [s0*xs0_t0, s1*xs1_t0]

    vmovdqu     ymm5, [r10 + rbx]
    vpabsb      ymm6, ymm5
    vpsignb     ymm7, ymm4, ymm5
    vpmaddubsw  ymm7, ymm6, ymm7
    vpmaddwd    ymm7, ymm7, ymm15
    vcvtdq2ps   ymm7, ymm7
    vbroadcastss ymm8, xmm10
    vfmadd231ps ymm0, ymm7, ymm8

    vmovdqu     ymm5, [r10 + rbx + 32]
    vpabsb      ymm6, ymm5
    vpsignb     ymm7, ymm9, ymm5
    vpmaddubsw  ymm7, ymm6, ymm7
    vpmaddwd    ymm7, ymm7, ymm15
    vcvtdq2ps   ymm7, ymm7
    vshufps     xmm8, xmm10, xmm10, 0x55
    vinsertf128 ymm8, ymm8, xmm8, 1
    vfmadd231ps ymm0, ymm7, ymm8

    ; --- Token 1 (bloco 0 + bloco 1) ---
    vmovq       xmm10, qword [r11 + r9*4 + 2048]
    vmulps      xmm10, xmm10, xmm12

    vmovdqu     ymm5, [r10 + rbx + 16384]
    vpabsb      ymm6, ymm5
    vpsignb     ymm7, ymm4, ymm5
    vpmaddubsw  ymm7, ymm6, ymm7
    vpmaddwd    ymm7, ymm7, ymm15
    vcvtdq2ps   ymm7, ymm7
    vbroadcastss ymm8, xmm10
    vfmadd231ps ymm1, ymm7, ymm8

    vmovdqu     ymm5, [r10 + rbx + 16384 + 32]
    vpabsb      ymm6, ymm5
    vpsignb     ymm7, ymm9, ymm5
    vpmaddubsw  ymm7, ymm6, ymm7
    vpmaddwd    ymm7, ymm7, ymm15
    vcvtdq2ps   ymm7, ymm7
    vshufps     xmm8, xmm10, xmm10, 0x55
    vinsertf128 ymm8, ymm8, xmm8, 1
    vfmadd231ps ymm1, ymm7, ymm8

    ; --- Token 2 (bloco 0 + bloco 1) ---
    vmovq       xmm10, qword [r11 + r9*4 + 4096]
    vmulps      xmm10, xmm10, xmm12

    vmovdqu     ymm5, [r10 + rbx + 32768]
    vpabsb      ymm6, ymm5
    vpsignb     ymm7, ymm4, ymm5
    vpmaddubsw  ymm7, ymm6, ymm7
    vpmaddwd    ymm7, ymm7, ymm15
    vcvtdq2ps   ymm7, ymm7
    vbroadcastss ymm8, xmm10
    vfmadd231ps ymm2, ymm7, ymm8

    vmovdqu     ymm5, [r10 + rbx + 32768 + 32]
    vpabsb      ymm6, ymm5
    vpsignb     ymm7, ymm9, ymm5
    vpmaddubsw  ymm7, ymm6, ymm7
    vpmaddwd    ymm7, ymm7, ymm15
    vcvtdq2ps   ymm7, ymm7
    vshufps     xmm8, xmm10, xmm10, 0x55
    vinsertf128 ymm8, ymm8, xmm8, 1
    vfmadd231ps ymm2, ymm7, ymm8

    ; --- Token 3 (bloco 0 + bloco 1) ---
    vmovq       xmm10, qword [r11 + r9*4 + 6144]
    vmulps      xmm10, xmm10, xmm12

    vmovdqu     ymm5, [r10 + rbx + 49152]
    vpabsb      ymm6, ymm5
    vpsignb     ymm7, ymm4, ymm5
    vpmaddubsw  ymm7, ymm6, ymm7
    vpmaddwd    ymm7, ymm7, ymm15
    vcvtdq2ps   ymm7, ymm7
    vbroadcastss ymm8, xmm10
    vfmadd231ps ymm3, ymm7, ymm8

    vmovdqu     ymm5, [r10 + rbx + 49152 + 32]
    vpabsb      ymm6, ymm5
    vpsignb     ymm7, ymm9, ymm5
    vpmaddubsw  ymm7, ymm6, ymm7
    vpmaddwd    ymm7, ymm7, ymm15
    vcvtdq2ps   ymm7, ymm7
    vshufps     xmm8, xmm10, xmm10, 0x55
    vinsertf128 ymm8, ymm8, xmm8, 1
    vfmadd231ps ymm3, ymm7, ymm8

    add     rbx, 64
    add     r9, 2
    cmp     rbx, r15
    jb      .b4_q4_blk

    vhaddps ymm0, ymm0, ymm1
    vhaddps ymm2, ymm2, ymm3
    vhaddps ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1

    mov     rcx, [rsp + 0]
    vmovss  [rcx], xmm0
    add     qword [rsp + 0], 4

    vpshufd xmm1, xmm0, 0x55
    mov     rcx, [rsp + 8]
    vmovss  [rcx], xmm1
    add     qword [rsp + 8], 4

    vpshufd xmm1, xmm0, 0xAA
    mov     rcx, [rsp + 16]
    vmovss  [rcx], xmm1
    add     qword [rsp + 16], 4

    vpshufd xmm1, xmm0, 0xFF
    mov     rcx, [rsp + 24]
    vmovss  [rcx], xmm1
    add     qword [rsp + 24], 4

    dec     qword [rsp + 32]
    jnz     .b4_q4_row
    jmp     .b4_exit

.b4_exit:
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret


%else
; ----------------------------------------------------------------------------
; void matmul_q8_0_range(const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
; FAST_Q8=0 (legacy): 4-row unrolled AVX2 + FMA Q8_0 x FP32 matmul.
; Full FP32 activations (zero activation quantization noise).
; Auto-detects v1 FP32 scales vs v2 FP16 scales via g_fp16_scales.
; ----------------------------------------------------------------------------
matmul_q8_0_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 48
    ; [rsp + 0]  = out_ptr
    ; [rsp + 8]  = rows_left (r1 - r0)
    ; [rsp + 16] = row_stride
    ; [rsp + 24] = stride4
    ; [rsp + 32] = base_w_cur
    ; [rsp + 40] = is_fp16 (0 or 1)

    mov     rax, r9
    sub     rax, r8                     ; rows_left = r1 - r0
    jle     .exit
    mov     [rsp + 8], rax

    mov     ebp, [rel g_fp16_scales]
    mov     [rsp + 40], rbp

    ; row_stride = K + (K >> (is_fp16 ? 4 : 3))
    mov     rbx, rcx
    test    ebp, ebp
    jnz     .stride_f16
    shr     rbx, 3
    jmp     .stride_done
.stride_f16:
    shr     rbx, 4
.stride_done:
    add     rbx, rcx
    mov     [rsp + 16], rbx
    lea     rax, [rbx * 4]
    mov     [rsp + 24], rax

    lea     rdx, [rdx + r8 * 4]
    mov     [rsp + 0], rdx

    mov     rax, r8
    imul    rax, rbx
    add     rdi, rax
    mov     [rsp + 32], rdi

    mov     r11, rsi                    ; x_ptr (float*)
    mov     r15, rcx                    ; K

.row4_lp:
    cmp     qword [rsp + 8], 4
    jb      .row1_check

    mov     rax, [rsp + 32]             ; w0
    mov     rbx, [rsp + 16]             ; row_stride
    lea     rcx, [rax + rbx]            ; w1
    lea     rdx, [rcx + rbx]            ; w2
    lea     rsi, [rdx + rbx]            ; w3

    lea     rdi, [rax + r15]            ; s0
    lea     r8,  [rcx + r15]            ; s1
    lea     r9,  [rdx + r15]            ; s2
    lea     r10, [rsi + r15]            ; s3

    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3

    xor     r12d, r12d                  ; b_x = 0, 128, ...
    xor     r13d, r13d                  ; b_q = 0, 32,  ...
    xor     r14d, r14d                  ; b_idx = 0, 1, 2, ... (block index)
    mov     ebp, [rsp + 40]             ; is_fp16

.blk4_lp:
    vmovups ymm4, [r11 + r12]
    vmovups ymm5, [r11 + r12 + 32]
    vmovups ymm6, [r11 + r12 + 64]
    vmovups ymm7, [r11 + r12 + 96]

    ; --- Interleaved Rows 0 & 1 ---
    vpmovsxbd ymm8,  qword [rax + r13]
    vpmovsxbd ymm12, qword [rcx + r13]
    vcvtdq2ps ymm8,  ymm8
    vcvtdq2ps ymm12, ymm12
    vmulps    ymm8,  ymm8,  ymm4
    vmulps    ymm12, ymm12, ymm4

    vpmovsxbd ymm9,  qword [rax + r13 + 8]
    vpmovsxbd ymm13, qword [rcx + r13 + 8]
    vcvtdq2ps ymm9,  ymm9
    vcvtdq2ps ymm13, ymm13
    vfmadd231ps ymm8,  ymm9,  ymm5
    vfmadd231ps ymm12, ymm13, ymm5

    vpmovsxbd ymm10, qword [rax + r13 + 16]
    vpmovsxbd ymm14, qword [rcx + r13 + 16]
    vcvtdq2ps ymm10, ymm10
    vcvtdq2ps ymm14, ymm14
    vfmadd231ps ymm8,  ymm10, ymm6
    vfmadd231ps ymm12, ymm14, ymm6

    vpmovsxbd ymm11, qword [rax + r13 + 24]
    vpmovsxbd ymm15, qword [rcx + r13 + 24]
    vcvtdq2ps ymm11, ymm11
    vcvtdq2ps ymm15, ymm15
    vfmadd231ps ymm8,  ymm11, ymm7
    vfmadd231ps ymm12, ymm15, ymm7

    test    ebp, ebp
    jnz     .s01_f16
    vbroadcastss ymm9,  dword [rdi + r14*4]
    vbroadcastss ymm13, dword [r8 + r14*4]
    jmp     .s01_ok
.s01_f16:
    movzx   ebx, word [rdi + r14*2]
    vmovd   xmm9, ebx
    vcvtph2ps xmm9, xmm9
    vbroadcastss ymm9, xmm9
    movzx   ebx, word [r8 + r14*2]
    vmovd   xmm13, ebx
    vcvtph2ps xmm13, xmm13
    vbroadcastss ymm13, xmm13
.s01_ok:
    vfmadd231ps ymm0, ymm8,  ymm9
    vfmadd231ps ymm1, ymm12, ymm13

    ; --- Interleaved Rows 2 & 3 ---
    vpmovsxbd ymm8,  qword [rdx + r13]
    vpmovsxbd ymm12, qword [rsi + r13]
    vcvtdq2ps ymm8,  ymm8
    vcvtdq2ps ymm12, ymm12
    vmulps    ymm8,  ymm8,  ymm4
    vmulps    ymm12, ymm12, ymm4

    vpmovsxbd ymm9,  qword [rdx + r13 + 8]
    vpmovsxbd ymm13, qword [rsi + r13 + 8]
    vcvtdq2ps ymm9,  ymm9
    vcvtdq2ps ymm13, ymm13
    vfmadd231ps ymm8,  ymm9,  ymm5
    vfmadd231ps ymm12, ymm13, ymm5

    vpmovsxbd ymm10, qword [rdx + r13 + 16]
    vpmovsxbd ymm14, qword [rsi + r13 + 16]
    vcvtdq2ps ymm10, ymm10
    vcvtdq2ps ymm14, ymm14
    vfmadd231ps ymm8,  ymm10, ymm6
    vfmadd231ps ymm12, ymm14, ymm6

    vpmovsxbd ymm11, qword [rdx + r13 + 24]
    vpmovsxbd ymm15, qword [rsi + r13 + 24]
    vcvtdq2ps ymm11, ymm11
    vcvtdq2ps ymm15, ymm15
    vfmadd231ps ymm8,  ymm11, ymm7
    vfmadd231ps ymm12, ymm15, ymm7

    test    ebp, ebp
    jnz     .s23_f16
    vbroadcastss ymm9,  dword [r9 + r14*4]
    vbroadcastss ymm13, dword [r10 + r14*4]
    jmp     .s23_ok
.s23_f16:
    movzx   ebx, word [r9 + r14*2]
    vmovd   xmm9, ebx
    vcvtph2ps xmm9, xmm9
    vbroadcastss ymm9, xmm9
    movzx   ebx, word [r10 + r14*2]
    vmovd   xmm13, ebx
    vcvtph2ps xmm13, xmm13
    vbroadcastss ymm13, xmm13
.s23_ok:
    vfmadd231ps ymm2, ymm8,  ymm9
    vfmadd231ps ymm3, ymm12, ymm13

    add     r12, 128
    add     r13, 32
    inc     r14
    cmp     r13, r15
    jb      .blk4_lp

    vhaddps ymm0, ymm0, ymm1
    vhaddps ymm2, ymm2, ymm3
    vhaddps ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1

    mov     rax, [rsp + 0]
    vmovups [rax], xmm0
    add     rax, 16
    mov     [rsp + 0], rax

    mov     rax, [rsp + 24]
    add     [rsp + 32], rax
    sub     qword [rsp + 8], 4
    jmp     .row4_lp

.row1_check:
    cmp     qword [rsp + 8], 0
    je      .exit
.row1_lp:
    mov     rax, [rsp + 32]
    lea     rdi, [rax + r15]
    vxorps  ymm0, ymm0, ymm0
    xor     r12d, r12d
    xor     r13d, r13d
    xor     r14d, r14d
    mov     ebp, [rsp + 40]
.blk1_lp:
    vpmovsxbd ymm8,  qword [rax + r13]
    vpmovsxbd ymm9,  qword [rax + r13 + 8]
    vpmovsxbd ymm10, qword [rax + r13 + 16]
    vpmovsxbd ymm11, qword [rax + r13 + 24]
    vcvtdq2ps ymm8,  ymm8
    vcvtdq2ps ymm9,  ymm9
    vcvtdq2ps ymm10, ymm10
    vcvtdq2ps ymm11, ymm11
    vmulps    ymm8,  ymm8,  [r11 + r12]
    vfmadd231ps ymm8, ymm9,  [r11 + r12 + 32]
    vfmadd231ps ymm8, ymm10, [r11 + r12 + 64]
    vfmadd231ps ymm8, ymm11, [r11 + r12 + 96]
    test    ebp, ebp
    jnz     .s1_f16
    vbroadcastss ymm12, dword [rdi + r14*4]
    jmp     .s1_ok
.s1_f16:
    movzx   ebx, word [rdi + r14*2]
    vmovd   xmm12, ebx
    vcvtph2ps xmm12, xmm12
    vbroadcastss ymm12, xmm12
.s1_ok:
    vfmadd231ps ymm0, ymm8, ymm12

    add     r12, 128
    add     r13, 32
    inc     r14
    cmp     r13, r15
    jb      .blk1_lp

    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
    mov     rax, [rsp + 0]
    vmovss  [rax], xmm0
    add     rax, 4
    mov     [rsp + 0], rax
    mov     rax, [rsp + 16]
    add     [rsp + 32], rax
    dec     qword [rsp + 8]
    jnz     .row1_lp

.exit:
    add     rsp, 48
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

; ----------------------------------------------------------------------------
; float dot_f32_avx2(const float *a, const float *b, uint64 n) -> xmm0
; rdi = a, rsi = b, rdx = n (multiple of 32, e.g. head_dim = 128)
; ----------------------------------------------------------------------------
dot_f32_avx2:
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    shl     rdx, 2
    xor     eax, eax
.lp:
    cmp     rax, rdx
    jae     .red
    vmovups ymm4, [rdi + rax]
    vmovups ymm5, [rdi + rax + 32]
    vmovups ymm6, [rdi + rax + 64]
    vmovups ymm7, [rdi + rax + 96]
    vfmadd231ps ymm0, ymm4, [rsi + rax]
    vfmadd231ps ymm1, ymm5, [rsi + rax + 32]
    vfmadd231ps ymm2, ymm6, [rsi + rax + 64]
    vfmadd231ps ymm3, ymm7, [rsi + rax + 96]
    add     rax, 128
    jmp     .lp
.red:
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    ret

; ----------------------------------------------------------------------------
; void saxpy_f32_avx2(float *dst, const float *src, uint64 n, float alpha)
; rdi = dst, rsi = src, rdx = n (multiple of 32, e.g. head_dim = 128), xmm0 = alpha
; dst[i] += alpha * src[i]
; ----------------------------------------------------------------------------
saxpy_f32_avx2:
    vbroadcastss ymm0, xmm0
    shl     rdx, 2
    xor     eax, eax
.lp:
    cmp     rax, rdx
    jae     .done
    vmovups ymm1, [rdi + rax]
    vmovups ymm2, [rdi + rax + 32]
    vmovups ymm3, [rdi + rax + 64]
    vmovups ymm4, [rdi + rax + 96]
    vfmadd231ps ymm1, ymm0, [rsi + rax]
    vfmadd231ps ymm2, ymm0, [rsi + rax + 32]
    vfmadd231ps ymm3, ymm0, [rsi + rax + 64]
    vfmadd231ps ymm4, ymm0, [rsi + rax + 96]
    vmovups [rdi + rax], ymm1
    vmovups [rdi + rax + 32], ymm2
    vmovups [rdi + rax + 64], ymm3
    vmovups [rdi + rax + 96], ymm4
    add     rax, 128
    jmp     .lp
.done:
    ret

%if FAST_Q8
section .rodata
align 32
q8_pack_perm: dd 0, 4, 1, 5, 2, 6, 3, 7
q8_abs_mask:  dd 0x7FFFFFFF
q8_f127:      dd 127.0
q8_inv_127:   dd 0.007874015748031496       ; 1.0f / 127.0f
q8_one16:     dw 1
q8_min_i8:    db -127
q4_mask_0f:   times 32 db 0x0F
q4_bias_8:    times 32 db 8
%endif

section .bss
alignb 64
g_fp16_scales: resd 1
g_is_q4:      resd 1
%if FAST_Q8
alignb 64
q8_xq:        resb Q8_MAX_K
alignb 64
q8_xs:        resb (Q8_MAX_K / 32) * 4
alignb 64
q8_xq_b4:     resb Q8_MAX_K * 4
alignb 64
q8_xs_b4:     resb (Q8_MAX_K / 32) * 4 * 4
%endif
