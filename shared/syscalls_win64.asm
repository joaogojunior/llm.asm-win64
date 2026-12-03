; ============================================================================
; syscalls_win64.asm — Pure Win32 API (kernel32.dll) wrappers with SysV ABI
; Zero libc, zero CRT, zero external dependencies.
; ============================================================================

bits 64
default rel

%include "constants.inc"

extern CreateFileA
extern GetFileSizeEx
extern CloseHandle
extern CreateFileMappingA
extern MapViewOfFile
extern UnmapViewOfFile
extern VirtualAlloc
extern VirtualFree
extern GetStdHandle
extern WriteFile
extern ReadFile
extern QueryPerformanceCounter
extern QueryPerformanceFrequency
extern ExitProcess

section .text

global sys_openat_ro
global sys_openat_wr
global sys_close
global sys_fstat
global sys_mmap_file
global sys_mmap_anon
global sys_munmap
global sys_write_all
global sys_read_stdin
global sys_clock_ns
global sys_exit_group

global str_len
global str_eq
global parse_u64
global parse_f32
global write_cstr
global write_u64
global write_f64_2dp

; Paste str_len, str_eq, parse_u64, parse_f32, write_cstr, write_u64, write_f64_2dp
; and their .rodata constants from syscalls.asm right below!

; ----------------------------------------------------------------------------
; int64 sys_openat_ro(const char *path)
; rdi = path -> rax = HANDLE (or -1 on error)
; ----------------------------------------------------------------------------
sys_openat_ro:
    push    rdi
    push    rsi
    sub     rsp, 56                     ; 32 shadow + 24 stack args (aligned)
    mov     rcx, rdi                    ; lpFileName
    mov     edx, 0x80000000             ; GENERIC_READ
    mov     r8d, 1                      ; FILE_SHARE_READ
    xor     r9d, r9d                    ; lpSecurityAttributes = NULL
    mov     qword [rsp + 32], 3         ; OPEN_EXISTING
    mov     qword [rsp + 40], 0x80      ; FILE_ATTRIBUTE_NORMAL
    mov     qword [rsp + 48], 0         ; hTemplateFile = NULL
    call    CreateFileA
    add     rsp, 56
    pop     rsi
    pop     rdi
    ret

; ----------------------------------------------------------------------------
; int64 sys_openat_wr(const char *path)
; rdi = path -> rax = HANDLE (or -1 on error)
; ----------------------------------------------------------------------------
sys_openat_wr:
    push    rdi
    push    rsi
    sub     rsp, 56
    mov     rcx, rdi                    ; lpFileName
    mov     edx, 0x40000000             ; GENERIC_WRITE
    xor     r8d, r8d                    ; dwShareMode = 0
    xor     r9d, r9d                    ; lpSecurityAttributes = NULL
    mov     qword [rsp + 32], 2         ; CREATE_ALWAYS
    mov     qword [rsp + 40], 0x80      ; FILE_ATTRIBUTE_NORMAL
    mov     qword [rsp + 48], 0         ; hTemplateFile = NULL
    call    CreateFileA
    add     rsp, 56
    pop     rsi
    pop     rdi
    ret

; ----------------------------------------------------------------------------
; int64 sys_close(HANDLE hFile)
; rdi = handle -> rax = 0 on success, -1 on failure
; ----------------------------------------------------------------------------
sys_close:
    push    rdi
    push    rsi
    sub     rsp, 40
    mov     rcx, rdi
    call    CloseHandle
    add     rsp, 40
    pop     rsi
    pop     rdi
    test    eax, eax
    jz      .fail
    xor     eax, eax
    ret
.fail:
    mov     rax, -1
    ret

; ----------------------------------------------------------------------------
; int64 sys_fstat(HANDLE hFile, void *statbuf)
; rdi = handle, rsi = statbuf (writes st_size at offset STAT_ST_SIZE = 48)
; ----------------------------------------------------------------------------
sys_fstat:
    push    rdi
    push    rsi
    sub     rsp, 40
    mov     rcx, rdi                    ; hFile
    lea     rdx, [rsi + STAT_ST_SIZE]   ; PLARGE_INTEGER lpFileSize
    call    GetFileSizeEx
    add     rsp, 40
    pop     rsi
    pop     rdi
    test    eax, eax
    jz      .fail
    xor     eax, eax
    ret
.fail:
    mov     rax, -1
    ret

; ----------------------------------------------------------------------------
; void *sys_mmap_file(uint64 size, HANDLE hFile)
; rdi = size, rsi = hFile -> rax = mapped base ptr (or -1 on error)
; ----------------------------------------------------------------------------
sys_mmap_file:
    push    rbx
    push    rdi
    push    rsi
    sub     rsp, 48                     ; 3 pushes (24) + 48 + 8(ret) = 80 (16B aligned)

    mov     rbx, rdi                    ; save size
    mov     rcx, rsi                    ; hFile
    xor     edx, edx                    ; lpFileMappingAttributes = NULL
    mov     r8d, 0x02                   ; PAGE_READONLY
    xor     r9d, r9d                    ; dwMaximumSizeHigh = 0 (use file size)
    mov     qword [rsp + 32], 0         ; dwMaximumSizeLow = 0
    mov     qword [rsp + 40], 0         ; lpName = NULL
    call    CreateFileMappingA
    test    rax, rax
    jz      .fail

    mov     rdi, rax                    ; hMap
    mov     rcx, rdi                    ; hFileMappingObject
    mov     edx, 0x04                   ; FILE_MAP_READ
    xor     r8d, r8d                    ; dwFileOffsetHigh = 0
    xor     r9d, r9d                    ; dwFileOffsetLow = 0
    mov     [rsp + 32], rbx             ; dwNumberOfBytesToMap = size
    call    MapViewOfFile
    mov     rbx, rax                    ; save mapped ptr

    ; Close mapping handle (view keeps mapping alive, matching Linux mmap)
    mov     rcx, rdi
    call    CloseHandle

    test    rbx, rbx
    jz      .fail
    mov     rax, rbx
    add     rsp, 48
    pop     rsi
    pop     rdi
    pop     rbx
    ret
.fail:
    mov     rax, -1
    add     rsp, 48
    pop     rsi
    pop     rdi
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void *sys_mmap_anon(uint64 size)
; rdi = size -> rax = zeroed page-aligned memory (or -1 on error)
; ----------------------------------------------------------------------------
sys_mmap_anon:
    push    rdi
    push    rsi
    sub     rsp, 40
    xor     ecx, ecx                    ; lpAddress = NULL
    mov     rdx, rdi                    ; dwSize = size
    mov     r8d, 0x3000                 ; MEM_COMMIT | MEM_RESERVE
    mov     r9d, 0x04                   ; PAGE_READWRITE
    call    VirtualAlloc
    add     rsp, 40
    pop     rsi
    pop     rdi
    test    rax, rax
    jz      .fail
    ret
.fail:
    mov     rax, -1
    ret

; ----------------------------------------------------------------------------
; int64 sys_munmap(void *addr, uint64 size)
; Handles both MapViewOfFile views and VirtualAlloc regions cleanly.
; ----------------------------------------------------------------------------
sys_munmap:
    push    rbx
    push    rdi
    push    rsi
    sub     rsp, 48
    mov     rbx, rdi

    ; Try UnmapViewOfFile first (for .asmbin file mapping)
    mov     rcx, rbx
    call    UnmapViewOfFile
    test    eax, eax
    jnz     .ok

    ; Otherwise release VirtualAlloc arena
    mov     rcx, rbx
    xor     edx, edx                    ; dwSize = 0 (required for MEM_RELEASE)
    mov     r8d, 0x8000                 ; MEM_RELEASE
    call    VirtualFree
.ok:
    xor     eax, eax
    add     rsp, 48
    pop     rsi
    pop     rdi
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; int64 sys_write_all(int64 fd_or_handle, const void *buf, uint64 len)
; Translates POSIX fd 1 -> STD_OUTPUT_HANDLE (-11), fd 2 -> STD_ERROR_HANDLE (-12)
; ----------------------------------------------------------------------------
sys_write_all:
    push    rbx
    push    r12
    push    r13
    push    rdi
    push    rsi
    sub     rsp, 56                     ; 5 pushes (40) + 56 + 8 = 104 -> adjust to 64
    sub     rsp, 8                      ; 112 (16B aligned)

    mov     rbx, rdi                    ; fd or HANDLE
    mov     r12, rsi                    ; buf
    mov     r13, rdx                    ; remaining

    cmp     rbx, 1
    jne     .chk_stderr
    mov     ecx, -11                    ; STD_OUTPUT_HANDLE
    call    GetStdHandle
    mov     rbx, rax
    jmp     .loop
.chk_stderr:
    cmp     rbx, 2
    jne     .loop
    mov     ecx, -12                    ; STD_ERROR_HANDLE
    call    GetStdHandle
    mov     rbx, rax

.loop:
    test    r13, r13
    jz      .done
    mov     rcx, rbx                    ; hFile
    mov     rdx, r12                    ; lpBuffer
    mov     r8, r13                     ; nNumberOfBytesToWrite (clamp to 1GB)
    mov     rax, 0x40000000
    cmp     r8, rax
    cmova   r8, rax
    lea     r9, [rsp + 48]              ; lpNumberOfBytesWritten
    mov     qword [rsp + 32], 0         ; lpOverlapped = NULL
    call    WriteFile
    test    eax, eax
    jz      .err
    mov     eax, [rsp + 48]
    test    eax, eax
    jz      .err
    add     r12, rax
    sub     r13, rax
    jmp     .loop
.done:
    xor     eax, eax
    add     rsp, 64
    pop     rsi
    pop     rdi
    pop     r13
    pop     r12
    pop     rbx
    ret
.err:
    mov     rax, -1
    add     rsp, 64
    pop     rsi
    pop     rdi
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint64 sys_clock_ns(void)
; Uses QueryPerformanceCounter / QueryPerformanceFrequency -> nanoseconds.
; ----------------------------------------------------------------------------
sys_clock_ns:
    push    rdi
    push    rsi
    sub     rsp, 56                     ; 2 pushes (16) + 56 + 8 = 80 (16B aligned)
    lea     rcx, [rsp + 32]             ; &counter
    call    QueryPerformanceCounter
    lea     rcx, [rsp + 40]             ; &freq
    call    QueryPerformanceFrequency

    mov     rax, [rsp + 32]             ; counter
    mov     rcx, 1000000000
    mul     rcx                         ; rdx:rax = counter * 1e9
    div     qword [rsp + 40]            ; rax = nanoseconds
    add     rsp, 56
    pop     rsi
    pop     rdi
    ret

; ----------------------------------------------------------------------------
; void sys_exit_group(int code)
; ----------------------------------------------------------------------------
sys_exit_group:
sub     rsp, 40
mov     ecx, edi
call    ExitProcess
hlt

; ----------------------------------------------------------------------------
; uint64 str_len(const char *s)
; ----------------------------------------------------------------------------
str_len:
    xor     eax, eax
.lp:
    cmp     byte [rdi + rax], 0
    je      .ret
    inc     rax
    jmp     .lp
.ret:
    ret

; ----------------------------------------------------------------------------
; int str_eq(const char *a, const char *b) -> 1 if equal, 0 otherwise
; ----------------------------------------------------------------------------
str_eq:
.lp:
    movzx   eax, byte [rdi]
    movzx   edx, byte [rsi]
    cmp     al, dl
    jne     .ne
    test    al, al
    jz      .eq
    inc     rdi
    inc     rsi
    jmp     .lp
.eq:
    mov     eax, 1
    ret
.ne:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; uint64 parse_u64(const char *s)
; Parses unsigned decimal integer until non-digit.
; ----------------------------------------------------------------------------
parse_u64:
    xor     eax, eax
.lp:
    movzx   edx, byte [rdi]
    sub     edx, '0'
    cmp     edx, 9
    ja      .done
    imul    rax, rax, 10
    add     rax, rdx
    inc     rdi
    jmp     .lp
.done:
    ret

; ----------------------------------------------------------------------------
; float parse_f32(const char *s) -> xmm0
; Parses simple decimal float like "0.0", "0.6", "0.95", "1.25".
; ----------------------------------------------------------------------------
parse_f32:
    vxorps  xmm0, xmm0, xmm0    ; integer + frac accumulator (in double)
    vmovsd  xmm1, [rel d_ten]
    xor     ecx, ecx            ; sign flag
    cmp     byte [rdi], '-'
    jne     .int_lp
    mov     ecx, 1
    inc     rdi
.int_lp:
    movzx   eax, byte [rdi]
    sub     eax, '0'
    cmp     eax, 9
    ja      .check_dot
    vmulsd  xmm0, xmm0, xmm1
    vcvtsi2sd xmm2, xmm2, eax
    vaddsd  xmm0, xmm0, xmm2
    inc     rdi
    jmp     .int_lp
.check_dot:
    cmp     byte [rdi], '.'
    jne     .finish
    inc     rdi
    vmovsd  xmm3, [rel d_tenth] ; weight = 0.1
.frac_lp:
    movzx   eax, byte [rdi]
    sub     eax, '0'
    cmp     eax, 9
    ja      .finish
    vcvtsi2sd xmm2, xmm2, eax
    vmulsd  xmm2, xmm2, xmm3
    vaddsd  xmm0, xmm0, xmm2
    vmulsd  xmm3, xmm3, [rel d_tenth]
    inc     rdi
    jmp     .frac_lp
.finish:
    test    ecx, ecx
    jz      .to_f32
    vxorpd  xmm0, xmm0, [rel d_signbit]
.to_f32:
    vcvtsd2ss xmm0, xmm0, xmm0
    ret

; ----------------------------------------------------------------------------
; void write_cstr(int fd, const char *s)
; ----------------------------------------------------------------------------
write_cstr:
    push    rbx
    push    r12
    mov     ebx, edi
    mov     r12, rsi
    mov     rdi, rsi
    call    str_len
    mov     edi, ebx
    mov     rsi, r12
    mov     rdx, rax
    call    sys_write_all
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void write_u64(int fd, uint64 val)
; ----------------------------------------------------------------------------
write_u64:
    push    rbx
    sub     rsp, 32
    mov     ebx, edi            ; fd
    mov     rax, rsi            ; val
    lea     rcx, [rsp + 31]     ; write backwards
    mov     r8, rcx             ; end ptr
    mov     r9d, 10
    test    rax, rax
    jnz     .lp
    dec     rcx
    mov     byte [rcx], '0'
    jmp     .emit
.lp:
    xor     edx, edx
    div     r9
    add     dl, '0'
    dec     rcx
    mov     [rcx], dl
    test    rax, rax
    jnz     .lp
.emit:
    mov     edi, ebx
    mov     rsi, rcx
    mov     rdx, r8
    sub     rdx, rcx
    call    sys_write_all
    add     rsp, 32
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void write_f64_2dp(int fd, double val)
; Formats non-negative double with 2 decimal places (e.g., "123.45").
; ----------------------------------------------------------------------------
write_f64_2dp:
    push    rbx
    push    r12
    sub     rsp, 24
    mov     ebx, edi
    vmulsd  xmm0, xmm0, [rel d_100]
    vaddsd  xmm0, xmm0, [rel d_half]
    vcvttsd2si rax, xmm0        ; scaled integer (val * 100)
    test    rax, rax
    jns     .pos
    xor     eax, eax
.pos:
    xor     edx, edx
    mov     rcx, 100
    div     rcx                 ; rax = int part, rdx = frac (0..99)
    mov     r12, rdx            ; save frac
    mov     edi, ebx
    mov     rsi, rax
    call    write_u64
    ; Write ".XX"
    mov     byte [rsp], '.'
    mov     rax, r12
    xor     edx, edx
    mov     rcx, 10
    div     rcx                 ; rax = tens, rdx = ones
    add     al, '0'
    add     dl, '0'
    mov     [rsp + 1], al
    mov     [rsp + 2], dl
    mov     edi, ebx
    mov     rsi, rsp
    mov     edx, 3
    call    sys_write_all
    add     rsp, 24
    pop     r12
    pop     rbx
    ret

;section .text
sys_read_stdin:
    push    rbx
    push    r12
    push    r13
    push    rdi
    push    rsi
    sub     rsp, 64

    mov     r12, rdi
    mov     r13, rsi
    mov     ecx, -10                    ; STD_INPUT_HANDLE
    call    GetStdHandle
    mov     rbx, rax

    mov     rcx, rbx
    mov     rdx, r12
    mov     r8d, r13d
    lea     r9, [rsp + 48]
    mov     qword [rsp + 32], 0
    call    ReadFile
    test    eax, eax
    jz      .err
    mov     eax, [rsp + 48]
    jmp     .ret
.err:
    mov     rax, -1
.ret:
    add     rsp, 64
    pop     rsi
    pop     rdi
    pop     r13
    pop     r12
    pop     rbx
    ret

section .rodata
align 16
d_ten:      dq 10.0
d_tenth:    dq 0.1
d_100:      dq 100.0
d_half:     dq 0.5
d_signbit:  dq 0x8000000000000000, 0
