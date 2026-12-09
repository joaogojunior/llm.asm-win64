; Run the firmware HTTP handler against stdin. TCP writes go to stdout.
bits 64
default rel
global _start
%define QWEN35_ENGINE
%define LLM_INFO_NAME_PTR 0
%define TH_YOU_FG 0
%macro say 1
%endmacro
%include "net/tcp_layout.inc"

section .text
%include "net/http_openai.inc"

_start:
    cmp qword [rsp],1
    je .with_token
    mov rsi,[rsp+16]
    cmp byte [rsi],'t'                  ; tools, entropy, or no-token
    je test_tools
    cmp byte [rsi],'e'
    je test_entropy
    jmp .slot
.with_token:
    lea rsi,[fixture_token]
    lea rdi,[http_token]
    mov ecx,32
    rep movsb
.slot:
    lea rdi,[fixture_generate]
    call http_register_engine
    lea rbx,[net_tcp_conns]
    mov byte [rbx+TCB_STATE],TCP_ESTABLISHED
    lea r12,[rx]
    mov [rbx+TCB_RX_PTR],r12
    xor ebp,ebp
.read:
    xor eax,eax
    xor edi,edi
    lea rsi,[r12+rbp]
    mov edx,TCP_RX_BUF_CAP
    sub edx,ebp
    syscall
    test eax,eax
    js fail
    jz .dispatch
    add ebp,eax
    jmp .read
.dispatch:
    mov [rbx+TCB_RX_LEN],ebp
    mov rdi,rbx
    call http_try_handle
    xor edi,edi
    cmp byte [rx+TCP_RX_BUF_CAP],0xa5
    je exit_process
fail:
    mov edi,1
exit_process:
    mov eax,60
    syscall

test_tools:
    ; Check the production permission gate, including the BSS boot default.
    mov byte [agent_tools_on],1
    xor edi,edi
    call http_tools_allowed
    test eax,eax
    jnz fail
    mov byte [agent_http_tools],1
    call http_tools_allowed
    cmp eax,1
    jne fail
    inc edi
    call http_tools_allowed
    test eax,eax
    jnz fail
    xor edi,edi
    mov byte [agent_tools_on],0
    call http_tools_allowed
    test eax,eax
    jnz fail
    xor edi,edi
    jmp exit_process

test_entropy:
    call http_init_token
    cmp byte [http_token],0
    jne .check
    mov edi,77                          ; no hardware RNG available
    jmp exit_process
.check:
    lea rsi,[http_token]
    mov ecx,32
.hex:
    lodsb
    cmp al,'0'
    jb fail
    cmp al,'9'
    jbe .next
    cmp al,'a'
    jb fail
    cmp al,'f'
    ja fail
.next:
    loop .hex
    cmp byte [rsi],0
    jne fail
    ; A second network initialization must preserve the boot token.
    mov r12,[http_token]
    call http_init_token
    cmp r12,[http_token]
    jne fail
    xor edi,edi
    jmp exit_process

fixture_generate:
    mov eax,1
    ret

tcp_send:
    mov eax,1
    mov edi,1
    syscall
    cmp rax,rdx
    jne fail
    mov eax,1
    ret

net_fmt_ip:
    mov rax,'10.0.0.1'
    mov [rdi],rax
    lea rax,[rdi+8]
    mov byte [rax],0
    ret

app_fs_find_web:
    lea rax,[fixture_app]
    mov edx,2
    ret

net_poll_rx_only:
tcp_flush_and_close:
nl:
ui_set_fg:
puts:
print_dec:
emit:
    ret

section .rodata
%include "net/net_data.inc"
%include "net/web_ui.inc"
fixture_token: db '0123456789abcdef0123456789abcdef'
fixture_app: db 'ok'

section .data
rx: times TCP_RX_BUF_CAP db 0
    db 0xa5

section .bss
%imacro reserve_align 1
    resb (-($-$$)) & (%1-1)
%endmacro
%include "state.inc"
