; ============================================================================
; net/http_openai.inc - Pure x86-64 NASM HTTP/1.1 + CORS + OpenAI SSE Server
;
; Endpoints served directly from x86-64 Ring 0 on TCP port 8080:
;   OPTIONS *                 -> 204 No Content (full CORS preflight)
;   GET / or /index.html      -> 200 OK embedded dark-mode llm.asm Web Chat UI
;   GET /health               -> 200 OK live RTX 3090 hardware & network JSON
;   GET /v1/models            -> 200 OK OpenAI model list JSON
;   POST /v1/chat/completions -> OpenAI Chat Completions (stream: true SSE
;                                token-by-token OR stream: false JSON)
; ============================================================================

%define HTTP_MAX_MSGS       64
%define HTTP_MSG_ENTRY_SZ   24          ; { dq role; dq text_ptr; dq text_len; }
%define HTTP_MSG_TEXT_CAP   16384
%define HTTP_GEN_BUF_CAP    32768
%define HTTP_RESP_BUF_CAP   65536
%define HTTP_SSE_BUF_CAP    2048

; Request struct passed to bm_http_generate(rdi=req, rsi=out_stats):
%define HREQ_MSGS_PTR       0
%define HREQ_MSG_COUNT      8
%define HREQ_MAX_TOKENS     16
%define HREQ_STREAM_CB      24
%define HREQ_CB_CTX         32

; Output stats struct filled by bm_http_generate:
%define HSTAT_PROMPT_TOKS   0
%define HSTAT_COMP_TOKS     8
%define HSTAT_TPS10         16
%define HSTAT_FINISH        24          ; 0="stop", 1="length", 2="abort"

; ----------------------------------------------------------------------------
; http_register_engine(rdi = bm_http_generate_fn_ptr)
; ----------------------------------------------------------------------------
http_register_engine:
    mov [http_gen_fn],rdi
    ret

; ----------------------------------------------------------------------------
; Buffer append helpers (all bounds-checked against r14 = dst_end):
;   rdi = cursor, r14 = dst_end -> returns updated rdi
; ----------------------------------------------------------------------------
http_buf_puts:
    push rsi
.lp:
    mov al,[rsi]
    test al,al
    jz .done
    cmp rdi,r14
    jae .done
    mov [rdi],al
    inc rdi
    inc rsi
    jmp .lp
.done:
    pop rsi
    ret

http_buf_putn:
    push rcx
    push rsi
    mov rcx,r14
    sub rcx,rdi
    jbe .done
    cmp rdx,rcx
    cmova rdx,rcx
    mov rcx,rdx
    rep movsb
.done:
    pop rsi
    pop rcx
    ret

http_buf_u64:
    push rbx
    push rcx
    push rdx
    sub rsp,32
    lea rbx,[rsp+31]
    mov byte [rbx],0
    test rax,rax
    jnz .div
    dec rbx
    mov byte [rbx],'0'
    jmp .emit
.div:
    test rax,rax
    jz .emit
    xor edx,edx
    mov ecx,10
    div rcx
    add dl,'0'
    dec rbx
    mov [rbx],dl
    jmp .div
.emit:
    mov rsi,rbx
    call http_buf_puts
    add rsp,32
    pop rdx
    pop rcx
    pop rbx
    ret

http_buf_fixed1:
    push rbx
    push rcx
    push rdx
    xor edx,edx
    mov ecx,10
    div rcx                             ; rax=int, rdx=tenths
    mov rbx,rdx
    call http_buf_u64
    cmp rdi,r14
    jae .done
    mov byte [rdi],'.'
    inc rdi
    cmp rdi,r14
    jae .done
    add bl,'0'
    mov [rdi],bl
    inc rdi
.done:
    pop rdx
    pop rcx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; json_escape_append(rdi=dst, r14=dst_end, rsi=src, rdx=src_len) -> rdi
; Escapes ", \, \n, \r, \t, and control bytes < 0x20 as \u00XX.
; ----------------------------------------------------------------------------
json_escape_append:
    push rbx
    push rcx
    push rsi
    push rdx
    mov rcx,rdx
.lp:
    test rcx,rcx
    jz .done
    movzx eax,byte [rsi]
    inc rsi
    dec rcx
    cmp al,'"'
    je .esc_q
    cmp al,'\'
    je .esc_bs
    cmp al,10
    je .esc_n
    cmp al,13
    je .esc_r
    cmp al,9
    je .esc_t
    cmp al,32
    jb .esc_u
    cmp rdi,r14
    jae .done
    mov [rdi],al
    inc rdi
    jmp .lp
.esc_q:
    mov bl,'"'
    jmp .two
.esc_bs:
    mov bl,'\'
    jmp .two
.esc_n:
    mov bl,'n'
    jmp .two
.esc_r:
    mov bl,'r'
    jmp .two
.esc_t:
    mov bl,'t'
.two:
    lea rax,[rdi+2]
    cmp rax,r14
    ja .done
    mov byte [rdi],'\'
    mov [rdi+1],bl
    add rdi,2
    jmp .lp
.esc_u:
    lea rbx,[rdi+6]
    cmp rbx,r14
    ja .done
    mov dword [rdi],'\u00'              ; little-endian: '\','u','0','0'
    mov edx,eax
    shr edx,4
    and edx,0xf
    add dl,'0'
    cmp dl,'9'
    jbe .h1
    add dl,39                           ; lowercase a-f
.h1:
    mov [rdi+4],dl
    and eax,0xf
    add al,'0'
    cmp al,'9'
    jbe .h2
    add al,39
.h2:
    mov [rdi+5],al
    add rdi,6
    jmp .lp
.done:
    pop rdx
    pop rsi
    pop rcx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; http_send_simple(rdi=tcb, rsi=status_line, rdx=content_type,
;                  rcx=body_ptr, r8d=body_len)
; Sends HTTP/1.1 response with CORS headers + Content-Length + Connection: close.
; ----------------------------------------------------------------------------
http_send_simple:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi                         ; tcb
    mov r12,rcx                         ; body_ptr
    mov r13d,r8d                        ; body_len

    lea rdi,[http_hdr_buf]
    lea r14,[rdi+1020]
    ; Status line (e.g. "HTTP/1.1 200 OK\r\n")
    call http_buf_puts
    ; Content-Type header
    lea rsi,[k_http_ct_hdr]
    call http_buf_puts
    mov rsi,rdx
    call http_buf_puts
    lea rsi,[k_http_crlf]
    call http_buf_puts
    ; CORS + Connection: close + Content-Length
    lea rsi,[k_http_cors_cl]
    call http_buf_puts
    mov eax,r13d
    call http_buf_u64
    lea rsi,[k_http_hdr_end]
    call http_buf_puts

    ; Send headers
    lea rsi,[http_hdr_buf]
    mov rdx,rdi
    sub rdx,rsi
    mov rdi,rbx
    call tcp_send
    test eax,eax
    jz .done
    ; Send body if any
    test r13d,r13d
    jz .done
    mov rdi,rbx
    mov rsi,r12
    mov edx,r13d
    call tcp_send
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Case-insensitive ASCII prefix match: http_istarts(rdi=hay, rsi=needle, ecx=len)
; Returns eax = 1 match / 0 mismatch.
; ----------------------------------------------------------------------------
http_istarts:
    push rdi
    push rsi
    push rcx
.lp:
    test ecx,ecx
    jz .ok
    movzx eax,byte [rdi]
    movzx edx,byte [rsi]
    cmp al,'A'
    jb .n1
    cmp al,'Z'
    ja .n1
    or al,32
.n1:
    cmp dl,'A'
    jb .n2
    cmp dl,'Z'
    ja .n2
    or dl,32
.n2:
    cmp al,dl
    jne .no
    inc rdi
    inc rsi
    dec ecx
    jmp .lp
.ok:
    mov eax,1
    pop rcx
    pop rsi
    pop rdi
    ret
.no:
    xor eax,eax
    pop rcx
    pop rsi
    pop rdi
    ret

; Exact ASCII string match against bounded slice:
; http_slice_eq(rdi=slice, esi=slice_len, rdx=zstr) -> eax = 1 / 0
http_slice_eq:
    push rdi
    push rdx
    xor ecx,ecx
.lp:
    mov al,[rdx+rcx]
    test al,al
    jz .end_z
    cmp ecx,esi
    jae .no
    cmp [rdi+rcx],al
    jne .no
    inc ecx
    jmp .lp
.end_z:
    cmp ecx,esi
    jne .no
    mov eax,1
    pop rdx
    pop rdi
    ret
.no:
    xor eax,eax
    pop rdx
    pop rdi
    ret

; ----------------------------------------------------------------------------
; JSON Parser Helpers (bounds-checked against r15 = json_end)
; ----------------------------------------------------------------------------
json_skip_ws:
.lp:
    cmp rsi,r15
    jae .done
    mov al,[rsi]
    cmp al,' '
    je .adv
    cmp al,9
    je .adv
    cmp al,10
    je .adv
    cmp al,13
    je .adv
.done:
    ret
.adv:
    inc rsi
    jmp .lp

; Parse 4 hex digits at [rsi..rsi+4) -> eax = u16 (or -1), advances rsi by 4
json_hex4:
    lea rax,[rsi+4]
    cmp rax,r15
    ja .bad
    xor eax,eax
    mov ecx,4
.lp:
    shl eax,4
    movzx edx,byte [rsi]
    inc rsi
    cmp dl,'0'
    jb .bad
    cmp dl,'9'
    jbe .dig
    or dl,32
    cmp dl,'a'
    jb .bad
    cmp dl,'f'
    ja .bad
    sub dl,'a'-10
    jmp .add
.dig:
    sub dl,'0'
.add:
    or eax,edx
    dec ecx
    jnz .lp
    ret
.bad:
    mov eax,-1
    ret

; json_parse_string(rsi=at_quote, r15=end, rdi=dst_or_0, rdx=dst_cap)
; -> rsi = byte after closing '"', rax = written_len (or -1 on syntax error)
json_parse_string:
    push rbx
    push r12
    push r13
    cmp rsi,r15
    jae .err
    cmp byte [rsi],'"'
    jne .err
    inc rsi
    mov r12,rdi                         ; dst (0 = skip mode)
    xor r13d,r13d                       ; written_len
    mov rbx,rdx                         ; dst_cap

.lp:
    cmp rsi,r15
    jae .err
    movzx eax,byte [rsi]
    inc rsi
    cmp al,'"'
    je .ok
    cmp al,'\'
    je .esc
    jmp .emit_byte

.esc:
    cmp rsi,r15
    jae .err
    movzx eax,byte [rsi]
    inc rsi
    cmp al,'"'
    je .emit_byte
    cmp al,'\'
    je .emit_byte
    cmp al,'/'
    je .emit_byte
    cmp al,'n'
    je .ch_n
    cmp al,'r'
    je .ch_r
    cmp al,'t'
    je .ch_t
    cmp al,'b'
    je .ch_b
    cmp al,'f'
    je .ch_f
    cmp al,'u'
    je .ch_u
    jmp .emit_byte
.ch_n:
    mov al,10
    jmp .emit_byte
.ch_r:
    mov al,13
    jmp .emit_byte
.ch_t:
    mov al,9
    jmp .emit_byte
.ch_b:
    mov al,8
    jmp .emit_byte
.ch_f:
    mov al,12
    jmp .emit_byte
.ch_u:
    call json_hex4
    cmp eax,-1
    je .err
    ; Encode BMP scalar eax as UTF-8 (1, 2, or 3 bytes)
    cmp eax,0x80
    jb .emit_byte
    cmp eax,0x800
    jb .u2
    ; 3-byte UTF-8: 1110xxxx 10xxxxxx 10xxxxxx
    mov edx,eax
    shr edx,12
    or edx,0xe0
    call .put_dl
    mov edx,eax
    shr edx,6
    and edx,0x3f
    or edx,0x80
    call .put_dl
    mov edx,eax
    and edx,0x3f
    or edx,0x80
    call .put_dl
    jmp .lp
.u2:
    mov edx,eax
    shr edx,6
    or edx,0xc0
    call .put_dl
    mov edx,eax
    and edx,0x3f
    or edx,0x80
    call .put_dl
    jmp .lp

.emit_byte:
    mov edx,eax
    call .put_dl
    jmp .lp

.put_dl:
    test r12,r12
    jz .put_ret
    cmp r13,rbx
    jae .put_ret
    mov [r12+r13],dl
    inc r13
.put_ret:
    ret

.ok:
    mov rax,r13
    pop r13
    pop r12
    pop rbx
    ret
.err:
    mov rax,-1
    pop r13
    pop r12
    pop rbx
    ret

; json_skip_value(rsi=ptr, r15=end) -> rsi = after value
json_skip_value:
    call json_skip_ws
    cmp rsi,r15
    jae .done
    mov al,[rsi]
    cmp al,'"'
    je .str
    cmp al,'{'
    je .nest
    cmp al,'['
    je .nest
    ; Primitive (number / true / false / null): advance until delimiter
.prim:
    cmp rsi,r15
    jae .done
    mov al,[rsi]
    cmp al,','
    je .done
    cmp al,'}'
    je .done
    cmp al,']'
    je .done
    cmp al,' '
    je .done
    cmp al,9
    je .done
    cmp al,10
    je .done
    cmp al,13
    je .done
    inc rsi
    jmp .prim
.str:
    xor edi,edi
    xor edx,edx
    call json_parse_string
    ret
.nest:
    push rbx
    xor ebx,ebx                         ; nesting depth
.nlp:
    cmp rsi,r15
    jae .ndone
    mov al,[rsi]
    cmp al,'"'
    jne .not_q
    xor edi,edi
    xor edx,edx
    call json_parse_string
    cmp rax,-1
    je .ndone
    jmp .nlp
.not_q:
    inc rsi
    cmp al,'{'
    je .inc
    cmp al,'['
    je .inc
    cmp al,'}'
    je .dec
    cmp al,']'
    je .dec
    jmp .nlp
.inc:
    inc ebx
    jmp .nlp
.dec:
    dec ebx
    jnz .nlp
.ndone:
    pop rbx
.done:
    ret

; json_parse_int(rsi=ptr, r15=end) -> rax=val, rsi=after_digits
json_parse_int:
    call json_skip_ws
    xor eax,eax
    cmp rsi,r15
    jae .done
    cmp byte [rsi],'-'
    jne .lp
    inc rsi
.lp:
    cmp rsi,r15
    jae .done
    movzx edx,byte [rsi]
    sub edx,'0'
    cmp edx,9
    ja .done
    imul rax,10
    add rax,rdx
    inc rsi
    jmp .lp
.done:
    ret

; ----------------------------------------------------------------------------
; http_parse_chat_json(rdi=body, rsi=body_len) -> eax = 1 ok / 0 bad
; Extracts: http_req_stream (0/1), http_req_max_tokens (1..2048),
;           http_msgs[0..http_req_msg_count) with unescaped content!
; ----------------------------------------------------------------------------
http_parse_chat_json:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov byte [http_req_stream],0
    mov qword [http_req_max_tokens],256
    mov qword [http_req_msg_count],0
    lea rax,[http_msg_text_buf]
    mov [http_msg_text_cur],rax

    mov r15,rdi
    add r15,rsi                         ; r15 = json_end
    mov rsi,rdi                         ; rsi = cursor
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],'{'
    jne .fail
    inc rsi

.top_lp:
    call json_skip_ws
    cmp rsi,r15
    jae .done_top
    cmp byte [rsi],'}'
    je .done_top
    cmp byte [rsi],','
    jne .top_key
    inc rsi
    jmp .top_lp

.top_key:
    lea rdi,[http_json_key]
    mov edx,60
    call json_parse_string
    cmp rax,-1
    je .fail
    mov r12,rax                         ; key_len
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],':'
    jne .fail
    inc rsi
    call json_skip_ws

    ; Match "stream"
    push rsi
    lea rdi,[http_json_key]
    mov esi,r12d
    lea rdx,[k_jk_stream]
    call http_slice_eq
    pop rsi
    test eax,eax
    jz .chk_maxtok
    ; Parse boolean true/false
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],'t'
    jne .st_false
    mov byte [http_req_stream],1
.st_false:
    call json_skip_value
    jmp .top_lp

.chk_maxtok:
    push rsi
    lea rdi,[http_json_key]
    mov esi,r12d
    lea rdx,[k_jk_max_tokens]
    call http_slice_eq
    test eax,eax
    jnz .is_mt
    lea rdi,[http_json_key]
    mov esi,r12d
    lea rdx,[k_jk_max_comp]
    call http_slice_eq
.is_mt:
    pop rsi
    test eax,eax
    jz .chk_msgs
    call json_parse_int
    cmp rax,1
    jae .mt_lo
    mov eax,1
.mt_lo:
    cmp rax,2048
    jbe .mt_hi
    mov eax,2048
.mt_hi:
    mov [http_req_max_tokens],rax
    call json_skip_value                ; skip any fractional suffix if present
    jmp .top_lp

.chk_msgs:
    push rsi
    lea rdi,[http_json_key]
    mov esi,r12d
    lea rdx,[k_jk_messages]
    call http_slice_eq
    pop rsi
    test eax,eax
    jz .skip_top_val

    ; Parse messages array: [ { "role": "...", "content": "..." }, ... ]
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],'['
    jne .fail
    inc rsi

.msg_arr_lp:
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],']'
    je .msg_arr_end
    cmp byte [rsi],','
    jne .msg_obj
    inc rsi
    jmp .msg_arr_lp

.msg_obj:
    cmp byte [rsi],'{'
    jne .fail
    inc rsi
    mov r13d,1                          ; default role = 1 (user)
    mov r14,[http_msg_text_cur]         ; content_ptr
    xor ebx,ebx                         ; content_len

.mfield_lp:
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],'}'
    je .mobj_end
    cmp byte [rsi],','
    jne .mfield_key
    inc rsi
    jmp .mfield_lp

.mfield_key:
    lea rdi,[http_json_key]
    mov edx,60
    call json_parse_string
    cmp rax,-1
    je .fail
    mov r12,rax                         ; field key_len
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],':'
    jne .fail
    inc rsi
    call json_skip_ws

    ; Check "role"
    push rsi
    lea rdi,[http_json_key]
    mov esi,r12d
    lea rdx,[k_jk_role]
    call http_slice_eq
    pop rsi
    test eax,eax
    jz .chk_mcontent
    lea rdi,[http_json_val]
    mov edx,30
    call json_parse_string
    cmp rax,-1
    je .fail
    push rsi
    lea rdi,[http_json_val]
    mov esi,eax
    lea rdx,[k_jr_system]
    call http_slice_eq
    test eax,eax
    jz .r_asst
    xor r13d,r13d                       ; 0 = system
    jmp .r_done
.r_asst:
    lea rdi,[http_json_val]
    lea rdx,[k_jr_assistant]
    call http_slice_eq
    test eax,eax
    jz .r_user
    mov r13d,2                          ; 2 = assistant
    jmp .r_done
.r_user:
    mov r13d,1                          ; 1 = user
.r_done:
    pop rsi
    jmp .mfield_lp

.chk_mcontent:
    push rsi
    lea rdi,[http_json_key]
    mov esi,r12d
    lea rdx,[k_jk_content]
    call http_slice_eq
    pop rsi
    test eax,eax
    jz .skip_mval

    cmp rsi,r15
    jae .fail
    cmp byte [rsi],'"'
    jne .chk_content_arr
    ; Plain string content: decode directly into http_msg_text_cur!
    mov r14,[http_msg_text_cur]
    lea rdx,[http_msg_text_buf + HTTP_MSG_TEXT_CAP - 1]
    sub rdx,r14
    jbe .skip_mval
    mov rdi,r14
    call json_parse_string
    cmp rax,-1
    je .fail
    mov rbx,rax
    add [http_msg_text_cur],rax
    jmp .mfield_lp

.chk_content_arr:
    cmp byte [rsi],'['
    jne .skip_mval
    ; OpenAI multi-part content array: [{"type":"text","text":"..."}]
    inc rsi
    mov r14,[http_msg_text_cur]
    xor ebx,ebx
.carr_lp:
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],']'
    je .carr_end
    cmp byte [rsi],','
    jne .cpart
    inc rsi
    jmp .carr_lp
.cpart:
    cmp byte [rsi],'{'
    jne .cpart_skip
    inc rsi
.cpart_f:
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],'}'
    je .cpart_done
    cmp byte [rsi],','
    jne .cpart_k
    inc rsi
    jmp .cpart_f
.cpart_k:
    lea rdi,[http_json_key]
    mov edx,60
    call json_parse_string
    cmp rax,-1
    je .fail
    mov r12,rax
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],':'
    jne .fail
    inc rsi
    call json_skip_ws
    push rsi
    lea rdi,[http_json_key]
    mov esi,r12d
    lea rdx,[k_jk_text]
    call http_slice_eq
    pop rsi
    test eax,eax
    jz .cpart_sv
    mov rdi,[http_msg_text_cur]
    lea rdx,[http_msg_text_buf + HTTP_MSG_TEXT_CAP - 1]
    sub rdx,rdi
    jbe .cpart_sv
    call json_parse_string
    cmp rax,-1
    je .fail
    add [http_msg_text_cur],rax
    add rbx,rax
    jmp .cpart_f
.cpart_sv:
    call json_skip_value
    jmp .cpart_f
.cpart_done:
    inc rsi
    jmp .carr_lp
.cpart_skip:
    call json_skip_value
    jmp .carr_lp
.carr_end:
    inc rsi
    jmp .mfield_lp

.skip_mval:
    call json_skip_value
    jmp .mfield_lp

.mobj_end:
    inc rsi                             ; consume '}'
    ; Store message entry if slots remain
    mov rax,[http_req_msg_count]
    cmp rax,HTTP_MAX_MSGS
    jae .msg_arr_lp
    imul rcx,rax,HTTP_MSG_ENTRY_SZ
    lea rdi,[http_msgs]
    mov [rdi+rcx+0],r13                 ; role (0=sys, 1=user, 2=asst)
    mov [rdi+rcx+8],r14                 ; text_ptr
    mov [rdi+rcx+16],rbx                ; text_len
    inc qword [http_req_msg_count]
    jmp .msg_arr_lp

.msg_arr_end:
    inc rsi                             ; consume ']'
    jmp .top_lp

.skip_top_val:
    call json_skip_value
    jmp .top_lp

.done_top:
    cmp qword [http_req_msg_count],1
    jb .fail
    mov eax,1
    jmp .out
.fail:
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; http_sse_emit_bytes(rdi=tcb, rsi=bytes_ptr, edx=len) -> eax = 1 ok / 0 abort
; Formats one OpenAI chat.completion.chunk SSE event and sends over TCP!
; ----------------------------------------------------------------------------
http_sse_emit_bytes:
    test edx,edx
    jz .ok
    push rbx
    push r12
    push r13
    push r14
    mov rbx,rdi                         ; tcb
    mov r12,rsi                         ; bytes_ptr
    mov r13d,edx                        ; len

    lea rdi,[http_sse_buf]
    lea r14,[rdi+HTTP_SSE_BUF_CAP-4]
    lea rsi,[k_sse_pre]
    cmp dword [q35_hud_metrics+88],2
    jne .sse_m_ok
    lea rsi,[k_sse_pre_36]
.sse_m_ok:
    call http_buf_puts
    mov rsi,r12
    mov edx,r13d
    call json_escape_append
    lea rsi,[k_sse_post]
    call http_buf_puts

    lea rsi,[http_sse_buf]
    mov rdx,rdi
    sub rdx,rsi
    mov rdi,rbx
    call tcp_send
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.ok:
    mov eax,1
    ret

; ----------------------------------------------------------------------------
; http_sse_token_cb(rdi=bytes_ptr, esi=bytes_len, rdx=tcb) -> eax = 1 / 0 abort
; Buffers trailing incomplete UTF-8 lead/continuation bytes so every SSE JSON
; chunk contains strictly valid UTF-8, then flushes live over TCP!
; ----------------------------------------------------------------------------
http_sse_token_cb:
    push rbx
    push r12
    push r13
    push r14

    mov rbx,rdx                         ; tcb
    cmp byte [rbx+TCB_STATE],TCP_CLOSED
    je .abort

    ; Append incoming bytes to http_utf8_carry[carry_len..]
    mov r12d,[http_utf8_len]
    mov eax,256
    sub eax,r12d
    cmp esi,eax
    cmova esi,eax
    mov r13d,esi
    test r13d,r13d
    jz .poll_only

    lea r14,[http_utf8_carry]
    push rdi
    mov rsi,rdi
    lea rdi,[r14+r12]
    mov ecx,r13d
    rep movsb
    pop rdi
    add r12d,r13d                       ; r12d = total buffered bytes

    ; Inspect up to last 3 bytes for an incomplete trailing UTF-8 sequence
    mov r13d,r12d                       ; flush_len = total
    xor ecx,ecx                         ; back = 0..2
.chk_tail:
    cmp ecx,3
    jae .do_flush
    mov eax,r12d
    dec eax
    sub eax,ecx                         ; idx = total - 1 - back
    js .do_flush
    movzx edx,byte [r14+rax]
    cmp dl,0x80
    jb .do_flush                        ; ASCII byte -> complete!
    cmp dl,0xc0
    jb .is_cont                         ; continuation byte 10xxxxxx -> keep looking back
    ; Found UTF-8 lead byte at idx: compute expected sequence length (2/3/4)
    mov r8d,2
    cmp dl,0xe0
    jb .have_exp
    mov r8d,3
    cmp dl,0xf0
    jb .have_exp
    mov r8d,4
.have_exp:
    lea r9d,[ecx+1]                     ; actual bytes present from lead to end
    cmp r9d,r8d
    jae .do_flush                       ; complete multibyte sequence!
    mov r13d,eax                        ; hold back incomplete [idx .. total)
    jmp .do_flush
.is_cont:
    inc ecx
    jmp .chk_tail

.do_flush:
    ; Emit [0 .. flush_len) as SSE chunk if > 0
    test r13d,r13d
    jz .save_rem
    mov rdi,rbx
    mov rsi,r14
    mov edx,r13d
    call http_sse_emit_bytes
    test eax,eax
    jz .abort

.save_rem:
    ; Shift held-back trailing bytes [flush_len .. total) to start of carry buf
    mov ecx,r12d
    sub ecx,r13d
    mov [http_utf8_len],ecx
    test ecx,ecx
    jz .poll_only
    mov rdi,r14
    lea rsi,[r14+r13]
    rep movsb

.poll_only:
    call net_poll_rx_only
    cmp byte [rbx+TCB_STATE],TCP_CLOSED
    je .abort
    mov eax,1
    jmp .out
.abort:
    xor eax,eax
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; http_buf_token_cb(rdi=bytes_ptr, esi=bytes_len, rdx=tcb) -> eax = 1 / 0 abort
; Non-streaming collector: appends tokens into http_gen_buf & keeps NIC alive.
; ----------------------------------------------------------------------------
http_buf_token_cb:
    push rbx
    mov rbx,rdx                         ; tcb
    cmp byte [rbx+TCB_STATE],TCP_CLOSED
    je .abort
    mov eax,[http_gen_len]
    mov ecx,HTTP_GEN_BUF_CAP
    sub ecx,eax
    jbe .poll
    cmp esi,ecx
    cmova esi,ecx
    mov ecx,esi
    mov rsi,rdi
    lea rdi,[http_gen_buf]
    add rdi,rax
    add [http_gen_len],ecx
    rep movsb
.poll:
    call net_poll_rx_only
    cmp byte [rbx+TCB_STATE],TCP_CLOSED
    je .abort
    mov eax,1
    pop rbx
    ret
.abort:
    xor eax,eax
    pop rbx
    ret

; ----------------------------------------------------------------------------
; http_send_health(rdi=tcb) -> live hardware + network JSON
; ----------------------------------------------------------------------------
http_send_health:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi                         ; tcb

    ; Sample live GA102 die temperature directly from BAR0 if GPU present
    mov rcx,[gpu_bar0]
    test rcx,rcx
    jz .no_temp
    mov eax,[rcx+0x00020460]
    test eax,0x20000000
    jz .no_temp
    and eax,0x0001fff8
    shr eax,8
    mov [hud_temp_c],eax
.no_temp:
    ; Compute VRAM total / used MiB safely (handles GPU-less QEMU tests too)
    mov r12,[m1_usable_fb]
    shr r12,20                          ; total MiB
    xor r13d,r13d                       ; used MiB
    test r12,r12
    jz .vram_ok
    mov rax,[m2_vram_limit]
    sub rax,[m2_vram_cur]
    shr rax,20                          ; free MiB
    mov r13,r12
    sub r13,rax
    jns .vram_ok
    xor r13d,r13d
.vram_ok:
    lea rdi,[http_resp_buf]
    lea r14,[rdi+HTTP_RESP_BUF_CAP-4]

    lea rsi,[k_hlth_0]
    call http_buf_puts
    ; model name
    mov eax,[q35_hud_metrics+88]
    lea rsi,[k_hlth_m08]
    cmp eax,1
    je .hm35
    cmp eax,2
    jne .hm
    lea rsi,[k_hlth_m36]
    jmp .hm
.hm35:
    lea rsi,[k_hlth_m35]
.hm:
    call http_buf_puts
    lea rsi,[k_hlth_gpu]
    call http_buf_puts
    ; temp_c
    mov eax,[hud_temp_c]
    call http_buf_u64
    lea rsi,[k_hlth_ps]
    call http_buf_puts
    mov eax,[hud_pstate_num]
    call http_buf_u64
    lea rsi,[k_hlth_vu]
    call http_buf_puts
    mov rax,r13
    call http_buf_u64
    lea rsi,[k_hlth_vt]
    call http_buf_puts
    mov rax,r12
    call http_buf_u64
    lea rsi,[k_hlth_cu]
    call http_buf_puts
    mov rax,[q35_hud_metrics+0]
    call http_buf_u64
    lea rsi,[k_hlth_cm]
    call http_buf_puts
    mov rax,[q35_hud_metrics+8]
    call http_buf_u64
    lea rsi,[k_hlth_tps]
    call http_buf_puts
    mov rax,[q35_hud_metrics+16]
    call http_buf_fixed1
    lea rsi,[k_hlth_ip]
    call http_buf_puts
    push rdi
    lea rdi,[net_fmt_buf]
    mov esi,[net_ip]
    call net_fmt_ip
    pop rdi
    lea rsi,[net_fmt_buf]
    call http_buf_puts
    lea rsi,[k_hlth_port]
    call http_buf_puts
    mov rax,[net_rx_pkts]
    call http_buf_u64
    lea rsi,[k_hlth_tx]
    call http_buf_puts
    mov rax,[net_tx_pkts]
    call http_buf_u64
    lea rsi,[k_hlth_end]
    call http_buf_puts

    lea rcx,[http_resp_buf]
    mov r8,rdi
    sub r8,rcx
    mov rdi,rbx
    lea rsi,[k_http_200]
    lea rdx,[k_ct_json]
    call http_send_simple

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; http_log_chat_done(edi=client_ip_nbo, rsi=comp_toks, rdx=tps10)
; Prints compact colored LAN request line in left chat pane & COM1 without
; breaking the interactive You> prompt!
; ----------------------------------------------------------------------------
http_log_chat_done:
    push rbx
    push r12
    push r13
    push r14
    mov r12d,edi                        ; client_ip
    mov r13,rsi                         ; comp_toks
    mov r14,rdx                         ; tps10
    mov ebx,[foreground]

    call nl
    mov edi,0x0022d3ee                  ; electric teal
    call ui_set_fg
    say k_lan_log0
    lea rdi,[net_fmt_buf]
    mov esi,r12d
    call net_fmt_ip
    lea rdi,[net_fmt_buf]
    call puts
    say k_lan_log1
    mov rax,r13
    call print_dec
    say k_lan_log2
    mov rax,r14
    xor edx,edx
    mov ecx,10
    div rcx
    push rdx
    call print_dec
    mov al,'.'
    call emit
    pop rax
    call print_dec
    say k_lan_log3
    call nl

    ; Re-display interactive You> prompt if TUI chat is active
    cmp byte [tui_active],0
    je .rest_fg
    mov edi,0x004ade80                  ; lime green You>
    call ui_set_fg
    say k_ui_you
.rest_fg:
    mov [foreground],ebx
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; http_handle_chat(rdi=tcb, rsi=body_ptr, edx=body_len)
; Executes real bare-metal Qwen3.5 inference for POST /v1/chat/completions!
; ----------------------------------------------------------------------------
http_handle_chat:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi                         ; tcb

    ; Check inference engine callback is registered
    cmp qword [http_gen_fn],0
    jne .have_eng
    mov rdi,rbx
    lea rsi,[k_http_503]
    lea rdx,[k_ct_json]
    lea rcx,[k_err_noeng]
    mov r8d,K_ERR_NOENG_LEN
    call http_send_simple
    jmp .done

.have_eng:
    ; Parse JSON body
    mov rdi,rsi
    mov esi,edx
    call http_parse_chat_json
    test eax,eax
    jnz .json_ok
    mov rdi,rbx
    lea rsi,[k_http_400]
    lea rdx,[k_ct_json]
    lea rcx,[k_err_badjson]
    mov r8d,K_ERR_BADJSON_LEN
    call http_send_simple
    jmp .done

.json_ok:
    mov byte [net_in_infer],1
    mov dword [http_utf8_len],0
    mov dword [http_gen_len],0

    ; Prepare http_gen_req struct
    lea r12,[http_gen_req]
    lea rax,[http_msgs]
    mov [r12+HREQ_MSGS_PTR],rax
    mov rax,[http_req_msg_count]
    mov [r12+HREQ_MSG_COUNT],rax
    mov rax,[http_req_max_tokens]
    mov [r12+HREQ_MAX_TOKENS],rax
    mov [r12+HREQ_CB_CTX],rbx

    cmp byte [http_req_stream],0
    je .do_nonstream

    ; === STREAMING SSE MODE ("stream": true) ===
    lea rax,[http_sse_token_cb]
    mov [r12+HREQ_STREAM_CB],rax

    ; Immediately send HTTP/1.1 200 OK SSE headers before first token!
    mov rdi,rbx
    lea rsi,[k_http_sse_hdr]
    mov edx,K_HTTP_SSE_HDR_LEN
    call tcp_send
    test eax,eax
    jz .fin_infer

    ; Invoke bare-metal Qwen3.5 engine!
    mov rdi,r12
    lea rsi,[http_gen_stats]
    call [http_gen_fn]

    ; Flush any residual UTF-8 carry bytes
    mov edx,[http_utf8_len]
    test edx,edx
    jz .sse_finish
    mov rdi,rbx
    lea rsi,[http_utf8_carry]
    call http_sse_emit_bytes
    mov dword [http_utf8_len],0

.sse_finish:
    ; Emit final finish_reason chunk + data: [DONE]\n\n
    cmp byte [rbx+TCB_STATE],TCP_CLOSED
    je .log_chat
    cmp dword [q35_hud_metrics+88],2
    je .sse_fin_36
    lea rsi,[k_sse_done_stop]
    mov edx,K_SSE_DONE_STOP_LEN
    cmp qword [http_gen_stats+HSTAT_FINISH],1
    jne .send_fin_sse
    lea rsi,[k_sse_done_len]
    mov edx,K_SSE_DONE_LEN_LEN
    jmp .send_fin_sse
.sse_fin_36:
    lea rsi,[k_sse_done_stop_36]
    mov edx,K_SSE_DONE_STOP_36_LEN
    cmp qword [http_gen_stats+HSTAT_FINISH],1
    jne .send_fin_sse
    lea rsi,[k_sse_done_len_36]
    mov edx,K_SSE_DONE_LEN_36_LEN
.send_fin_sse:
    mov rdi,rbx
    call tcp_send
    jmp .log_chat

.do_nonstream:
    ; === NON-STREAMING JSON MODE ("stream": false) ===
    lea rax,[http_buf_token_cb]
    mov [r12+HREQ_STREAM_CB],rax

    mov rdi,r12
    lea rsi,[http_gen_stats]
    call [http_gen_fn]

    ; Build OpenAI chat.completion JSON in http_resp_buf
    lea rdi,[http_resp_buf]
    lea r14,[rdi+HTTP_RESP_BUF_CAP-4]
    lea rsi,[k_cmpl_0]
    cmp dword [q35_hud_metrics+88],2
    jne .cmpl_m_ok
    lea rsi,[k_cmpl_0_36]
.cmpl_m_ok:
    call http_buf_puts
    lea rsi,[http_gen_buf]
    mov edx,[http_gen_len]
    call json_escape_append
    lea rsi,[k_cmpl_1]
    call http_buf_puts
    lea rsi,[k_fin_stop]
    cmp qword [http_gen_stats+HSTAT_FINISH],1
    jne .fr_ok
    lea rsi,[k_fin_length]
.fr_ok:
    call http_buf_puts
    lea rsi,[k_cmpl_2]
    call http_buf_puts
    mov rax,[http_gen_stats+HSTAT_PROMPT_TOKS]
    call http_buf_u64
    lea rsi,[k_cmpl_3]
    call http_buf_puts
    mov rax,[http_gen_stats+HSTAT_COMP_TOKS]
    call http_buf_u64
    lea rsi,[k_cmpl_4]
    call http_buf_puts
    mov rax,[http_gen_stats+HSTAT_PROMPT_TOKS]
    add rax,[http_gen_stats+HSTAT_COMP_TOKS]
    call http_buf_u64
    lea rsi,[k_cmpl_5]
    call http_buf_puts

    lea rcx,[http_resp_buf]
    mov r8,rdi
    sub r8,rcx
    mov rdi,rbx
    lea rsi,[k_http_200]
    lea rdx,[k_ct_json]
    call http_send_simple

.log_chat:
    mov edi,[rbx+TCB_RIP]
    mov rsi,[http_gen_stats+HSTAT_COMP_TOKS]
    mov rdx,[http_gen_stats+HSTAT_TPS10]
    call http_log_chat_done

.fin_infer:
    mov byte [net_in_infer],0
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; http_try_handle(rdi=tcb) -> eax = 1 handled (response sent + closed) / 0 wait
; ----------------------------------------------------------------------------
http_try_handle:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,48
    ; [rsp+0]  = method_ptr
    ; [rsp+8]  = method_len (u64)
    ; [rsp+16] = path_ptr
    ; [rsp+24] = path_len (u64)
    ; [rsp+32] = content_len (u64)
    ; [rsp+40] = hdr_end_off (u64)

    mov rbx,rdi                         ; tcb
    mov r12,[rbx+TCB_RX_PTR]            ; rx_buf
    mov r13d,[rbx+TCB_RX_LEN]           ; rx_len
    cmp r13d,4
    jb .wait

    ; 1. Find "\r\n\r\n" header terminator
    xor ecx,ecx
    lea r8d,[r13d-3]
.find_end:
    cmp ecx,r8d
    jae .no_hdr_end
    cmp dword [r12+rcx],0x0a0d0a0d      ; "\r\n\r\n"
    je .found_hdr
    inc ecx
    jmp .find_end

.no_hdr_end:
    cmp r13d,16384
    jb .wait
    ; Oversized headers -> 400 Bad Request
    or byte [rbx+TCB_FLAGS],TCB_F_HTTP_DONE
    mov rdi,rbx
    lea rsi,[k_http_400]
    lea rdx,[k_ct_json]
    lea rcx,[k_err_badreq]
    mov r8d,K_ERR_BADREQ_LEN
    call http_send_simple
    mov rdi,rbx
    call tcp_flush_and_close
    mov eax,1
    jmp .out

.found_hdr:
    lea eax,[ecx+4]
    mov [rsp+40],rax                    ; hdr_end_off
    mov qword [rsp+32],0                ; content_len = 0

    ; 2. Scan headers for Content-Length: and Expect: 100-continue
    xor r14d,r14d                       ; line offset = 0
    mov r15d,ecx                        ; hdr_bytes (up to \r\n\r\n)
.hdr_line:
    cmp r14d,r15d
    jae .hdr_done
    ; Check "content-length:" (15 bytes)
    lea eax,[r14d+15]
    cmp eax,r15d
    ja .chk_expect
    lea rdi,[r12+r14]
    lea rsi,[k_hdr_cl]
    mov ecx,15
    call http_istarts
    test eax,eax
    jz .chk_expect
    ; Parse decimal Content-Length
    lea rdi,[r12+r14+15]
    lea r8,[r12+r15]
.cl_ws:
    cmp rdi,r8
    jae .hdr_nxt
    cmp byte [rdi],' '
    je .cl_wsa
    cmp byte [rdi],9
    je .cl_wsa
    jmp .cl_num
.cl_wsa:
    inc rdi
    jmp .cl_ws
.cl_num:
    xor eax,eax
.cl_dig:
    cmp rdi,r8
    jae .cl_st
    movzx edx,byte [rdi]
    sub edx,'0'
    cmp edx,9
    ja .cl_st
    imul rax,10
    add rax,rdx
    inc rdi
    jmp .cl_dig
.cl_st:
    mov [rsp+32],rax
    jmp .hdr_nxt

.chk_expect:
    ; Check "expect:" (7 bytes) for 100-continue
    test byte [rbx+TCB_FLAGS],TCB_F_CONT_SENT
    jnz .hdr_nxt
    lea eax,[r14d+7]
    cmp eax,r15d
    ja .hdr_nxt
    lea rdi,[r12+r14]
    lea rsi,[k_hdr_expect]
    mov ecx,7
    call http_istarts
    test eax,eax
    jz .hdr_nxt
    or byte [rbx+TCB_FLAGS],TCB_F_CONT_SENT
    mov rdi,rbx
    lea rsi,[k_http_100]
    mov edx,K_HTTP_100_LEN
    call tcp_send

.hdr_nxt:
    ; Advance to next '\n'
    cmp r14d,r15d
    jae .hdr_done
    cmp byte [r12+r14],10
    je .hdr_nl
    inc r14d
    jmp .hdr_nxt
.hdr_nl:
    inc r14d
    jmp .hdr_line

.hdr_done:
    ; Verify Content-Length fits in RX buffer and full body has arrived!
    mov rax,[rsp+40]
    add rax,[rsp+32]                    ; needed_len = hdr_end + content_len
    cmp rax,TCP_RX_BUF_CAP - 1
    jbe .len_fits
    or byte [rbx+TCB_FLAGS],TCB_F_HTTP_DONE
    mov rdi,rbx
    lea rsi,[k_http_413]
    lea rdx,[k_ct_json]
    lea rcx,[k_err_large]
    mov r8d,K_ERR_LARGE_LEN
    call http_send_simple
    mov rdi,rbx
    call tcp_flush_and_close
    mov eax,1
    jmp .out

.len_fits:
    cmp r13,rax
    jb .wait                            ; wait for remaining body TCP segments!

    ; Full HTTP request received! NUL-terminate body and parse request line.
    mov byte [r12+rax],0
    or byte [rbx+TCB_FLAGS],TCB_F_HTTP_DONE
    inc qword [http_req_count]

    ; Parse Method (up to first ' ')
    mov [rsp+0],r12
    xor ecx,ecx
.m_lp:
    cmp ecx,r15d
    jae .bad_req
    cmp byte [r12+rcx],' '
    je .m_end
    inc ecx
    jmp .m_lp
.m_end:
    mov [rsp+8],rcx
    inc ecx
    ; Parse Path (up to ' ', '?', or '\r')
    lea rax,[r12+rcx]
    mov [rsp+16],rax
    xor edx,edx
.p_lp:
    cmp ecx,r15d
    jae .p_end
    mov al,[r12+rcx]
    cmp al,' '
    je .p_end
    cmp al,'?'
    je .p_end
    cmp al,13
    je .p_end
    cmp al,10
    je .p_end
    inc ecx
    inc edx
    jmp .p_lp
.p_end:
    mov [rsp+24],rdx

    ; --- Route 1: OPTIONS * (CORS Preflight) ---
    mov rdi,[rsp+0]
    mov esi,[rsp+8]
    lea rdx,[k_m_options]
    call http_slice_eq
    test eax,eax
    jz .chk_get
    mov rdi,rbx
    lea rsi,[k_http_204_opts]
    mov edx,K_HTTP_204_OPTS_LEN
    call tcp_send
    jmp .finish_conn

.chk_get:
    mov rdi,[rsp+0]
    mov esi,[rsp+8]
    lea rdx,[k_m_get]
    call http_slice_eq
    test eax,eax
    jz .chk_post

    ; GET /health
    mov rdi,[rsp+16]
    mov esi,[rsp+24]
    lea rdx,[k_p_health]
    call http_slice_eq
    test eax,eax
    jz .chk_models
    mov rdi,rbx
    call http_send_health
    jmp .finish_conn

.chk_models:
    ; GET /v1/models
    mov rdi,[rsp+16]
    mov esi,[rsp+24]
    lea rdx,[k_p_models]
    call http_slice_eq
    test eax,eax
    jz .chk_root
    mov rdi,rbx
    lea rsi,[k_http_200]
    lea rdx,[k_ct_json]
    lea rcx,[k_models_json]
    mov r8d,K_MODELS_JSON_LEN
    cmp dword [q35_hud_metrics+88],2
    jne .models_go
    lea rcx,[k_models_json_36]
    mov r8d,K_MODELS_JSON_36_LEN
.models_go:
    call http_send_simple
    jmp .finish_conn

.chk_root:
    ; GET / or GET /index.html
    mov rdi,[rsp+16]
    mov esi,[rsp+24]
    lea rdx,[k_p_root]
    call http_slice_eq
    test eax,eax
    jnz .serve_ui
    mov rdi,[rsp+16]
    mov esi,[rsp+24]
    lea rdx,[k_p_index]
    call http_slice_eq
    test eax,eax
    jz .not_found
.serve_ui:
    mov rdi,rbx
    lea rsi,[k_http_200]
    lea rdx,[k_ct_html]
    lea rcx,[k_web_ui_html]
    mov r8d,K_WEB_UI_HTML_LEN
    call http_send_simple
    jmp .finish_conn

.chk_post:
    mov rdi,[rsp+0]
    mov esi,[rsp+8]
    lea rdx,[k_m_post]
    call http_slice_eq
    test eax,eax
    jz .not_found

    ; POST /v1/chat/completions
    mov rdi,[rsp+16]
    mov esi,[rsp+24]
    lea rdx,[k_p_chat]
    call http_slice_eq
    test eax,eax
    jz .not_found

    mov rdi,rbx
    mov rsi,r12
    add rsi,[rsp+40]                    ; body_ptr
    mov edx,[rsp+32]                    ; body_len
    call http_handle_chat
    jmp .finish_conn

.bad_req:
    mov rdi,rbx
    lea rsi,[k_http_400]
    lea rdx,[k_ct_json]
    lea rcx,[k_err_badreq]
    mov r8d,K_ERR_BADREQ_LEN
    call http_send_simple
    jmp .finish_conn

.not_found:
    mov rdi,rbx
    lea rsi,[k_http_404]
    lea rdx,[k_ct_json]
    lea rcx,[k_err_notfound]
    mov r8d,K_ERR_NOTFOUND_LEN
    call http_send_simple

.finish_conn:
    mov rdi,rbx
    call tcp_flush_and_close
    mov eax,1
    jmp .out

.wait:
    xor eax,eax
.out:
    add rsp,48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
