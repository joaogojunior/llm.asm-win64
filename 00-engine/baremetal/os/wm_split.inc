; ============================================================================
; os/wm_split.inc - Split-Pane 1280x800 Window Manager, Focus Router & <os.h>
;
; Left Pane  (x=12..775,  y=54..763, 764x710): Persistent Interactive Chat
; Right Pane (x=788..1267, y=54..763, 480x710): [F1:HUD] [F2:APPS] [F3:<App>]
; App Canvas (x=796..1259, y=92..755, 464x664): Strictly clipped <os.h> canvas
; Top Bar    (x=0..1279,   y=0..48): Dynamic Model, Live HW Strip, Tabs, Focus
; ============================================================================

; Layout geometry
%define WM_LEFT_X           12
%define WM_LEFT_Y           54
%define WM_LEFT_W           764
%define WM_LEFT_H           710

%define WM_RIGHT_X          788
%define WM_RIGHT_Y          54
%define WM_RIGHT_W          480
%define WM_RIGHT_H          710

%define WM_RHDR_X           796
%define WM_RHDR_Y           62
%define WM_RHDR_W           464
%define WM_RHDR_H           26

%define APP_CANVAS_X        796
%define APP_CANVAS_Y        92
%define APP_CANVAS_W        464
%define APP_CANVAS_H        664

; Focus enum (WM_MODE_* defined in os/theme.inc)
%define WM_FOCUS_CHAT       0
%define WM_FOCUS_RIGHT      1

; Virtual keycodes (returned by extended read_key_dual in console.inc)
%define KEY_TAB             9
%define KEY_CTRL_W          23
%define KEY_ESC             27
%define KEY_UP              0x81
%define KEY_DOWN            0x82
%define KEY_LEFT            0x83
%define KEY_RIGHT           0x84
%define KEY_F1              0x91
%define KEY_F2              0x92
%define KEY_F3              0x93

; Chat scrollback ring capacity (16384 entries * 2 bytes = 32 KiB)
%define CHAT_LOG_CAP        16384
%define CHAT_LOG_MASK       (CHAT_LOG_CAP - 1)

; ----------------------------------------------------------------------------
; wm_init() - Initializes theme, split-pane state, app_fs, hw telemetry, & draws
; ----------------------------------------------------------------------------
wm_init:
    push rbx
    call os_theme_init
    call app_fs_init
    mov byte [tui_active],1
    mov byte [wm_focus],WM_FOCUS_CHAT
    mov byte [wm_right_mode],WM_MODE_HUD
    mov dword [wm_apps_sel],0
    mov dword [chat_log_head],0
    mov dword [chat_log_count],0
    mov byte [wm_cur_ctag],CTAG_TEXT
    call net_now_ms
    mov [wm_last_tick_ms],rax
    mov [wm_last_hud_ms],rax
    call tui_probe_hw_info
    call wm_redraw_all
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Chat Log Helpers (preserve & re-theme chat history across set_theme redraws!)
; ----------------------------------------------------------------------------
wm_chat_set_tag:
    ; edi = CTAG_*
    mov [wm_cur_ctag],dil
    call os_theme_tag_color
    mov [foreground],eax
    ret

wm_chat_log_push:
    ; al = ch, uses [wm_cur_ctag] (preserves rax!)
    push rax
    push rbx
    push rcx
    push rdx
    cmp al,13
    je .done                            ; store '\n' only; replay emits '\r\n'
    cmp al,8
    je .back
    mov ecx,[chat_log_head]
    lea rdx,[chat_log_buf]
    mov [rdx+rcx*2],al
    mov bl,[wm_cur_ctag]
    mov [rdx+rcx*2+1],bl
    inc ecx
    and ecx,CHAT_LOG_MASK
    mov [chat_log_head],ecx
    mov eax,[chat_log_count]
    cmp eax,CHAT_LOG_CAP
    jae .done
    inc dword [chat_log_count]
    jmp .done
.back:
    mov eax,[chat_log_count]
    test eax,eax
    jz .done
    mov ecx,[chat_log_head]
    dec ecx
    and ecx,CHAT_LOG_MASK
    lea rdx,[chat_log_buf]
    cmp byte [rdx+rcx*2],10
    je .done                            ; never backspace past newline
    mov [chat_log_head],ecx
    dec dword [chat_log_count]
.done:
    pop rdx
    pop rcx
    pop rbx
    pop rax
    ret

wm_chat_emit:
    ; al = ch (emits to COM1 + GOP + logs into chat_log_buf)
    call wm_chat_log_push
    jmp emit

wm_chat_nl:
    mov al,13
    call emit
    mov al,10
    jmp wm_chat_emit

wm_chat_puts:
    ; rdi = NUL-terminated string (converts '\n' -> '\r\n')
    push rbx
    mov rbx,rdi
.lp:
    movzx eax,byte [rbx]
    inc rbx
    test al,al
    jz .done
    cmp al,10
    je .nl
    cmp al,13
    je .lp
    cmp al,9
    je .tab
    cmp al,32
    jb .lp
    cmp al,126
    jbe .ok
    call emit_serial_only
    jmp .lp
.tab:
    mov al,' '
    call wm_chat_emit
    mov al,' '
    call wm_chat_emit
    jmp .lp
.nl:
    call wm_chat_nl
    jmp .lp
.ok:
    call wm_chat_emit
    jmp .lp
.done:
    pop rbx
    ret

wm_chat_putn:
    ; rdi = bytes_ptr, rsi = len
    push rbx
    push r12
    mov rbx,rdi
    mov r12,rsi
.lp:
    test r12,r12
    jz .done
    movzx eax,byte [rbx]
    inc rbx
    dec r12
    cmp al,10
    je .nl
    cmp al,13
    je .lp
    cmp al,9
    je .tab
    cmp al,32
    jb .lp
    cmp al,126
    jbe .ok
    call emit_serial_only
    jmp .lp
.tab:
    mov al,' '
    call wm_chat_emit
    mov al,' '
    call wm_chat_emit
    jmp .lp
.nl:
    call wm_chat_nl
    jmp .lp
.ok:
    call wm_chat_emit
    jmp .lp
.done:
    pop r12
    pop rbx
    ret

wm_chat_print_u64:
    ; rdi = unsigned u64
    push rbx
    sub rsp,32
    mov rsi,rdi
    mov rdi,rsp
    xor edx,edx
    mov cl,' '
    call tui_fmt_u64
    mov rdi,rsp
    call wm_chat_puts
    add rsp,32
    pop rbx
    ret

; Replay recent tail of chat_log_buf directly to GOP (zero serial output!)
; Re-colors every character using the current live `os_theme`!
wm_chat_replay:
    push rbx
    push r12
    push r13
    push r14
    push r15

    ; Configure clipped 2x Left Chat viewport
    mov byte [font_scale],2
    mov eax,[os_theme+TH_BG_CHAT]
    mov [background],eax
    mov eax,[os_theme+TH_TEXT]
    mov [foreground],eax
    mov dword [vp_x0],24
    mov dword [vp_x1],760
    mov dword [scroll_top],68
    mov dword [vp_y1],754
    mov dword [cursor_x],24
    mov dword [cursor_y],68

    mov r12d,[chat_log_count]
    test r12d,r12d
    jz .done
    ; Replay at most last 1600 chars (~35 full lines) so redraw stays <2 ms!
    mov r13d,r12d
    cmp r13d,1600
    jbe .cnt_ok
    mov r13d,1600
.cnt_ok:
    ; start_idx = (chat_log_head - r13d) & CHAT_LOG_MASK
    mov r14d,[chat_log_head]
    sub r14d,r13d
    and r14d,CHAT_LOG_MASK
    lea r15,[chat_log_buf]

    ; If truncated, advance forward to first '\n' so we start on a clean line
    cmp r12d,1600
    jbe .rp_lp
.skip_partial:
    test r13d,r13d
    jz .done
    mov al,[r15+r14*2]
    inc r14d
    and r14d,CHAT_LOG_MASK
    dec r13d
    cmp al,10
    jne .skip_partial

.rp_lp:
    test r13d,r13d
    jz .done
    movzx ebx,byte [r15+r14*2]          ; ch
    movzx edi,byte [r15+r14*2+1]        ; ctag
    inc r14d
    and r14d,CHAT_LOG_MASK
    dec r13d
    call os_theme_tag_color
    mov [foreground],eax
    cmp bl,10
    jne .rp_g
    mov al,13
    call glyph
    mov al,10
    call glyph
    jmp .rp_lp
.rp_g:
    mov al,bl
    call glyph
    jmp .rp_lp

.done:
    ; Restore current active tag color
    movzx edi,byte [wm_cur_ctag]
    call os_theme_tag_color
    mov [foreground],eax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; wm_draw_focus_borders() - Draws crisp 2px active-focus / 1px inactive borders
;                           around Left Chat Pane and Right Pane + title chips
; ----------------------------------------------------------------------------
wm_draw_focus_borders:
    push rbx
    push r12

    ; First clear outer 2px border rings cleanly with TH_BG_CANVAS so switching
    ; from 2px -> 1px never leaves stale bright pixels!
    mov edi,WM_LEFT_X
    mov esi,WM_LEFT_Y
    mov edx,WM_LEFT_W
    mov ecx,WM_LEFT_H
    mov r8d,[os_theme+TH_BG_CHAT]
    mov r9d,2
    call fb_border_thick

    mov edi,WM_RIGHT_X
    mov esi,WM_RIGHT_Y
    mov edx,WM_RIGHT_W
    mov ecx,WM_RIGHT_H
    mov r8d,[os_theme+TH_BG_CANVAS]
    mov r9d,2
    call fb_border_thick

    ; Left Pane border
    mov r8d,[os_theme+TH_BORDER]
    mov r9d,1
    cmp byte [wm_focus],WM_FOCUS_CHAT
    jne .draw_lb
    mov r8d,[os_theme+TH_BORDER_FOCUS]
    mov r9d,2
.draw_lb:
    mov edi,WM_LEFT_X
    mov esi,WM_LEFT_Y
    mov edx,WM_LEFT_W
    mov ecx,WM_LEFT_H
    call fb_border_thick

    ; Right Pane border
    mov r8d,[os_theme+TH_BORDER]
    mov r9d,1
    cmp byte [wm_focus],WM_FOCUS_RIGHT
    jne .draw_rb
    mov r8d,[os_theme+TH_BORDER_FOCUS]
    mov r9d,2
.draw_rb:
    mov edi,WM_RIGHT_X
    mov esi,WM_RIGHT_Y
    mov edx,WM_RIGHT_W
    mov ecx,WM_RIGHT_H
    call fb_border_thick

    ; Left pane top-left dynamic title chip: " CHAT :: <ModelName> "
    lea rdi,[wm_str_buf]
    lea r14,[rdi+60]
    lea rsi,[k_wm_chat_pre]
    call http_buf_puts
    mov rsi,[llm_info_cur+LLM_INFO_NAME_PTR]
    test rsi,rsi
    jnz .have_mn
    lea rsi,[k_wm_def_model]
.have_mn:
    call http_buf_puts
    lea rsi,[k_wm_sp]
    call http_buf_puts
    mov byte [rdi],0

    mov edi,26
    mov esi,50
    lea rdx,[wm_str_buf]
    mov ecx,[os_theme+TH_ACCENT]
    mov r8d,[os_theme+TH_BG_CANVAS]
    mov r9d,510
    call fb_text1x_clip

    call wm_draw_chat_mode_chip

    pop r12
    pop rbx
    ret

; Draws top-right mode chip on Left Chat border: " 64K | THINK:OFF | TOOLS:ON "
wm_draw_chat_mode_chip:
    push r14
    lea rdi,[wm_str_buf]
    lea r14,[rdi+44]
    lea rsi,[k_wm_chip_pre]
    call http_buf_puts
    lea rsi,[k_wm_off]
    movzx eax,byte [agent_effort]
    cmp al,1
    jne .ef_chk2
    lea rsi,[k_wm_eff_low]
    jmp .th_ok
.ef_chk2:
    cmp al,2
    jne .ef_chk3
    lea rsi,[k_wm_eff_high]
    jmp .th_ok
.ef_chk3:
    cmp al,3
    jne .th_ok
    lea rsi,[k_wm_eff_xhigh]
.th_ok:
    call http_buf_puts
    lea rsi,[k_wm_chip_mid]
    call http_buf_puts
    lea rsi,[k_wm_on]
    cmp byte [agent_tools_on],0
    jne .tl_ok
    lea rsi,[k_wm_off]
.tl_ok:
    call http_buf_puts
    lea rsi,[k_wm_sp]
    call http_buf_puts
    mov byte [rdi],0

    mov edi,496
    mov esi,50
    lea rdx,[wm_str_buf]
    mov ecx,[os_theme+TH_MUTED]
    cmp byte [agent_tools_on],0
    je .ch_c
    mov ecx,[os_theme+TH_TEAL]
.ch_c:
    mov r8d,[os_theme+TH_BG_CANVAS]
    mov r9d,768
    call fb_text1x_clip
    pop r14
    ret

; ----------------------------------------------------------------------------
; wm_draw_topbar() - Compact always-visible Top Bar (y=0..48):
;   Brand + Model badge + Live HW/LAN strip + [F1/F2/F3] Tabs + Focus + Status
; ----------------------------------------------------------------------------
wm_draw_topbar:
    push rbx
    push r12
    push r13
    push r14
    push r15

    ; Background bar y=0..46 + 2px accent underline y=47..48
    xor edi,edi
    xor esi,esi
    mov edx,[width]
    mov ecx,47
    mov r8d,[os_theme+TH_BG_BAR]
    call fb_rect
    xor edi,edi
    mov esi,47
    mov edx,[width]
    mov ecx,2
    mov r8d,[os_theme+TH_ACCENT]
    call fb_rect

    ; 1. Brand "llm.asm" (2x font, x=14..126, y=15)
    mov edi,14
    mov esi,15
    lea rdx,[k_tui_brand]
    mov ecx,[os_theme+TH_ACCENT]
    mov r8d,[os_theme+TH_BG_BAR]
    call fb_text2x

    ; 2. Dynamic Model Badge Box (x=134..346, y=10..36, w=212, h=26)
    mov edi,134
    mov esi,10
    mov edx,212
    mov ecx,26
    mov r8d,[os_theme+TH_PILL_BG]
    mov r9d,[os_theme+TH_BORDER]
    call fb_box
    mov rdx,[llm_info_cur+LLM_INFO_NAME_PTR]
    test rdx,rdx
    jnz .have_mod
    lea rdx,[k_wm_def_model]
.have_mod:
    mov edi,142
    mov esi,19
    mov ecx,[os_theme+TH_TEXT]
    mov r8d,[os_theme+TH_PILL_BG]
    mov r9d,340
    call fb_text1x_clip

    ; 3. Compact Always-Visible Hardware Strip (x=354..666)
    ; Line 1 (y=11): "GPU 47C P0 | 23/24G | 215.4 t/s"
    lea rdi,[wm_str_buf]
    lea r14,[rdi+60]
    lea rsi,[k_tb_gpu]
    call http_buf_puts
    mov eax,[hud_temp_c]
    call http_buf_u64
    lea rsi,[k_tb_cp]
    call http_buf_puts
    mov eax,[hud_pstate_num]
    call http_buf_u64
    lea rsi,[k_tb_bar]
    call http_buf_puts
    ; VRAM used / total GiB (rounded)
    mov r12,[m1_usable_fb]
    shr r12,20
    test r12,r12
    jnz .tb_vr
    mov r12,24576
.tb_vr:
    mov rax,[m2_vram_limit]
    sub rax,[m2_vram_cur]
    shr rax,20
    mov r13,r12
    sub r13,rax
    jns .tb_uok
    xor r13d,r13d
.tb_uok:
    mov rax,r13
    add rax,512
    shr rax,10                          ; used GiB
    call http_buf_u64
    mov byte [rdi],'/'
    inc rdi
    mov rax,r12
    add rax,512
    shr rax,10                          ; total GiB
    call http_buf_u64
    lea rsi,[k_tb_g_bar]
    call http_buf_puts
    mov rax,[q35_hud_metrics+HM_CUR_TPS10]
    call http_buf_fixed1
    lea rsi,[k_tb_ts]
    call http_buf_puts
    mov byte [rdi],0

    mov edi,354
    mov esi,11
    lea rdx,[wm_str_buf]
    mov ecx,[os_theme+TH_LIME]
    mov r8d,[os_theme+TH_BG_BAR]
    mov r9d,666
    call fb_text1x_clip

    ; Line 2 (y=26): "LAN 192.168.1.xxx:8080 | CTX 128/64K"
    lea rdi,[wm_str_buf]
    lea r14,[rdi+60]
    cmp byte [net_up],0
    je .tb_nonet
    push rdi
    lea rdi,[net_fmt_buf]
    mov esi,[net_ip]
    call net_fmt_ip
    pop rdi
    lea rsi,[net_fmt_buf]
    call http_buf_puts
    lea rsi,[k_tb_8080]
    call http_buf_puts
    jmp .tb_ctx
.tb_nonet:
    lea rsi,[k_tb_offline]
    call http_buf_puts
.tb_ctx:
    lea rsi,[k_tb_ctx]
    call http_buf_puts
    mov rax,[q35_hud_metrics+HM_CTX_POS]
    call http_buf_u64
    mov byte [rdi],'/'
    inc rdi
    mov rax,[q35_hud_metrics+HM_CTX_MAX]
    shr rax,10
    test rax,rax
    jnz .tb_ck
    mov eax,64
.tb_ck:
    call http_buf_u64
    mov byte [rdi],'K'
    inc rdi
    mov byte [rdi],0

    mov edi,354
    mov esi,26
    lea rdx,[wm_str_buf]
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_BAR]
    mov r9d,666
    call fb_text1x_clip

    ; 4. Right-Pane Mode Tab Pills: [F1:HUD] [F2:APPS] [F3:<App>]
    ; Tab 1: [F1:HUD] (x=674, w=80, h=26)
    mov r8d,[os_theme+TH_BG_PANEL]
    mov r9d,[os_theme+TH_BORDER]
    mov r12d,[os_theme+TH_MUTED]
    cmp byte [wm_right_mode],WM_MODE_HUD
    jne .t1_draw
    mov r8d,[os_theme+TH_PILL_BG]
    mov r9d,[os_theme+TH_ACCENT]
    mov r12d,[os_theme+TH_ACCENT]
.t1_draw:
    push r8
    mov edi,674
    mov esi,10
    mov edx,80
    mov ecx,26
    call fb_box
    pop r8
    mov edi,686
    mov esi,19
    lea rdx,[k_tab_f1]
    mov ecx,r12d
    call fb_text1x

    ; Tab 2: [F2:APPS] (x=760, w=88, h=26)
    mov r8d,[os_theme+TH_BG_PANEL]
    mov r9d,[os_theme+TH_BORDER]
    mov r12d,[os_theme+TH_MUTED]
    cmp byte [wm_right_mode],WM_MODE_APPS
    jne .t2_draw
    mov r8d,[os_theme+TH_PILL_BG]
    mov r9d,[os_theme+TH_ACCENT]
    mov r12d,[os_theme+TH_ACCENT]
.t2_draw:
    push r8
    mov edi,760
    mov esi,10
    mov edx,88
    mov ecx,26
    call fb_box
    pop r8
    mov edi,772
    mov esi,19
    lea rdx,[k_tab_f2]
    mov ecx,r12d
    call fb_text1x

    ; Tab 3: [F3:<AppName>] (x=854, w=156, h=26)
    mov r8d,[os_theme+TH_BG_PANEL]
    mov r9d,[os_theme+TH_BORDER]
    mov r12d,[os_theme+TH_MUTED]
    cmp byte [wm_right_mode],WM_MODE_APP
    jne .t3_draw
    mov r8d,[os_theme+TH_PILL_BG]
    mov r9d,[os_theme+TH_LIME]
    mov r12d,[os_theme+TH_LIME]
.t3_draw:
    push r8
    mov edi,854
    mov esi,10
    mov edx,156
    mov ecx,26
    call fb_box
    ; Build "F3:<name>"
    lea rdi,[wm_str_buf]
    lea r14,[rdi+20]
    lea rsi,[k_tab_f3_pre]
    call http_buf_puts
    mov eax,[wm_active_app]
    cmp eax,0
    jl .t3_def
    push rdi
    mov edi,eax
    call app_meta_ptr
    mov rsi,rax
    pop rdi
    call http_buf_puts
    jmp .t3_txt
.t3_def:
    lea rsi,[k_tab_f3_none]
    call http_buf_puts
.t3_txt:
    mov byte [rdi],0
    pop r8
    mov edi,864
    mov esi,19
    lea rdx,[wm_str_buf]
    mov ecx,r12d
    mov r9d,1004
    call fb_text1x_clip

    ; 5. Focus Indicator Pill (x=1018, w=122, h=26)
    mov r9d,[os_theme+TH_ACCENT]
    lea r13,[k_foc_chat]
    cmp byte [wm_focus],WM_FOCUS_CHAT
    je .foc_go
    mov r9d,[os_theme+TH_AMBER]
    lea r13,[k_foc_app]
.foc_go:
    push r9
    mov edi,1018
    mov esi,10
    mov edx,122
    mov ecx,26
    mov r8d,[os_theme+TH_PILL_BG]
    call fb_box
    pop rcx
    mov edi,1030
    mov esi,19
    mov rdx,r13
    mov r8d,[os_theme+TH_PILL_BG]
    call fb_text1x

    ; 6. GPU Status Pill (x=1148, w=120, h=26)
    mov eax,[q35_hud_metrics+HM_INFERRING]
    mov ebx,[os_theme+TH_GREEN]
    lea r13,[k_st_online]
    cmp eax,1
    jne .st_d
    mov ebx,[os_theme+TH_ACCENT]
    lea r13,[k_st_prefill]
    jmp .st_go
.st_d:
    cmp eax,2
    jne .st_go
    mov ebx,[os_theme+TH_AMBER]
    lea r13,[k_st_decode]
.st_go:
    mov edi,1148
    mov esi,10
    mov edx,120
    mov ecx,26
    mov r8d,[os_theme+TH_PILL_BG]
    mov r9d,ebx
    call fb_box
    mov edi,1158
    mov esi,19
    mov edx,8
    mov ecx,8
    mov r8d,ebx
    call fb_rect
    mov edi,1172
    mov esi,19
    mov rdx,r13
    mov ecx,ebx
    mov r8d,[os_theme+TH_PILL_BG]
    mov r9d,1264
    call fb_text1x_clip

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; wm_draw_right_header() - Draws 26px header bar inside Right Pane (y=62..88)
; ----------------------------------------------------------------------------
wm_draw_right_header:
    push rbx
    push r14
    mov edi,WM_RHDR_X
    mov esi,WM_RHDR_Y
    mov edx,WM_RHDR_W
    mov ecx,WM_RHDR_H
    mov r8d,[os_theme+TH_BG_BAR]
    mov r9d,[os_theme+TH_BORDER]
    call fb_box

    mov al,[wm_right_mode]
    cmp al,WM_MODE_APPS
    je .hdr_apps
    cmp al,WM_MODE_APP
    je .hdr_app
    ; MODE_HUD
    mov edi,WM_RHDR_X+10
    mov esi,WM_RHDR_Y+9
    lea rdx,[k_rhdr_hud]
    mov ecx,[os_theme+TH_ACCENT]
    mov r8d,[os_theme+TH_BG_BAR]
    call fb_text1x
    jmp .done

.hdr_apps:
    mov edi,WM_RHDR_X+10
    mov esi,WM_RHDR_Y+9
    lea rdx,[k_rhdr_apps]
    mov ecx,[os_theme+TH_TEAL]
    mov r8d,[os_theme+TH_BG_BAR]
    call fb_text1x
    jmp .done

.hdr_app:
    lea rdi,[wm_str_buf]
    lea r14,[rdi+54]
    lea rsi,[k_rhdr_app_pre]
    call http_buf_puts
    mov eax,[wm_active_app]
    cmp eax,0
    jl .no_app
    push rdi
    mov edi,eax
    call app_meta_ptr
    mov rbx,rax
    pop rdi
    mov rsi,rbx
    call http_buf_puts
    lea rsi,[k_rhdr_app_c]
    cmp dword [rbx+AM_LANG],APP_LANG_WEB
    jne .lang_s
    lea rsi,[k_rhdr_app_web]
.lang_s:
    call http_buf_puts
    mov ecx,[os_theme+TH_LIME]
    cmp dword [rbx+AM_STATUS],APP_ST_FAULT
    jne .st_ok
    lea rsi,[k_rhdr_app_flt]
    call http_buf_puts
    mov ecx,[os_theme+TH_RED]
    jmp .draw_ha
.st_ok:
    lea rsi,[k_rhdr_app_live]
    call http_buf_puts
.draw_ha:
    mov byte [rdi],0
    mov edi,WM_RHDR_X+10
    mov esi,WM_RHDR_Y+9
    lea rdx,[wm_str_buf]
    mov r8d,[os_theme+TH_BG_BAR]
    mov r9d,WM_RHDR_X+WM_RHDR_W-8
    call fb_text1x_clip
    jmp .done
.no_app:
    mov edi,WM_RHDR_X+10
    mov esi,WM_RHDR_Y+9
    lea rdx,[k_rhdr_noapp]
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_BAR]
    call fb_text1x
.done:
    pop r14
    pop rbx
    ret

; ----------------------------------------------------------------------------
; wm_draw_apps_launcher() - Renders F2 RAM-FS App Launcher inside Right Pane
; ----------------------------------------------------------------------------
wm_draw_apps_launcher:
    push rbx
    push r12
    push r13
    push r14
    push r15

    ; Clear Right Pane canvas
    mov edi,APP_CANVAS_X
    mov esi,APP_CANVAS_Y
    mov edx,APP_CANVAS_W
    mov ecx,APP_CANVAS_H
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_rect

    mov edi,APP_CANVAS_X+16
    mov esi,APP_CANVAS_Y+14
    lea rdx,[k_apps_title]
    mov ecx,[os_theme+TH_ACCENT]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x

    mov edi,APP_CANVAS_X+16
    mov esi,APP_CANVAS_Y+30
    lea rdx,[k_apps_hint]
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x

    xor ebx,ebx                         ; slot = 0..15
    xor r12d,r12d                       ; visible row count
.slot_lp:
    cmp ebx,APP_MAX_SLOTS
    jae .list_done
    mov edi,ebx
    call app_meta_ptr
    mov r13,rax
    cmp dword [r13+AM_LANG],APP_LANG_NONE
    je .next_slot

    ; Row Y = APP_CANVAS_Y + 56 + row * 34
    mov eax,r12d
    imul eax,34
    add eax,APP_CANVAS_Y + 56
    mov r15d,eax

    ; Highlight selected row
    mov r8d,[os_theme+TH_BG_CHAT]
    mov r9d,[os_theme+TH_BORDER]
    cmp r12d,[wm_apps_sel]
    jne .row_box
    mov r8d,[os_theme+TH_PILL_BG]
    mov r9d,[os_theme+TH_ACCENT]
.row_box:
    push r8
    mov edi,APP_CANVAS_X+14
    mov esi,r15d
    mov edx,APP_CANVAS_W-28
    mov ecx,28
    call fb_box
    pop r8

    ; Format "[N] name  [C|WEB]  READY"
    lea rdi,[wm_str_buf]
    lea r14,[rdi+52]
    mov byte [rdi],'['
    inc rdi
    lea eax,[r12d+1]
    call http_buf_u64
    lea rsi,[k_apps_rb_sp]
    call http_buf_puts
    mov rsi,r13
    call http_buf_puts
    lea rsi,[k_apps_sp2]
    call http_buf_puts
    lea rsi,[k_apps_tag_c]
    cmp dword [r13+AM_LANG],APP_LANG_WEB
    jne .lt
    lea rsi,[k_apps_tag_web]
.lt:
    call http_buf_puts
    lea rsi,[k_apps_ok]
    cmp dword [r13+AM_STATUS],APP_ST_READY
    je .st_d
    lea rsi,[k_apps_err]
.st_d:
    call http_buf_puts
    mov byte [rdi],0

    mov edi,APP_CANVAS_X+24
    lea esi,[r15d+10]
    lea rdx,[wm_str_buf]
    mov ecx,[os_theme+TH_TEXT]
    cmp r12d,[wm_apps_sel]
    jne .row_txt
    mov ecx,[os_theme+TH_LIME]
.row_txt:
    mov r9d,APP_CANVAS_X+APP_CANVAS_W-22
    call fb_text1x_clip

    inc r12d
.next_slot:
    inc ebx
    jmp .slot_lp

.list_done:
    ; Bottom tip box inside App Launcher
    mov edi,APP_CANVAS_X+14
    mov esi,APP_CANVAS_Y+APP_CANVAS_H-72
    mov edx,APP_CANVAS_W-28
    mov ecx,58
    mov r8d,[os_theme+TH_BG_CHAT]
    mov r9d,[os_theme+TH_BORDER]
    call fb_box
    mov edi,APP_CANVAS_X+24
    mov esi,APP_CANVAS_Y+APP_CANVAS_H-58
    lea rdx,[k_apps_tip1]
    mov ecx,[os_theme+TH_TEAL]
    mov r8d,[os_theme+TH_BG_CHAT]
    call fb_text1x
    mov edi,APP_CANVAS_X+24
    mov esi,APP_CANVAS_Y+APP_CANVAS_H-40
    lea rdx,[k_apps_tip2]
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_CHAT]
    call fb_text1x

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Helper: convert launcher visible index edi (0-based) -> app_fs slot_idx or -1
wm_launcher_nth_slot:
    xor ecx,ecx                         ; slot
    xor edx,edx                         ; visible count
.lp:
    cmp ecx,APP_MAX_SLOTS
    jae .none
    push rcx
    push rdx
    push rdi
    mov edi,ecx
    call app_meta_ptr
    mov eax,[rax+AM_LANG]
    pop rdi
    pop rdx
    pop rcx
    cmp eax,APP_LANG_NONE
    je .nxt
    cmp edx,edi
    je .hit
    inc edx
.nxt:
    inc ecx
    jmp .lp
.hit:
    mov eax,ecx
    ret
.none:
    mov eax,-1
    ret

; ----------------------------------------------------------------------------
; wm_render_right_pane() - Renders Right Pane header + active mode content
; ----------------------------------------------------------------------------
wm_render_right_pane:
    push rbx
    call wm_draw_right_header
    mov al,[wm_right_mode]
    cmp al,WM_MODE_HUD
    je .hud
    cmp al,WM_MODE_APPS
    je .apps
    ; WM_MODE_APP
    mov eax,[wm_active_app]
    cmp eax,0
    jl .no_app
    mov ebx,eax
    mov edi,ebx
    call app_meta_ptr
    cmp dword [rax+AM_LANG],APP_LANG_WEB
    je .show_web_info
    cmp dword [rax+AM_STATUS],APP_ST_FAULT
    je .show_fault
    cmp dword [rax+AM_STATUS],APP_ST_ERROR
    je .show_fault
    ; Execute live C app on_draw()!
    mov edi,ebx
    call app_fs_dispatch_draw
    ; Check if on_draw() just faulted
    mov edi,ebx
    call app_meta_ptr
    cmp dword [rax+AM_STATUS],APP_ST_FAULT
    je .show_fault
    jmp .done

.show_web_info:
    push rax
    mov edi,APP_CANVAS_X
    mov esi,APP_CANVAS_Y
    mov edx,APP_CANVAS_W
    mov ecx,APP_CANVAS_H
    mov r8d,[os_theme+TH_BG_CHAT]
    call fb_rect
    mov edi,APP_CANVAS_X+24
    mov esi,APP_CANVAS_Y+40
    lea rdx,[k_web_app_hdr]
    mov ecx,[os_theme+TH_ACCENT]
    mov r8d,[os_theme+TH_BG_CHAT]
    call fb_text2x
    pop rbx
    lea rdi,[wm_str_buf]
    lea r14,[rdi+56]
    lea rsi,[k_web_app_url0]
    call http_buf_puts
    push rdi
    lea rdi,[net_fmt_buf]
    mov esi,[net_ip]
    call net_fmt_ip
    pop rdi
    lea rsi,[net_fmt_buf]
    call http_buf_puts
    lea rsi,[k_web_app_url1]
    call http_buf_puts
    mov rsi,rbx
    call http_buf_puts
    mov byte [rdi],0
    mov edi,APP_CANVAS_X+24
    mov esi,APP_CANVAS_Y+88
    lea rdx,[wm_str_buf]
    mov ecx,[os_theme+TH_LIME]
    mov r8d,[os_theme+TH_BG_CHAT]
    mov r9d,APP_CANVAS_X+APP_CANVAS_W-16
    call fb_text1x_clip
    jmp .done

.show_fault:
    push rax
    mov edi,APP_CANVAS_X
    mov esi,APP_CANVAS_Y
    mov edx,APP_CANVAS_W
    mov ecx,APP_CANVAS_H
    mov r8d,[os_theme+TH_BG_CHAT]
    call fb_rect
    mov edi,APP_CANVAS_X+20
    mov esi,APP_CANVAS_Y+30
    mov edx,APP_CANVAS_W-40
    mov ecx,90
    mov r8d,[os_theme+TH_BG_PANEL]
    mov r9d,[os_theme+TH_RED]
    call fb_box
    mov edi,APP_CANVAS_X+32
    mov esi,APP_CANVAS_Y+46
    lea rdx,[k_app_flt_hdr]
    mov ecx,[os_theme+TH_RED]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x
    pop rbx
    mov edi,APP_CANVAS_X+32
    mov esi,APP_CANVAS_Y+70
    lea rdx,[rbx+AM_LAST_ERR]
    mov ecx,[os_theme+TH_TEXT]
    mov r8d,[os_theme+TH_BG_PANEL]
    mov r9d,APP_CANVAS_X+APP_CANVAS_W-28
    call fb_text1x_clip
    call wm_draw_right_header
    jmp .done

.no_app:
    mov edi,APP_CANVAS_X
    mov esi,APP_CANVAS_Y
    mov edx,APP_CANVAS_W
    mov ecx,APP_CANVAS_H
    mov r8d,[os_theme+TH_BG_CHAT]
    call fb_rect
    mov edi,APP_CANVAS_X+30
    mov esi,APP_CANVAS_Y+60
    lea rdx,[k_rhdr_noapp]
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_CHAT]
    call fb_text1x
    jmp .done

.hud:
    call tui_draw_hud_cards
    call tui_hud_refresh_cards
    jmp .done

.apps:
    call wm_draw_apps_launcher

.done:
    pop rbx
    ret

; ----------------------------------------------------------------------------
; wm_draw_bottom_bar() - Bottom shortcut strip (y=770..799)
; ----------------------------------------------------------------------------
wm_draw_bottom_bar:
    xor edi,edi
    mov esi,770
    mov edx,[width]
    mov ecx,30
    mov r8d,[os_theme+TH_BG_BAR]
    call fb_rect
    xor edi,edi
    mov esi,770
    mov edx,[width]
    mov ecx,1
    mov r8d,[os_theme+TH_BORDER]
    call fb_rect

    mov edi,16
    mov esi,781
    lea rdx,[k_wm_foot_l]
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_BAR]
    call fb_text1x

    mov edi,836
    mov esi,781
    lea rdx,[k_wm_foot_r]
    mov ecx,[os_theme+TH_ACCENT]
    mov r8d,[os_theme+TH_BG_BAR]
    call fb_text1x
    ret

; ----------------------------------------------------------------------------
; wm_redraw_all() - Repaints entire 1280x800 Split-Pane OS in live os_theme!
; Called at boot AND immediately after every set_theme() tool call!
; ----------------------------------------------------------------------------
wm_redraw_all:
    push rbx
    cmp byte [draw_enabled],0
    je .ret
    ; 1. Full canvas background
    xor edi,edi
    xor esi,esi
    mov edx,[width]
    mov ecx,[height]
    mov r8d,[os_theme+TH_BG_CANVAS]
    call fb_rect

    ; 2. Top Bar
    call wm_draw_topbar

    ; 3. Left Pane Chat interior fill
    mov edi,WM_LEFT_X+2
    mov esi,WM_LEFT_Y+2
    mov edx,WM_LEFT_W-4
    mov ecx,WM_LEFT_H-4
    mov r8d,[os_theme+TH_BG_CHAT]
    call fb_rect

    ; 4. Focus borders & title chips
    call wm_draw_focus_borders

    ; 5. Replay recent Chat log in NEW theme colors!
    call wm_chat_replay

    ; 6. Render active Right Pane (HUD / Apps / Live C App)
    call wm_render_right_pane

    ; 7. Bottom shortcut bar
    call wm_draw_bottom_bar
.ret:
    pop rbx
    ret

; ----------------------------------------------------------------------------
; wm_clear_chat() - Clears ONLY the Left Chat pane & scrollback ring!
; ----------------------------------------------------------------------------
wm_clear_chat:
    mov dword [chat_log_head],0
    mov dword [chat_log_count],0
    mov edi,WM_LEFT_X+2
    mov esi,WM_LEFT_Y+2
    mov edx,WM_LEFT_W-4
    mov ecx,WM_LEFT_H-4
    mov r8d,[os_theme+TH_BG_CHAT]
    call fb_rect
    mov byte [font_scale],2
    mov eax,[os_theme+TH_BG_CHAT]
    mov [background],eax
    mov eax,[os_theme+TH_TEXT]
    mov [foreground],eax
    mov dword [cursor_x],24
    mov dword [cursor_y],68
    xor edi,edi
    call tui_hud_refresh
    ret

; ----------------------------------------------------------------------------
; wm_idle_tick() - Periodic ~15 Hz app tick + ~3 Hz telemetry refresh
; Driven purely by RDTSC net_now_ms() (ZERO extra I/O port VMEXITs!).
; ----------------------------------------------------------------------------
wm_idle_tick:
    cmp byte [tui_active],0
    je .ret
    push rax
    push rcx
    push rdx
    push rdi
    push rbx

    call net_now_ms
    mov rbx,rax

    ; 1. ~15 Hz live app on_tick() (every 66 ms) even when focus is in Chat!
    mov rax,rbx
    sub rax,[wm_last_tick_ms]
    cmp rax,66
    jb .chk_hud
    mov [wm_last_tick_ms],rbx
    cmp byte [wm_right_mode],WM_MODE_APP
    jne .chk_hud
    mov edi,[wm_active_app]
    cmp edi,0
    jl .chk_hud
    call app_fs_dispatch_tick

.chk_hud:
    ; 2. ~3 Hz telemetry update (every 350 ms; GSP-RM temp+pstate every ~2.1s)
    mov rax,rbx
    sub rax,[wm_last_hud_ms]
    cmp rax,350
    jb .done
    mov [wm_last_hud_ms],rbx
    xor edi,edi
    inc byte [hud_idle_cnt]
    cmp byte [hud_idle_cnt],6
    jb .do_ref
    mov byte [hud_idle_cnt],0
    mov edi,1
.do_ref:
    call tui_hud_refresh

.done:
    pop rbx
    pop rdi
    pop rdx
    pop rcx
    pop rax
.ret:
    ret

; ----------------------------------------------------------------------------
; wm_toggle_focus() - Toggles FOCUS_CHAT <-> FOCUS_RIGHT
; ----------------------------------------------------------------------------
wm_toggle_focus:
    cmp byte [wm_focus],WM_FOCUS_CHAT
    jne .to_chat
    mov byte [wm_focus],WM_FOCUS_RIGHT
    ; If Right Pane was showing HUD, switch to active app (or Apps launcher)!
    cmp byte [wm_right_mode],WM_MODE_HUD
    jne .upd
    cmp dword [wm_active_app],0
    jl .to_apps
    mov byte [wm_right_mode],WM_MODE_APP
    call wm_render_right_pane
    jmp .upd
.to_apps:
    mov byte [wm_right_mode],WM_MODE_APPS
    call wm_render_right_pane
    jmp .upd
.to_chat:
    mov byte [wm_focus],WM_FOCUS_CHAT
.upd:
    call wm_draw_topbar
    call wm_draw_focus_borders
    ret

; ----------------------------------------------------------------------------
; wm_read_chat_line(rdi=buf, esi=max_len) -> rax = len (NUL-terminated)
; Dual-pane keyboard & focus router! Global hotkeys work in BOTH panes;
; keys in FOCUS_RIGHT drive App Launcher or active C app's on_key(k)!
; ----------------------------------------------------------------------------
wm_read_chat_line:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13d,esi
    xor ebx,ebx
.rd:
    call read_key_dual
    movzx eax,al

    ; === Global Split-Pane Hotkeys (intercepted in ANY focus mode!) ===
    cmp eax,KEY_TAB
    je .hk_tab
    cmp eax,KEY_CTRL_W
    je .hk_tab
    cmp eax,KEY_F1
    je .hk_f1
    cmp eax,KEY_F2
    je .hk_f2
    cmp eax,KEY_F3
    je .hk_f3

    ; Route by active pane focus!
    cmp byte [wm_focus],WM_FOCUS_RIGHT
    je .right_key

    ; === FOCUS_CHAT: normal chat line input ===
    cmp eax,13
    je .enter
    cmp eax,10
    je .enter
    cmp eax,8
    je .back
    cmp eax,127
    je .back
    cmp eax,32
    jb .rd
    cmp eax,126
    ja .rd
    cmp ebx,r13d
    jae .rd
    mov [r12+rbx],al
    inc ebx
    call wm_chat_emit
    jmp .rd

.back:
    test ebx,ebx
    jz .rd
    dec ebx
    mov al,8
    call wm_chat_log_push
    mov al,8
    call emit_serial_only
    mov al,' '
    call emit_serial_only
    mov al,8
    call emit_serial_only
    cmp byte [draw_enabled],0
    je .rd
    mov al,8
    push rbx
    call glyph
    pop rbx
    jmp .rd

.enter:
    mov byte [r12+rbx],0
    call wm_chat_nl
    mov rax,rbx
    pop r13
    pop r12
    pop rbx
    ret

; === Global Hotkey Handlers ===
.hk_tab:
    call wm_toggle_focus
    jmp .rd

.hk_f1:
    mov byte [wm_right_mode],WM_MODE_HUD
    mov byte [wm_focus],WM_FOCUS_CHAT
    call wm_draw_topbar
    call wm_draw_focus_borders
    call wm_render_right_pane
    jmp .rd

.hk_f2:
    mov byte [wm_right_mode],WM_MODE_APPS
    call wm_draw_topbar
    call wm_draw_focus_borders
    call wm_render_right_pane
    jmp .rd

.hk_f3:
    cmp dword [wm_active_app],0
    jl .rd
    mov byte [wm_right_mode],WM_MODE_APP
    call wm_draw_topbar
    call wm_draw_focus_borders
    call wm_render_right_pane
    jmp .rd

; === FOCUS_RIGHT: Esc returns to Chat, else drive Launcher or live C App ===
.right_key:
    cmp eax,KEY_ESC
    jne .rk_not_esc
    mov byte [wm_focus],WM_FOCUS_CHAT
    call wm_draw_topbar
    call wm_draw_focus_borders
    jmp .rd

.rk_not_esc:
    cmp byte [wm_right_mode],WM_MODE_APPS
    je .rk_launcher
    cmp byte [wm_right_mode],WM_MODE_APP
    jne .rd
    ; Dispatch key straight to active C app's on_key(k) + on_draw()!
    mov edi,[wm_active_app]
    cmp edi,0
    jl .rd
    mov esi,eax
    call app_fs_dispatch_key
    jmp .rd

.rk_launcher:
    cmp eax,KEY_UP
    je .ln_up
    cmp eax,'k'
    je .ln_up
    cmp eax,KEY_DOWN
    je .ln_dn
    cmp eax,'j'
    je .ln_dn
    cmp eax,13
    je .ln_run
    cmp eax,10
    je .ln_run
    cmp eax,'1'
    jb .rd
    cmp eax,'9'
    ja .rd
    sub eax,'1'
    mov edi,eax
    call wm_launcher_nth_slot
    cmp eax,0
    jl .rd
    jmp .ln_launch
.ln_up:
    cmp dword [wm_apps_sel],0
    jle .rd
    dec dword [wm_apps_sel]
    call wm_draw_apps_launcher
    jmp .rd
.ln_dn:
    mov edi,[wm_apps_sel]
    inc edi
    call wm_launcher_nth_slot
    cmp eax,0
    jl .rd
    inc dword [wm_apps_sel]
    call wm_draw_apps_launcher
    jmp .rd
.ln_run:
    mov edi,[wm_apps_sel]
    call wm_launcher_nth_slot
    cmp eax,0
    jl .rd
.ln_launch:
    mov [wm_active_app],eax
    mov byte [wm_right_mode],WM_MODE_APP
    call wm_draw_topbar
    call wm_draw_focus_borders
    call wm_render_right_pane
    jmp .rd

; ----------------------------------------------------------------------------
; wm_bg_pump() - Non-blocking interactive input + ~22 Hz live app tick DURING
; active LLM generation! Lets the user press TAB/F1-F3/ESC, play live C apps
; in the Right Pane, or switch apps while Qwen4 streams tokens & hot-reloads!
; ----------------------------------------------------------------------------
wm_bg_pump:
    cmp byte [tui_active],0
    je .ret
    push rbx
    push r12
    push r13
    mov r12d,8                          ; drain up to 8 queued keys per token
.k_lp:
    call try_read_key_dual
    test eax,eax
    jz .do_tick
    movzx ebx,al

    ; Global hotkeys (work regardless of focus!)
    cmp ebx,KEY_TAB
    je .bg_tab
    cmp ebx,KEY_CTRL_W
    je .bg_tab
    cmp ebx,KEY_F1
    je .bg_f1
    cmp ebx,KEY_F2
    je .bg_f2
    cmp ebx,KEY_F3
    je .bg_f3

    ; Right-pane keys when focused on App / Launcher
    cmp byte [wm_focus],WM_FOCUS_RIGHT
    jne .k_next
    cmp ebx,KEY_ESC
    je .bg_esc
    cmp byte [wm_right_mode],WM_MODE_APPS
    je .bg_launcher
    cmp byte [wm_right_mode],WM_MODE_APP
    jne .k_next
    mov edi,[wm_active_app]
    cmp edi,0
    jl .k_next
    mov esi,ebx
    call app_fs_dispatch_key
    jmp .k_next

.bg_tab:
    call wm_toggle_focus
    jmp .k_next
.bg_f1:
    mov byte [wm_right_mode],WM_MODE_HUD
    mov byte [wm_focus],WM_FOCUS_CHAT
    call wm_draw_topbar
    call wm_draw_focus_borders
    call wm_render_right_pane
    jmp .k_next
.bg_f2:
    mov byte [wm_right_mode],WM_MODE_APPS
    mov byte [wm_focus],WM_FOCUS_RIGHT
    call wm_draw_topbar
    call wm_draw_focus_borders
    call wm_render_right_pane
    jmp .k_next
.bg_f3:
    cmp dword [wm_active_app],0
    jl .k_next
    mov byte [wm_right_mode],WM_MODE_APP
    mov byte [wm_focus],WM_FOCUS_RIGHT
    call wm_draw_topbar
    call wm_draw_focus_borders
    call wm_render_right_pane
    jmp .k_next
.bg_esc:
    mov byte [wm_focus],WM_FOCUS_CHAT
    call wm_draw_topbar
    call wm_draw_focus_borders
    jmp .k_next

.bg_launcher:
    cmp ebx,KEY_UP
    je .bgl_up
    cmp ebx,'k'
    je .bgl_up
    cmp ebx,KEY_DOWN
    je .bgl_dn
    cmp ebx,'j'
    je .bgl_dn
    cmp ebx,13
    je .bgl_run
    cmp ebx,10
    je .bgl_run
    cmp ebx,'1'
    jb .k_next
    cmp ebx,'9'
    ja .k_next
    sub ebx,'1'
    mov edi,ebx
    call wm_launcher_nth_slot
    cmp eax,0
    jl .k_next
    jmp .bgl_launch
.bgl_up:
    cmp dword [wm_apps_sel],0
    jle .k_next
    dec dword [wm_apps_sel]
    call wm_draw_apps_launcher
    jmp .k_next
.bgl_dn:
    mov edi,[wm_apps_sel]
    inc edi
    call wm_launcher_nth_slot
    cmp eax,0
    jl .k_next
    inc dword [wm_apps_sel]
    call wm_draw_apps_launcher
    jmp .k_next
.bgl_run:
    mov edi,[wm_apps_sel]
    call wm_launcher_nth_slot
    cmp eax,0
    jl .k_next
.bgl_launch:
    mov [wm_active_app],eax
    mov byte [wm_right_mode],WM_MODE_APP
    call wm_draw_topbar
    call wm_draw_focus_borders
    call wm_render_right_pane

.k_next:
    dec r12d
    jnz .k_lp

.do_tick:
    ; Drive live C app on_tick() at ~22 Hz (every 45 ms) while GPU decodes!
    cmp byte [wm_right_mode],WM_MODE_APP
    jne .done
    mov edi,[wm_active_app]
    cmp edi,0
    jl .done
    call net_now_ms
    mov r13,rax
    sub rax,[wm_last_tick_ms]
    cmp rax,45
    jb .done
    mov [wm_last_tick_ms],r13
    mov edi,[wm_active_app]
    call app_fs_dispatch_tick

.done:
    pop r13
    pop r12
    pop rbx
.ret:
    ret

; ============================================================================
; Strictly Clipped <os.h> Drawing Primitives & tc_os_call() Backend for tiny_c
; Every pixel is strictly clipped to Right Pane App Canvas [796..1259] x [92..755]!
; ============================================================================

; app_clip_rect(edi=rx, esi=ry, edx=rw, ecx=rh, r8d=rgb)
app_clip_rect:
    test edx,edx
    jle .ret
    test ecx,ecx
    jle .ret
    cmp edi,0
    jge .x0
    add edx,edi
    xor edi,edi
    test edx,edx
    jle .ret
.x0:
    cmp esi,0
    jge .y0
    add ecx,esi
    xor esi,esi
    test ecx,ecx
    jle .ret
.y0:
    cmp edi,APP_CANVAS_W
    jge .ret
    mov eax,APP_CANVAS_W
    sub eax,edi
    cmp edx,eax
    jle .w_ok
    mov edx,eax
.w_ok:
    cmp esi,APP_CANVAS_H
    jge .ret
    mov eax,APP_CANVAS_H
    sub eax,esi
    cmp ecx,eax
    jle .h_ok
    mov ecx,eax
.h_ok:
    add edi,APP_CANVAS_X
    add esi,APP_CANVAS_Y
    jmp fb_rect
.ret:
    ret

; app_clip_box(edi=rx, esi=ry, edx=rw, ecx=rh, r8d=fill_rgb, r9d=border_rgb)
app_clip_box:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d,edi
    mov r13d,esi
    mov r14d,edx
    mov r15d,ecx
    mov ebx,r9d
    call app_clip_rect
    ; Top
    mov edi,r12d
    mov esi,r13d
    mov edx,r14d
    mov ecx,1
    mov r8d,ebx
    call app_clip_rect
    ; Bottom
    mov edi,r12d
    lea esi,[r13d+r15d-1]
    mov edx,r14d
    mov ecx,1
    mov r8d,ebx
    call app_clip_rect
    ; Left
    mov edi,r12d
    mov esi,r13d
    mov edx,1
    mov ecx,r15d
    mov r8d,ebx
    call app_clip_rect
    ; Right
    lea edi,[r12d+r14d-1]
    mov esi,r13d
    mov edx,1
    mov ecx,r15d
    mov r8d,ebx
    call app_clip_rect
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; app_clip_text1x(edi=rx, esi=ry, rdx=zstr, ecx=rgb, r9=max_end_ptr)
app_clip_text1x:
    push rbx
    push r12
    push r13
    push r14
    cmp esi,0
    jl .done
    cmp esi,APP_CANVAS_H - 8
    jg .done
    mov ebx,edi
    mov r12d,esi
    add r12d,APP_CANVAS_Y
    mov r13,rdx
    mov r14,r9
.lp:
    cmp r13,r14
    jae .done
    mov al,[r13]
    inc r13
    test al,al
    jz .done
    cmp ebx,0
    jl .nxt
    cmp ebx,APP_CANVAS_W - 8
    jg .done
    lea edi,[ebx+APP_CANVAS_X]
    mov esi,r12d
    mov r8d,0xff000000                  ; transparent bg!
    call fb_glyph1x
.nxt:
    add ebx,8
    jmp .lp
.done:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; app_clip_text2x(edi=rx, esi=ry, rdx=zstr, ecx=rgb, r9=max_end_ptr)
app_clip_text2x:
    push rbx
    push r12
    push r13
    push r14
    cmp esi,0
    jl .done
    cmp esi,APP_CANVAS_H - 16
    jg .done
    mov ebx,edi
    mov r12d,esi
    add r12d,APP_CANVAS_Y
    mov r13,rdx
    mov r14,r9
    sub rsp,16
.lp:
    cmp r13,r14
    jae .fin
    mov al,[r13]
    inc r13
    test al,al
    jz .fin
    cmp ebx,0
    jl .nxt
    cmp ebx,APP_CANVAS_W - 16
    jg .fin
    mov [rsp],al
    mov byte [rsp+1],0
    lea edi,[ebx+APP_CANVAS_X]
    mov esi,r12d
    mov rdx,rsp
    mov r8d,0xff000000                  ; transparent bg!
    call fb_text2x
.nxt:
    add ebx,16
    jmp .lp
.fin:
    add rsp,16
.done:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; tc_os_call(edi=fn_id, rsi=args_u64, edx=nargs, rcx=data_base) -> rax
; Called directly from tiny_c_exec for all <os.h> graphics & telemetry calls!
; ----------------------------------------------------------------------------
tc_os_call:
    push rbx
    push r12
    push r13
    mov ebx,edi                         ; fn_id
    mov r12,rsi                         ; args
    mov r13,rcx                         ; data_base

    cmp ebx,SYS_CLEAR
    je .do_clear
    cmp ebx,SYS_RECT
    je .do_rect
    cmp ebx,SYS_BOX
    je .do_box
    cmp ebx,SYS_TEXT
    je .do_text
    cmp ebx,SYS_TEXT2
    je .do_text2
    cmp ebx,SYS_NUM
    je .do_num
    cmp ebx,SYS_NUM2
    je .do_num2
    cmp ebx,SYS_WIN_W
    je .do_winw
    cmp ebx,SYS_WIN_H
    je .do_winh
    cmp ebx,SYS_TIME_MS
    je .do_time
    cmp ebx,SYS_GPU_TEMP
    je .do_temp
    cmp ebx,SYS_VRAM_USED
    je .do_vused
    cmp ebx,SYS_VRAM_TOTAL
    je .do_vtot
    cmp ebx,SYS_LAST_TPS
    je .do_tps
    xor eax,eax
    jmp .ret

.do_clear:
    xor edi,edi
    xor esi,esi
    mov edx,APP_CANVAS_W
    mov ecx,APP_CANVAS_H
    mov r8d,[r12+0]
    call app_clip_rect
    xor eax,eax
    jmp .ret

.do_rect:
    mov edi,[r12+0]
    mov esi,[r12+8]
    mov edx,[r12+16]
    mov ecx,[r12+24]
    mov r8d,[r12+32]
    call app_clip_rect
    xor eax,eax
    jmp .ret

.do_box:
    mov edi,[r12+0]
    mov esi,[r12+8]
    mov edx,[r12+16]
    mov ecx,[r12+24]
    mov r8d,[r12+32]
    mov r9d,[r12+40]
    call app_clip_box
    xor eax,eax
    jmp .ret

.do_text:
    mov rax,[r12+16]
    cmp rax,TC_DATA_GUARD
    jb .zero
    cmp rax,TC_DATA_TOTAL
    jae .zero
    mov edi,[r12+0]
    mov esi,[r12+8]
    lea rdx,[r13+rax]
    mov ecx,[r12+24]
    lea r9,[r13+TC_DATA_TOTAL]
    call app_clip_text1x
    jmp .zero

.do_text2:
    mov rax,[r12+16]
    cmp rax,TC_DATA_GUARD
    jb .zero
    cmp rax,TC_DATA_TOTAL
    jae .zero
    mov edi,[r12+0]
    mov esi,[r12+8]
    lea rdx,[r13+rax]
    mov ecx,[r12+24]
    lea r9,[r13+TC_DATA_TOTAL]
    call app_clip_text2x
    jmp .zero

.do_num:
    sub rsp,32
    mov rdi,rsp
    mov rsi,[r12+16]
    call tui_fmt_s64
    mov edi,[r12+0]
    mov esi,[r12+8]
    mov rdx,rsp
    mov ecx,[r12+24]
    lea r9,[rsp+31]
    call app_clip_text1x
    add rsp,32
    jmp .zero

.do_num2:
    sub rsp,32
    mov rdi,rsp
    mov rsi,[r12+16]
    call tui_fmt_s64
    mov edi,[r12+0]
    mov esi,[r12+8]
    mov rdx,rsp
    mov ecx,[r12+24]
    lea r9,[rsp+31]
    call app_clip_text2x
    add rsp,32
    jmp .zero

.do_winw:
    mov eax,APP_CANVAS_W
    jmp .ret
.do_winh:
    mov eax,APP_CANVAS_H
    jmp .ret
.do_time:
    call net_now_ms
    jmp .ret
.do_temp:
    mov eax,[hud_temp_c]
    jmp .ret
.do_vused:
    mov rax,[m1_usable_fb]
    shr rax,20
    mov rcx,[m2_vram_limit]
    sub rcx,[m2_vram_cur]
    shr rcx,20
    sub rax,rcx
    jns .ret
    xor eax,eax
    jmp .ret
.do_vtot:
    mov rax,[m1_usable_fb]
    shr rax,20
    jmp .ret
.do_tps:
    mov rax,[q35_hud_metrics+HM_CUR_TPS10]
    xor edx,edx
    mov ecx,10
    div rcx
    jmp .ret

.zero:
    xor eax,eax
.ret:
    pop r13
    pop r12
    pop rbx
    ret
