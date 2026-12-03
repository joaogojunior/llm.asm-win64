; ============================================================================
; gpu/tui_hud.inc - Pure x86-64 NASM TUI & Live nvtop-Style GPU HUD (1280x800)
;
; Zero Linux, Zero C, Zero ncurses: direct 32-bit ARGB GOP framebuffer drawing
; + live GA102 BAR0 hardware telemetry (Die Temp 0x020460, PGRAPH 0x400700,
; PCIe LinkSta ECAM, GDDR6X VRAM accounting, R610 GSP-RM P-state 0x20802068).
; Included only under -DQWEN35_ENGINE.
; ============================================================================

; Color palette (0x00RRGGBB)
%define TUI_BG_CANVAS       0x00090d14
%define TUI_BG_PANEL        0x000f1520
%define TUI_BG_CHAT         0x000d1117
%define TUI_BG_BAR          0x00131b29
%define TUI_BG_PLOT         0x000a1019
%define TUI_BG_TRACK        0x00162032
%define TUI_BORDER          0x00243247
%define TUI_GRID            0x00182436
%define TUI_CYAN            0x0038bdf8
%define TUI_TEAL            0x0022d3ee
%define TUI_GREEN           0x0022c55e
%define TUI_LIME            0x004ade80
%define TUI_AMBER           0x00f59e0b
%define TUI_RED             0x00f43f5e
%define TUI_VIOLET          0x00a78bfa
%define TUI_TEXT            0x00e6edf3
%define TUI_MUTED           0x007d8ea3
%define TUI_DIM             0x00475569

; GA102 BAR0 & R610 GSP-RM live telemetry constants
%define NV_THERM_TSENSOR    0x00020460  ; fallback direct BAR0 thermal sensor
%define NV_PGRAPH_STATUS    0x00400700  ; bit 0  = GR/Compute engine busy
%define M2_CTRL_PERF_PSTATE 0x20802068  ; NV2080_CTRL_CMD_PERF_GET_CURRENT_PSTATE (4B)
%define M2_CTRL_THERM_EXEC2 0x20808513  ; NV2080_CTRL_CMD_THERMAL_SYSTEM_EXECUTE_V2_PHYSICAL (1432B)
%define THERM_OP_READ_SENS  0x00001500  ; NV2080_CTRL_THERMAL_SYSTEM_GET_STATUS_SENSOR_READING_OPCODE

; Layout constants (1280 x 800)
%define CHAT_BOX_X          12
%define CHAT_BOX_Y          58
%define CHAT_BOX_W          864
%define CHAT_BOX_H          704
%define HUD_X               888
%define HUD_W               380
%define HUD_IN_X            900
%define HUD_IN_W            356

; Shared metrics struct offsets (populated by bm_qwen35_main.asm)
%define HM_CTX_POS          0
%define HM_CTX_MAX          8
%define HM_CUR_TPS10        16
%define HM_PEAK_TPS10       24
%define HM_TOTAL_GEN        32
%define HM_TURNS            40
%define HM_LAYERS           48
%define HM_EXPERTS          56
%define HM_WTS_MB           64
%define HM_KV_MB            72
%define HM_INFERRING        80
%define HM_THINK_ON         84
%define HM_IS_35B           88

; ----------------------------------------------------------------------------
; fb_rect(edi=x, esi=y, edx=w, ecx=h, r8d=color)
; ----------------------------------------------------------------------------
fb_rect:
    push rbx
    push r10
    push r11
    test edx,edx
    jle .done
    test ecx,ecx
    jle .done
    mov r10d,[stride]
    mov eax,esi
    imul rax,r10
    mov ebx,edi
    add rax,rbx
    mov r11,[fb]
    lea r11,[r11+rax*4]                 ; start pixel ptr
    shl r10,2                           ; pitch bytes
    mov eax,r8d
.row:
    mov rdi,r11
    mov ebx,ecx
    mov ecx,edx
    rep stosd
    mov ecx,ebx
    add r11,r10
    dec ecx
    jnz .row
.done:
    pop r11
    pop r10
    pop rbx
    ret

; ----------------------------------------------------------------------------
; fb_box(edi=x, esi=y, edx=w, ecx=h, r8d=fill_col, r9d=border_col)
; ----------------------------------------------------------------------------
fb_box:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d,edi                        ; x
    mov r13d,esi                        ; y
    mov r14d,edx                        ; w
    mov r15d,ecx                        ; h
    mov ebx,r9d                         ; border_col
    ; Interior fill
    call fb_rect
    ; Top border
    mov edi,r12d
    mov esi,r13d
    mov edx,r14d
    mov ecx,1
    mov r8d,ebx
    call fb_rect
    ; Bottom border
    mov edi,r12d
    lea esi,[r13d+r15d-1]
    mov edx,r14d
    mov ecx,1
    mov r8d,ebx
    call fb_rect
    ; Left border
    mov edi,r12d
    mov esi,r13d
    mov edx,1
    mov ecx,r15d
    mov r8d,ebx
    call fb_rect
    ; Right border
    lea edi,[r12d+r14d-1]
    mov esi,r13d
    mov edx,1
    mov ecx,r15d
    mov r8d,ebx
    call fb_rect
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; fb_glyph1x(edi=x, esi=y, al=ch, ecx=fg, r8d=bg)
; ----------------------------------------------------------------------------
fb_glyph1x:
    push rbx
    push rdx
    push r9
    push r10
    push r11
    cmp al,32
    jb .done
    cmp al,126
    ja .done
    movzx ebx,al
    sub ebx,32
    lea r11,[font]
    lea r11,[r11+rbx*8]
    mov eax,esi
    mov r9d,[stride]
    imul rax,r9
    mov edx,edi
    add rax,rdx
    mov r10,[fb]
    lea r10,[r10+rax*4]
    shl r9,2
    mov edx,8
.row:
    mov bl,[r11]
    inc r11
    mov rax,r10
    push rdx
    mov edx,8
.px:
    shr bl,1
    mov [rax],r8d
    jnc .bg
    mov [rax],ecx
.bg:
    add rax,4
    dec edx
    jnz .px
    pop rdx
    add r10,r9
    dec edx
    jnz .row
.done:
    pop r11
    pop r10
    pop r9
    pop rdx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; fb_text1x(edi=x, esi=y, rdx=zstr, ecx=fg, r8d=bg) -> eax=end_x
; ----------------------------------------------------------------------------
fb_text1x:
    push rbx
    push r12
    mov r12,rdx
    mov ebx,edi
.lp:
    mov al,[r12]
    inc r12
    test al,al
    jz .done
    mov edi,ebx
    call fb_glyph1x
    add ebx,8
    jmp .lp
.done:
    mov eax,ebx
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; fb_text2x(edi=x, esi=y, rdx=zstr, ecx=fg, r8d=bg) -> eax=end_x
; Draws crisp 16x16 bold pixels directly to [fb] (zero serial spam).
; ----------------------------------------------------------------------------
fb_text2x:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdx                         ; str
    mov r13d,edi                        ; x
    mov r14d,esi                        ; y
    mov r15d,[stride]
    shl r15,2                           ; pitch bytes
.ch:
    movzx eax,byte [r12]
    inc r12
    test al,al
    jz .done
    cmp al,32
    jb .next
    cmp al,126
    ja .next
    sub eax,32
    lea rbx,[font]
    lea rbx,[rbx+rax*8]
    mov eax,r14d
    mov edx,[stride]
    imul rax,rdx
    mov edx,r13d
    add rax,rdx
    mov rdi,[fb]
    lea rdi,[rdi+rax*4]
    mov edx,8
.row:
    mov al,[rbx]
    inc rbx
    mov rsi,rdi
    lea r9,[rdi+r15]
    push rdx
    mov edx,8
.px:
    shr al,1
    mov r10d,r8d
    jnc .put
    mov r10d,ecx
.put:
    mov [rsi],r10d
    mov [rsi+4],r10d
    mov [r9],r10d
    mov [r9+4],r10d
    add rsi,8
    add r9,8
    dec edx
    jnz .px
    pop rdx
    lea rdi,[rdi+r15*2]
    dec edx
    jnz .row
.next:
    add r13d,16
    jmp .ch
.done:
    mov eax,r13d
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; tui_fmt_u64(rdi=buf, rsi=val, edx=min_width, cl=pad_ch) -> rax=buf
; Formats unsigned integer into NUL-terminated buffer with optional left-pad.
; ----------------------------------------------------------------------------
tui_fmt_u64:
    push rbx
    push r12
    push r13
    sub rsp,32
    mov r12,rdi
    mov r13d,edx
    movzx ebx,cl
    lea r8,[rsp+31]
    mov byte [r8],0
    mov rax,rsi
    xor r9d,r9d                         ; digit count
    test rax,rax
    jnz .div
    dec r8
    mov byte [r8],'0'
    inc r9d
    jmp .pad
.div:
    test rax,rax
    jz .pad
    xor edx,edx
    mov rcx,10
    div rcx
    add dl,'0'
    dec r8
    mov [r8],dl
    inc r9d
    jmp .div
.pad:
    mov rdi,r12
    cmp r9d,r13d
    jae .cp
    mov ecx,r13d
    sub ecx,r9d
    mov al,bl
    rep stosb
.cp:
    mov rsi,r8
    mov ecx,r9d
    inc ecx                             ; include NUL
    rep movsb
    mov rax,r12
    add rsp,32
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; tui_fmt_hex16(rdi=dst4, eax=u16) - writes 4 uppercase hex digits (no NUL)
; ----------------------------------------------------------------------------
tui_fmt_hex16:
    push rcx
    push rdx
    mov ecx,4
.lp:
    rol ax,4
    mov dl,al
    and dl,0x0f
    add dl,'0'
    cmp dl,'9'
    jbe .st
    add dl,7
.st:
    mov [rdi],dl
    inc rdi
    dec ecx
    jnz .lp
    pop rdx
    pop rcx
    ret

; ----------------------------------------------------------------------------
; tui_fmt_fixed1(rdi=buf, rsi=val_x10) -> formats e.g. 2142 as "214.2"
; ----------------------------------------------------------------------------
tui_fmt_fixed1:
    push rbx
    push r12
    mov r12,rdi
    mov rax,rsi
    xor edx,edx
    mov rcx,10
    div rcx                             ; rax=int, rdx=frac
    mov rbx,rdx
    mov rdi,r12
    mov rsi,rax
    xor edx,edx
    mov cl,' '
    call tui_fmt_u64
    ; Find NUL
    mov rdi,r12
.z:
    cmp byte [rdi],0
    je .dot
    inc rdi
    jmp .z
.dot:
    mov byte [rdi],'.'
    add bl,'0'
    mov [rdi+1],bl
    mov byte [rdi+2],0
    mov rax,r12
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; tui_draw_seg_bar(edi=x, esi=y, edx=w, ecx=h, r8d=pct_0_100, r9d=fill_col)
; Draws sleek nvtop-style segmented LED progress bar.
; ----------------------------------------------------------------------------
tui_draw_seg_bar:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d,edi                        ; x
    mov r13d,esi                        ; y
    mov r14d,edx                        ; w
    mov r15d,ecx                        ; h
    push r8                             ; pct
    push r9                             ; fill_col
    ; Outer frame
    mov r8d,TUI_BG_TRACK
    mov r9d,TUI_BORDER
    call fb_box
    pop r9                              ; fill_col
    pop r8                              ; pct
    cmp r8d,100
    jbe .pct_ok
    mov r8d,100
.pct_ok:
    ; Compute filled pixel width inside 2px inner padding
    lea eax,[r14d-4]
    imul eax,r8d
    xor edx,edx
    mov ecx,100
    div ecx
    mov ebx,eax                         ; filled_px
    ; Draw 4px wide vertical segments spaced by 2px (stride 6px)
    xor ecx,ecx                         ; cur_dx
    lea r14d,[r14d-4]                   ; max_dx
.seg:
    lea eax,[ecx+4]
    cmp eax,r14d
    ja .done
    push rcx
    push r9
    lea edi,[r12d+2]
    add edi,ecx
    lea esi,[r13d+2]
    mov edx,4
    lea eax,[r15d-4]
    cmp ecx,ebx
    jb .lit
    mov r8d,0x001b273a
    jmp .draw
.lit:
    mov r8d,r9d
.draw:
    mov ecx,eax
    call fb_rect
    pop r9
    pop rcx
    add ecx,6
    jmp .seg
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; tui_draw_spark(edi=x, esi=y, edx=w, ecx=h, r8=hist_ptr, r9d=count,
;                r10d=bar_col, r11d=cap_col)
; Draws nvtop-style scrolling bar chart with horizontal gridlines.
; ----------------------------------------------------------------------------
tui_draw_spark:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,40
    mov [rsp+0],edi                     ; box x
    mov [rsp+4],esi                     ; box y
    mov [rsp+8],edx                     ; box w
    mov [rsp+12],ecx                    ; box h
    mov [rsp+16],r8                     ; hist_ptr (u8[count], 0..100)
    mov [rsp+24],r9d                    ; count
    mov [rsp+28],r10d                   ; bar_col
    mov [rsp+32],r11d                   ; cap_col

    ; Plot background + border
    mov r8d,TUI_BG_PLOT
    mov r9d,TUI_BORDER
    call fb_box

    ; Draw 25%, 50%, 75% faint horizontal gridlines inside plot
    mov ebx,1
.grid:
    mov eax,[rsp+12]
    sub eax,4
    imul eax,ebx
    shr eax,2
    add eax,[rsp+4]
    add eax,2
    mov edi,[rsp+0]
    add edi,2
    mov esi,eax
    mov edx,[rsp+8]
    sub edx,4
    mov ecx,1
    mov r8d,TUI_GRID
    call fb_rect
    inc ebx
    cmp ebx,4
    jb .grid

    ; Compute per-bar step & width: plot_w = w - 34 (leave 30px left margin for axis)
    mov eax,[rsp+8]
    sub eax,34
    xor edx,edx
    mov ecx,[rsp+24]
    div ecx                             ; eax = step_px
    cmp eax,2
    jae .step_ok
    mov eax,2
.step_ok:
    mov r14d,eax                        ; step_px
    lea r15d,[eax-1]                    ; bar_w = step_px - 1 (1px gap)
    cmp r15d,1
    jae .bw_ok
    mov r15d,1
.bw_ok:
    ; Draw left axis labels ("100"/"50"/"0" for 40-col util, "250"/"125"/"0" for 32-col tok/s)
    mov edi,[rsp+0]
    add edi,4
    mov esi,[rsp+4]
    add esi,4
    lea rdx,[k_ax_100]
    cmp dword [rsp+24],32
    jne .ax_hi
    lea rdx,[k_ax_250]
.ax_hi:
    mov ecx,TUI_DIM
    mov r8d,TUI_BG_PLOT
    call fb_text1x

    mov edi,[rsp+0]
    add edi,4
    mov esi,[rsp+12]
    shr esi,1
    add esi,[rsp+4]
    sub esi,4
    lea rdx,[k_ax_50]
    cmp dword [rsp+24],32
    jne .ax_mid
    lea rdx,[k_ax_125]
.ax_mid:
    mov ecx,TUI_DIM
    mov r8d,TUI_BG_PLOT
    call fb_text1x

    mov edi,[rsp+0]
    add edi,4
    mov esi,[rsp+4]
    add esi,[rsp+12]
    sub esi,11
    lea rdx,[k_ax_0]
    mov ecx,TUI_DIM
    mov r8d,TUI_BG_PLOT
    call fb_text1x

    ; Draw each column bar from oldest (i=0) to newest (i=count-1)
    xor r12d,r12d                       ; i = 0
    mov r13d,[rsp+0]
    add r13d,30                         ; cur_x
.bar:
    cmp r12d,[rsp+24]
    jae .done
    mov rax,[rsp+16]
    movzx eax,byte [rax+r12]
    cmp eax,100
    jbe .v_ok
    mov eax,100
.v_ok:
    test eax,eax
    jz .next_bar
    ; bar_h = (val * (h - 6)) / 100
    mov ecx,[rsp+12]
    sub ecx,6
    imul eax,ecx
    xor edx,edx
    mov ebx,100
    div ebx
    test eax,eax
    jnz .bh_ok
    mov eax,1
.bh_ok:
    mov ebx,eax                         ; bar_h
    ; top_y = box_y + box_h - 3 - bar_h
    mov esi,[rsp+4]
    add esi,[rsp+12]
    sub esi,3
    sub esi,ebx
    ; Main body
    mov edi,r13d
    mov edx,r15d
    mov ecx,ebx
    mov r8d,[rsp+28]
    call fb_rect
    ; Bright 2px top cap
    mov edi,r13d
    mov edx,r15d
    mov ecx,2
    cmp ebx,2
    cmovb ecx,ebx
    mov r8d,[rsp+32]
    call fb_rect
.next_bar:
    add r13d,r14d
    inc r12d
    jmp .bar
.done:
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; tui_probe_hw_info() - Read PCIe LinkSta (Gen/Width) & P-State once at init
; ----------------------------------------------------------------------------
tui_probe_hw_info:
    push rbx
    push rcx
    ; Default fallback Gen3 x16
    mov dword [hud_pcie_gen],3
    mov dword [hud_pcie_width],16
    mov dword [hud_pstate_num],0
    ; Walk PCIe capability list in ECAM for Cap ID 0x10 (PCI Express)
    mov rbx,[gpu_ecam]
    test rbx,rbx
    jz .no_ecam
    movzx ecx,byte [rbx+0x34]
    and ecx,0xfc
.cap_lp:
    test ecx,ecx
    jz .no_ecam
    cmp byte [rbx+rcx],0x10
    je .cap_found
    movzx ecx,byte [rbx+rcx+1]
    and ecx,0xfc
    jmp .cap_lp
.cap_found:
    movzx eax,word [rbx+rcx+0x12]       ; Link Status Register (LnkSta)
    mov edx,eax
    and edx,0x0f                        ; Current Link Speed (1=Gen1..4=Gen4)
    test edx,edx
    jz .no_ecam
    mov [hud_pcie_gen],edx
    shr eax,4
    and eax,0x3f                        ; Negotiated Link Width (x1..x16)
    test eax,eax
    jz .no_ecam
    mov [hud_pcie_width],eax
.no_ecam:
    ; Initialize uptime & idle timer anchors from ACPI PM timer
    mov dx,[timer_port]
    test dx,dx
    jz .no_tmr
    in eax,dx
    and eax,0xffffff
    mov [hud_pm_last],eax
    mov [hud_idle_pm],eax
.no_tmr:
    mov qword [hud_uptime_ticks],0
    mov qword [hud_wait_busy],0
    mov qword [hud_wait_tot],0
    mov byte [hud_cur_gpu_pct],0
    ; Zero history buffers
    lea rdi,[hud_gpu_hist]
    xor eax,eax
    mov ecx,40
    rep stosb
    lea rdi,[hud_tps_hist]
    mov ecx,32
    rep stosb
    ; Query initial P-State & Die Temperature via R610 GSP-RM
    call tui_query_pstate
    call tui_query_temp
    pop rcx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; tui_query_temp() - Live GPU Die Temp via R610 GSP-RM THERMAL_SYSTEM_EXECUTE_V2_PHYSICAL
; ----------------------------------------------------------------------------
tui_query_temp:
    push rbx
    push rdi
    push rcx
    lea rdi,[m2_params]
    mov ecx,1432
    call m2_zero
    mov dword [m2_params+0],1           ; clientAPIVersion = 1
    mov dword [m2_params+4],0           ; clientAPIRevision = 0
    mov dword [m2_params+8],44          ; sizeof(NV2080_CTRL_THERMAL_SYSTEM_INSTRUCTION)
    mov dword [m2_params+12],0          ; executeFlags = 0
    mov dword [m2_params+16],0          ; successfulInstructions = 0
    mov dword [m2_params+20],1          ; instructionListSize = 1
    mov dword [m2_params+24+8],THERM_OP_READ_SENS
    mov dword [m2_params+24+12],0       ; sensorIndex = 0 (GPU Die)
    ; Suppress any error text into chat viewport if firmware rejects control
    mov bl,[draw_enabled]
    mov byte [draw_enabled],0
    mov edi,[m2_static_sum+24]          ; hInternalClient
    mov esi,[m2_static_sum+40]          ; hInternalSubdevice
    mov edx,M2_CTRL_THERM_EXEC2
    lea rcx,[m2_params]
    mov r8d,1432
    call m2_rm_control
    mov [draw_enabled],bl
    test eax,eax
    jz .done
    cmp dword [m2_params+24+4],0        ; executed != 0?
    je .done
    cmp dword [m2_params+24+0],0        ; result == NV_OK?
    jne .done
    mov eax,[m2_params+24+16]           ; s32 reading (C or F24.8)
    test eax,eax
    jle .done
    cmp eax,200
    jbe .got_c
    shr eax,8
.got_c:
    mov [hud_temp_c],eax
.done:
    pop rcx
    pop rdi
    pop rbx
    ret

; ----------------------------------------------------------------------------
; tui_query_pstate() - Calls NV2080_CTRL_CMD_PERF_GET_CURRENT_PSTATE (0x20802068)
; ----------------------------------------------------------------------------
tui_query_pstate:
    push rbx
    mov bl,[draw_enabled]
    mov byte [draw_enabled],0
    mov dword [m2_params],0
    mov edi,M2_H_CLIENT
    mov esi,M2_H_SUBDEV
    mov edx,M2_CTRL_PERF_PSTATE
    lea rcx,[m2_params]
    mov r8d,4
    call m2_rm_control
    mov [draw_enabled],bl
    test eax,eax
    jz .done
    mov eax,[m2_params]
    test eax,eax
    jz .done
    bsr ecx,eax
    mov [hud_pstate_num],ecx
.done:
    pop rbx
    ret

; ----------------------------------------------------------------------------
; tui_tick_uptime() - Accumulate ACPI PM timer (3,579,545 Hz) into hud_uptime_ticks
; ----------------------------------------------------------------------------
tui_tick_uptime:
    push rdx
    mov dx,[timer_port]
    test dx,dx
    jz .done
    in eax,dx
    and eax,0xffffff
    mov edx,eax
    sub edx,[hud_pm_last]
    and edx,0xffffff
    add [hud_uptime_ticks],rdx
    mov [hud_pm_last],eax
.done:
    pop rdx
    ret

; ----------------------------------------------------------------------------
; tui_push_gpu_sample() - Samples BAR0 Die Temp (0x020460) + GPU Core Load %
;                         and pushes into 40-slot rolling nvtop sparkline!
; ----------------------------------------------------------------------------
tui_push_gpu_sample:
    push rbx
    push rcx
    push rdx
    push rdi
    push rsi

    ; 1. Update live GA102 die temp directly from BAR0 0x020460
    mov rbx,[gpu_bar0]
    test rbx,rbx
    jz .no_t
    mov eax,[rbx+NV_THERM_TSENSOR]
    test eax,0x20000000
    jz .no_t
    and eax,0x0001fff8
    shr eax,8
    mov [hud_temp_c],eax
.no_t:
    ; 2. Compute GPU load % from accumulated m2_wait_u64 samples (or live PGRAPH bit 0)
    mov rcx,[hud_wait_tot]
    test rcx,rcx
    jz .idle_sample
    mov rax,[hud_wait_busy]
    mov qword [hud_wait_tot],0
    mov qword [hud_wait_busy],0
    imul rax,100
    xor edx,edx
    div rcx
    cmp eax,100
    jbe .got_pct
    mov eax,100
    jmp .got_pct
.idle_sample:
    xor eax,eax
    test rbx,rbx
    jz .got_pct
    test dword [rbx+NV_PGRAPH_STATUS],1
    jz .got_pct
    mov eax,100
.got_pct:
    mov [hud_cur_gpu_pct],al
    ; Shift 40-byte history left by 1 and append newest sample at [39]
    lea rdi,[hud_gpu_hist]
    lea rsi,[hud_gpu_hist+1]
    mov ecx,39
    rep movsb
    mov [hud_gpu_hist+39],al

    pop rsi
    pop rdi
    pop rdx
    pop rcx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; tui_push_tps_sample(edi=tps_x10) - Pushes throughput into 32-slot sparkline
; Scales 0..250.0 tok/s -> 0..100% height!
; ----------------------------------------------------------------------------
tui_push_tps_sample:
    push rcx
    push rdx
    push rdi
    push rsi
    mov eax,edi
    imul eax,100
    xor edx,edx
    mov ecx,2500                        ; 250.0 tok/s = 100% chart height
    div ecx
    cmp eax,100
    jbe .ok
    mov eax,100
.ok:
    push rax
    lea rdi,[hud_tps_hist]
    lea rsi,[hud_tps_hist+1]
    mov ecx,31
    rep movsb
    pop rax
    mov [hud_tps_hist+31],al
    pop rsi
    pop rdi
    pop rdx
    pop rcx
    ret

; ----------------------------------------------------------------------------
; tui_draw_chrome() - Draws full 1280x800 llm.asm chrome: header, chat frame,
;                     HUD cards, bottom status bar, and sets clipped chat VP!
; ----------------------------------------------------------------------------
tui_draw_chrome:
    push rbx
    push r12
    push r13

    mov byte [tui_active],1
    call tui_probe_hw_info

    ; 1. Fill full 1280x800 canvas with deep obsidian #090d14
    xor edi,edi
    xor esi,esi
    mov edx,[width]
    mov ecx,[height]
    mov r8d,TUI_BG_CANVAS
    call fb_rect

    ; 2. Top Header Bar (0..1279, y=0..47) + 2px glowing cyan underline (y=48..49)
    xor edi,edi
    xor esi,esi
    mov edx,[width]
    mov ecx,48
    mov r8d,TUI_BG_BAR
    call fb_rect
    xor edi,edi
    mov esi,48
    mov edx,[width]
    mov ecx,2
    mov r8d,TUI_CYAN
    call fb_rect

    ; Brand title: "llm.asm" in bold 2x electric cyan!
    mov edi,18
    mov esi,16
    lea rdx,[k_tui_brand]
    mov ecx,TUI_CYAN
    mov r8d,TUI_BG_BAR
    call fb_text2x

    ; Pill badge [BARE-METAL OS]
    mov edi,142
    mov esi,14
    mov edx,120
    mov ecx,20
    mov r8d,0x001a2639
    mov r9d,TUI_CYAN
    call fb_box
    mov edi,150
    mov esi,20
    lea rdx,[k_tui_badge]
    mov ecx,TUI_TEAL
    mov r8d,0x001a2639
    call fb_text1x

    ; Header model subtitle (select 3.5-35B / 3.6-35B / 0.8B from hud_metrics)
    mov edi,278
    mov esi,12
    mov eax,[q35_hud_metrics+HM_IS_35B]
    lea rdx,[k_tui_m08b]
    cmp eax,1
    je .hdr_35
    cmp eax,2
    jne .hdr_m
    lea rdx,[k_tui_m36b]
    jmp .hdr_m
.hdr_35:
    lea rdx,[k_tui_m35b]
.hdr_m:
    mov ecx,TUI_TEXT
    mov r8d,TUI_BG_BAR
    call fb_text1x

    mov edi,278
    mov esi,28
    lea rdx,[k_tui_sub]
    mov ecx,TUI_MUTED
    mov r8d,TUI_BG_BAR
    call fb_text1x

    ; 3. Left Pane: Framed Chat Terminal (x=12..875, y=58..761)
    mov edi,CHAT_BOX_X
    mov esi,CHAT_BOX_Y
    mov edx,CHAT_BOX_W
    mov ecx,CHAT_BOX_H
    mov r8d,TUI_BG_CHAT
    mov r9d,TUI_BORDER
    call fb_box

    ; Left pane top-left title chip embedded on border
    mov edi,26
    mov esi,54
    mov eax,[q35_hud_metrics+HM_IS_35B]
    lea rdx,[k_tui_chat08]
    cmp eax,1
    je .ch_35
    cmp eax,2
    jne .ch_t
    lea rdx,[k_tui_chat36]
    jmp .ch_t
.ch_35:
    lea rdx,[k_tui_chat35]
.ch_t:
    mov ecx,TUI_CYAN
    mov r8d,TUI_BG_CANVAS
    call fb_text1x

    ; 4. Static HUD Card Frames (Right Pane x=888..1267)
    ; Card 1: GPU HARDWARE (y=58..167, h=110) — dynamic SKU from HAL gpu_pci_id_table!
    mov edi,HUD_X
    mov esi,58
    mov edx,HUD_W
    mov ecx,110
    mov r8d,TUI_BG_PANEL
    mov r9d,TUI_BORDER
    call fb_box
    mov edi,902
    mov esi,54
    mov rdx,[gpu_name_ptr]
    test rdx,rdx
    jnz .c1_nm
    lea rdx,[k_hud_c1]
.c1_nm:
    mov ecx,TUI_CYAN
    mov r8d,TUI_BG_CANVAS
    call fb_text1x

    ; Static hardware lines in Card 1
    mov edi,HUD_IN_X
    mov esi,74
    lea rdx,[k_hud_pcie]
    mov ecx,TUI_MUTED
    mov r8d,TUI_BG_PANEL
    call fb_text1x
    ; Dynamic PCIe Gen & Width
    lea rdi,[hud_str_buf]
    mov esi,[hud_pcie_gen]
    xor edx,edx
    mov cl,' '
    call tui_fmt_u64
    mov edi,988
    mov esi,74
    lea rdx,[hud_str_buf]
    mov ecx,TUI_TEXT
    mov r8d,TUI_BG_PANEL
    call fb_text1x
    mov edi,996
    mov esi,74
    lea rdx,[k_hud_x]
    mov ecx,TUI_TEXT
    mov r8d,TUI_BG_PANEL
    call fb_text1x
    lea rdi,[hud_str_buf]
    mov esi,[hud_pcie_width]
    xor edx,edx
    mov cl,' '
    call tui_fmt_u64
    mov edi,1012
    mov esi,74
    lea rdx,[hud_str_buf]
    mov ecx,TUI_TEXT
    mov r8d,TUI_BG_PANEL
    call fb_text1x
    ; Dynamic PCI ID "ID: VVVV:DDDD" from [gpu_pci_id]
    mov dword [hud_str_buf+0],'ID: '
    mov eax,[gpu_pci_id]
    lea rdi,[hud_str_buf+4]
    call tui_fmt_hex16
    mov byte [hud_str_buf+8],':'
    mov eax,[gpu_pci_id]
    shr eax,16
    lea rdi,[hud_str_buf+9]
    call tui_fmt_hex16
    mov byte [hud_str_buf+13],0
    mov edi,1044
    mov esi,74
    lea rdx,[hud_str_buf]
    mov ecx,TUI_MUTED
    mov r8d,TUI_BG_PANEL
    call fb_text1x

    mov edi,HUD_IN_X
    mov esi,92
    mov rdx,[gpu_arch_ptr]
    test rdx,rdx
    jnz .c1_ar
    lea rdx,[k_hud_arch]
.c1_ar:
    mov ecx,TUI_MUTED
    mov r8d,TUI_BG_PANEL
    call fb_text1x

    ; Card 2: GPU COMPUTE UTIL (y=178..349, h=172)
    mov edi,HUD_X
    mov esi,178
    mov edx,HUD_W
    mov ecx,172
    mov r8d,TUI_BG_PANEL
    mov r9d,TUI_BORDER
    call fb_box
    mov edi,902
    mov esi,174
    lea rdx,[k_hud_c2]
    mov ecx,TUI_LIME
    mov r8d,TUI_BG_CANVAS
    call fb_text1x

    ; Card 3: GDDR6X MEMORY (y=360..483, h=124)
    mov edi,HUD_X
    mov esi,360
    mov edx,HUD_W
    mov ecx,124
    mov r8d,TUI_BG_PANEL
    mov r9d,TUI_BORDER
    call fb_box
    mov edi,902
    mov esi,356
    lea rdx,[k_hud_c3]
    mov ecx,TUI_VIOLET
    mov r8d,TUI_BG_CANVAS
    call fb_text1x

    ; Card 4: INFERENCE & CONTEXT (y=494..657, h=164)
    mov edi,HUD_X
    mov esi,494
    mov edx,HUD_W
    mov ecx,164
    mov r8d,TUI_BG_PANEL
    mov r9d,TUI_BORDER
    call fb_box
    mov edi,902
    mov esi,490
    lea rdx,[k_hud_c4]
    mov ecx,TUI_AMBER
    mov r8d,TUI_BG_CANVAS
    call fb_text1x

    ; Card 5: RING-0 RUNTIME (y=668..761, h=94)
    mov edi,HUD_X
    mov esi,668
    mov edx,HUD_W
    mov ecx,94
    mov r8d,TUI_BG_PANEL
    mov r9d,TUI_BORDER
    call fb_box
    mov edi,902
    mov esi,664
    lea rdx,[k_hud_c5]
    mov ecx,TUI_TEAL
    mov r8d,TUI_BG_CANVAS
    call fb_text1x

    mov edi,HUD_IN_X
    mov esi,682
    lea rdx,[k_hud_host]
    mov ecx,TUI_TEXT
    mov r8d,TUI_BG_PANEL
    call fb_text1x

    mov edi,HUD_IN_X
    mov esi,712
    lea rdx,[k_hud_kvarch]
    mov ecx,TUI_MUTED
    mov r8d,TUI_BG_PANEL
    call fb_text1x

    mov edi,HUD_IN_X
    mov esi,727
    lea rdx,[k_hud_io]
    mov ecx,TUI_MUTED
    mov r8d,TUI_BG_PANEL
    call fb_text1x

    ; 5. Bottom Status Bar (y=772..799)
    xor edi,edi
    mov esi,772
    mov edx,[width]
    mov ecx,28
    mov r8d,TUI_BG_BAR
    call fb_rect
    xor edi,edi
    mov esi,772
    mov edx,[width]
    mov ecx,1
    mov r8d,TUI_BORDER
    call fb_rect

    mov edi,16
    mov esi,782
    lea rdx,[k_tui_foot_l]
    mov ecx,TUI_MUTED
    mov r8d,TUI_BG_BAR
    call fb_text1x

    mov edi,856
    mov esi,782
    lea rdx,[k_tui_foot_r]
    mov ecx,TUI_CYAN
    mov r8d,TUI_BG_BAR
    call fb_text1x

    ; 6. Configure clipped 2x scrolling viewport inside Left Chat Pane!
    mov byte [font_scale],2
    mov dword [background],TUI_BG_CHAT
    mov dword [foreground],TUI_TEXT
    mov dword [vp_x0],24
    mov dword [vp_x1],856
    mov dword [scroll_top],74
    mov dword [vp_y1],754
    mov dword [cursor_x],24
    mov dword [cursor_y],74

    ; Initial live telemetry draw!
    xor edi,edi
    call tui_hud_refresh

    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; tui_clear_chat() - Clears ONLY the left chat viewport (keeps chrome + HUD!)
; ----------------------------------------------------------------------------
tui_clear_chat:
    push rbx
    mov edi,20
    mov esi,70
    mov edx,848
    mov ecx,686
    mov r8d,TUI_BG_CHAT
    call fb_rect
    mov byte [font_scale],2
    mov dword [background],TUI_BG_CHAT
    mov dword [foreground],TUI_TEXT
    mov dword [cursor_x],24
    mov dword [cursor_y],74
    xor edi,edi
    call tui_hud_refresh
    pop rbx
    ret

; ----------------------------------------------------------------------------
; tui_hud_refresh(edi=flags: bit0=query_pstate, bit1=push_tps_hist)
; Redraws all live dynamic HUD cards + status pill (zero flicker, no chat touch)
; ----------------------------------------------------------------------------
tui_hud_refresh:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12d,edi                        ; flags

    cmp byte [tui_active],0
    je .ret
    cmp byte [draw_enabled],0
    je .ret

    call tui_tick_uptime
    call tui_push_gpu_sample

    test r12d,1
    jz .no_ps
    call tui_query_pstate
    call tui_query_temp
.no_ps:
    test r12d,2
    jz .no_tps
    mov edi,[q35_hud_metrics+HM_CUR_TPS10]
    call tui_push_tps_sample
.no_tps:

    ; === A. Header Status Pill (x=1108..1264, y=12..36) ===
    mov eax,[q35_hud_metrics+HM_INFERRING]
    mov ebx,TUI_GREEN
    lea r13,[k_st_online]
    cmp eax,1
    jne .chk_dec
    mov ebx,TUI_CYAN
    lea r13,[k_st_prefill]
    jmp .draw_pill
.chk_dec:
    cmp eax,2
    jne .draw_pill
    mov ebx,TUI_AMBER
    lea r13,[k_st_decode]
.draw_pill:
    mov edi,1108
    mov esi,12
    mov edx,156
    mov ecx,24
    mov r8d,0x00172133
    mov r9d,ebx
    call fb_box
    ; Indicator square
    mov edi,1120
    mov esi,20
    mov edx,8
    mov ecx,8
    mov r8d,ebx
    call fb_rect
    mov edi,1136
    mov esi,20
    mov rdx,r13
    mov ecx,ebx
    mov r8d,0x00172133
    call fb_text1x

    ; === B. Left Chat Top-Right Mode Chip (64K CTX | THINK:OFF/ON) ===
    mov edi,688
    mov esi,54
    lea rdx,[k_chip_th_off]
    mov ecx,TUI_MUTED
    cmp dword [q35_hud_metrics+HM_THINK_ON],0
    je .chip_go
    lea rdx,[k_chip_th_on]
    mov ecx,TUI_AMBER
.chip_go:
    mov r8d,TUI_BG_CANVAS
    call fb_text1x

    ; === C. Card 1 Dynamic: P-State & Die Temperature (GA102 BAR0 0x020460) ===
    mov edi,HUD_IN_X
    mov esi,110
    lea rdx,[k_hud_pstat]
    mov ecx,TUI_MUTED
    mov r8d,TUI_BG_PANEL
    call fb_text1x
    lea rdi,[hud_str_buf]
    mov esi,[hud_pstate_num]
    xor edx,edx
    mov cl,' '
    call tui_fmt_u64
    mov edi,964
    mov esi,110
    lea rdx,[hud_str_buf]
    mov ecx,TUI_LIME
    mov r8d,TUI_BG_PANEL
    call fb_text1x
    mov edi,988
    mov esi,110
    mov rdx,[gpu_tdp_ptr]
    test rdx,rdx
    jnz .c1_tdp
    lea rdx,[k_hud_boost]
.c1_tdp:
    mov ecx,TUI_CYAN
    mov r8d,TUI_BG_PANEL
    call fb_text1x

    ; Temperature label + live value + thermal bar
    mov edi,HUD_IN_X
    mov esi,134
    lea rdx,[k_hud_temp]
    mov ecx,TUI_MUTED
    mov r8d,TUI_BG_PANEL
    call fb_text1x

    mov eax,[hud_temp_c]
    mov ebx,TUI_GREEN
    cmp eax,58
    jb .tc_ok
    mov ebx,TUI_AMBER
    cmp eax,75
    jb .tc_ok
    mov ebx,TUI_RED
.tc_ok:
    lea rdi,[hud_str_buf]
    mov esi,eax
    mov edx,2
    mov cl,' '
    call tui_fmt_u64
    mov edi,956
    mov esi,134
    lea rdx,[hud_str_buf]
    mov ecx,ebx
    mov r8d,TUI_BG_PANEL
    call fb_text1x
    mov edi,976
    mov esi,134
    lea rdx,[k_hud_degc]
    mov ecx,ebx
    mov r8d,TUI_BG_PANEL
    call fb_text1x

    ; Thermal progress bar (0..95C)
    mov eax,[hud_temp_c]
    imul eax,100
    xor edx,edx
    mov ecx,95
    div ecx
    mov r8d,eax
    mov edi,1004
    mov esi,132
    mov edx,216
    mov ecx,12
    mov r9d,ebx
    call tui_draw_seg_bar
    mov edi,1226
    mov esi,134
    lea rdx,[k_hud_95c]
    mov ecx,TUI_DIM
    mov r8d,TUI_BG_PANEL
    call fb_text1x

    ; === D. Card 2 Dynamic: GPU Core Util % Bar + 40-Sample nvtop Sparkline ===
    mov edi,HUD_IN_X
    mov esi,194
    lea rdx,[k_hud_core]
    mov ecx,TUI_TEXT
    mov r8d,TUI_BG_PANEL
    call fb_text1x

    movzx eax,byte [hud_cur_gpu_pct]
    mov ebx,TUI_GREEN
    cmp eax,50
    jb .gc_ok
    mov ebx,TUI_CYAN
    cmp eax,85
    jb .gc_ok
    mov ebx,TUI_AMBER
.gc_ok:
    mov edi,946
    mov esi,192
    mov edx,262
    mov ecx,13
    mov r8d,eax
    mov r9d,ebx
    call tui_draw_seg_bar

    lea rdi,[hud_str_buf]
    movzx esi,byte [hud_cur_gpu_pct]
    mov edx,3
    mov cl,' '
    call tui_fmt_u64
    mov edi,1214
    mov esi,194
    lea rdx,[hud_str_buf]
    mov ecx,ebx
    mov r8d,TUI_BG_PANEL
    call fb_text1x
    mov edi,1240
    mov esi,194
    lea rdx,[k_hud_pct]
    mov ecx,TUI_MUTED
    mov r8d,TUI_BG_PANEL
    call fb_text1x

    ; 40-sample live sparkline chart
    mov edi,HUD_IN_X
    mov esi,214
    mov edx,HUD_IN_W
    mov ecx,106
    lea r8,[hud_gpu_hist]
    mov r9d,40
    mov r10d,0x00125b78
    mov r11d,TUI_CYAN
    call tui_draw_spark

    ; Card 2 footer status
    mov edi,HUD_IN_X
    mov esi,328
    lea rdx,[k_hud_gr_idle]
    mov ecx,TUI_MUTED
    cmp dword [q35_hud_metrics+HM_INFERRING],0
    je .gr_ft
    lea rdx,[k_hud_gr_busy]
    mov ecx,TUI_LIME
.gr_ft:
    mov r8d,TUI_BG_PANEL
    call fb_text1x

    ; === E. Card 3 Dynamic: GDDR6X VRAM Used/Total + Stacked Breakdown ===
    mov r13,[m1_usable_fb]
    shr r13,20                          ; r13 = total MiB (24576)
    mov r14,[m2_vram_limit]
    sub r14,[m2_vram_cur]
    shr r14,20                          ; r14 = free MiB
    mov r15,r13
    sub r15,r14                         ; r15 = used MiB (alloc + GSP WPR2)
    ; pct = used * 100 / total
    mov rax,r15
    imul rax,100
    xor edx,edx
    div r13
    mov ebx,eax                         ; vram_pct

    mov edi,HUD_IN_X
    mov esi,376
    lea rdx,[k_hud_vram]
    mov ecx,TUI_TEXT
    mov r8d,TUI_BG_PANEL
    call fb_text1x

    mov r9d,TUI_VIOLET
    cmp ebx,92
    jb .vc_ok
    mov r9d,TUI_AMBER
.vc_ok:
    push r9
    mov edi,946
    mov esi,374
    mov edx,262
    mov ecx,13
    mov r8d,ebx
    call tui_draw_seg_bar
    pop r9

    lea rdi,[hud_str_buf]
    mov esi,ebx
    mov edx,3
    mov cl,' '
    call tui_fmt_u64
    mov edi,1214
    mov esi,376
    lea rdx,[hud_str_buf]
    mov ecx,r9d
    mov r8d,TUI_BG_PANEL
    call fb_text1x
    mov edi,1240
    mov esi,376
    lea rdx,[k_hud_pct]
    mov ecx,TUI_MUTED
    mov r8d,TUI_BG_PANEL
    call fb_text1x

    ; USED : XXXXX / 24576 MiB
    mov edi,HUD_IN_X
    mov esi,398
    lea rdx,[k_hud_used]
    mov ecx,TUI_MUTED
    mov r8d,TUI_BG_PANEL
    call fb_text1x
    lea rdi,[hud_str_buf]
    mov rsi,r15
    mov edx,5
    mov cl,' '
    call tui_fmt_u64
    mov edi,956
    mov esi,398
    lea rdx,[hud_str_buf]
    mov ecx,TUI_TEXT
    mov r8d,TUI_BG_PANEL
    call fb_text1x
    mov edi,1000
    mov esi,398
    lea rdx,[k_hud_slash]
    mov ecx,TUI_DIM
    mov r8d,TUI_BG_PANEL
    call fb_text1x
    lea rdi,[hud_str_buf]
    mov rsi,r13
    mov edx,5
    mov cl,' '
    call tui_fmt_u64
    mov edi,1016
    mov esi,398
    lea rdx,[hud_str_buf]
    mov ecx,TUI_MUTED
    mov r8d,TUI_BG_PANEL
    call fb_text1x
    mov edi,1064
    mov esi,398
    lea rdx,[k_hud_mib]
    mov ecx,TUI_MUTED
    mov r8d,TUI_BG_PANEL
    call fb_text1x

    ; FREE :  XXXX MiB (2M HUGE)
    mov edi,HUD_IN_X
    mov esi,416
    lea rdx,[k_hud_free]
    mov ecx,TUI_MUTED
    mov r8d,TUI_BG_PANEL
    call fb_text1x
    lea rdi,[hud_str_buf]
    mov rsi,r14
    mov edx,5
    mov cl,' '
    call tui_fmt_u64
    mov edi,956
    mov esi,416
    lea rdx,[hud_str_buf]
    mov ecx,TUI_LIME
    mov r8d,TUI_BG_PANEL
    call fb_text1x
    mov edi,1004
    mov esi,416
    lea rdx,[k_hud_huge]
    mov ecx,TUI_MUTED
    mov r8d,TUI_BG_PANEL
    call fb_text1x

    ; Stacked VRAM composition bar (x=900, y=434, w=356, h=10):
    ; [Weights=CYAN] [IMMA+Acts=VIOLET] [KV64K=AMBER] [GSP/Free=DARK]
    mov edi,HUD_IN_X
    mov esi,434
    mov edx,HUD_IN_W
    mov ecx,10
    mov r8d,TUI_BG_TRACK
    mov r9d,TUI_BORDER
    call fb_box

    mov rbp,HUD_IN_X+1                  ; cur_x inside stacked bar
    ; 1. Weights slice
    mov rax,[q35_hud_metrics+HM_WTS_MB]
    imul rax,354
    xor edx,edx
    div r13
    mov r14d,eax                        ; wts_px
    mov edi,ebp
    mov esi,435
    mov edx,r14d
    mov ecx,8
    mov r8d,TUI_CYAN
    call fb_rect
    add ebp,r14d

    ; 2. KV cache slice
    mov rax,[q35_hud_metrics+HM_KV_MB]
    imul rax,354
    xor edx,edx
    div r13
    mov r14d,eax
    mov edi,ebp
    mov esi,435
    mov edx,r14d
    mov ecx,8
    mov r8d,TUI_AMBER
    call fb_rect
    add ebp,r14d

    ; 3. IMMA + Activations + GSP remainder up to total used_px
    mov rax,r15
    imul rax,354
    xor edx,edx
    div r13
    add eax,HUD_IN_X+1
    sub eax,ebp
    jle .leg
    mov edi,ebp
    mov esi,435
    mov edx,eax
    mov ecx,8
    mov r8d,TUI_VIOLET
    call fb_rect
.leg:
    ; Stacked bar legend (y=456)
    mov edi,900
    mov esi,457
    mov edx,6
    mov ecx,6
    mov r8d,TUI_CYAN
    call fb_rect
    mov edi,910
    mov esi,456
    lea rdx,[k_leg_wts]
    mov ecx,TUI_MUTED
    mov r8d,TUI_BG_PANEL
    call fb_text1x

    mov edi,990
    mov esi,457
    mov edx,6
    mov ecx,6
    mov r8d,TUI_AMBER
    call fb_rect
    mov edi,1000
    mov esi,456
    lea rdx,[k_leg_kv]
    mov ecx,TUI_MUTED
    mov r8d,TUI_BG_PANEL
    call fb_text1x

    mov edi,1084
    mov esi,457
    mov edx,6
    mov ecx,6
    mov r8d,TUI_VIOLET
    call fb_rect
    mov edi,1094
    mov esi,456
    lea rdx,[k_leg_imma]
    mov ecx,TUI_MUTED
    mov r8d,TUI_BG_PANEL
    call fb_text1x

    ; === F. Card 4 Dynamic: BIG 2x tok/s + Sparkline + 64K Context Bar ===
    ; Clear big speed area first so shorter numbers never leave ghost digits
    mov edi,HUD_IN_X
    mov esi,506
    mov edx,HUD_IN_W
    mov ecx,24
    mov r8d,TUI_BG_PANEL
    call fb_rect

    lea rdi,[hud_str_buf]
    mov rsi,[q35_hud_metrics+HM_CUR_TPS10]
    call tui_fmt_fixed1
    mov edi,902
    mov esi,508
    lea rdx,[hud_str_buf]
    mov ecx,TUI_LIME
    cmp qword [q35_hud_metrics+HM_CUR_TPS10],0
    jne .sp_col
    mov ecx,TUI_MUTED
.sp_col:
    mov r8d,TUI_BG_PANEL
    call fb_text2x
    ; "tok/s" right after big number
    add eax,4
    mov edi,eax
    mov esi,516
    lea rdx,[k_hud_tps]
    mov ecx,TUI_MUTED
    mov r8d,TUI_BG_PANEL
    call fb_text1x

    ; Peak readout on right
    mov edi,1132
    mov esi,516
    lea rdx,[k_hud_peak]
    mov ecx,TUI_DIM
    mov r8d,TUI_BG_PANEL
    call fb_text1x
    lea rdi,[hud_str_buf]
    mov rsi,[q35_hud_metrics+HM_PEAK_TPS10]
    call tui_fmt_fixed1
    mov edi,1180
    mov esi,516
    lea rdx,[hud_str_buf]
    mov ecx,TUI_AMBER
    mov r8d,TUI_BG_PANEL
    call fb_text1x

    ; 32-sample throughput sparkline (y=536..583)
    mov edi,HUD_IN_X
    mov esi,536
    mov edx,HUD_IN_W
    mov ecx,48
    lea r8,[hud_tps_hist]
    mov r9d,32
    mov r10d,0x007c4a03
    mov r11d,TUI_AMBER
    call tui_draw_spark

    ; 64K Context bar (y=594)
    mov rax,[q35_hud_metrics+HM_CTX_POS]
    mov rcx,[q35_hud_metrics+HM_CTX_MAX]
    test rcx,rcx
    jnz .ctx_nz
    mov ecx,65536
.ctx_nz:
    imul rax,100
    xor edx,edx
    div rcx
    mov ebx,eax                         ; ctx_pct

    mov edi,HUD_IN_X
    mov esi,596
    lea rdx,[k_hud_ctx]
    mov ecx,TUI_TEXT
    mov r8d,TUI_BG_PANEL
    call fb_text1x

    mov edi,946
    mov esi,594
    mov edx,262
    mov ecx,13
    mov r8d,ebx
    mov r9d,TUI_TEAL
    call tui_draw_seg_bar

    lea rdi,[hud_str_buf]
    mov esi,ebx
    mov edx,3
    mov cl,' '
    call tui_fmt_u64
    mov edi,1214
    mov esi,596
    lea rdx,[hud_str_buf]
    mov ecx,TUI_TEAL
    mov r8d,TUI_BG_PANEL
    call fb_text1x
    mov edi,1240
    mov esi,596
    lea rdx,[k_hud_pct]
    mov ecx,TUI_MUTED
    mov r8d,TUI_BG_PANEL
    call fb_text1x

    ; TOKS : XXXXX / 65536 (FP16 KV)
    mov edi,HUD_IN_X
    mov esi,616
    lea rdx,[k_hud_toks]
    mov ecx,TUI_MUTED
    mov r8d,TUI_BG_PANEL
    call fb_text1x
    lea rdi,[hud_str_buf]
    mov rsi,[q35_hud_metrics+HM_CTX_POS]
    mov edx,5
    mov cl,' '
    call tui_fmt_u64
    mov edi,956
    mov esi,616
    lea rdx,[hud_str_buf]
    mov ecx,TUI_TEXT
    mov r8d,TUI_BG_PANEL
    call fb_text1x
    mov edi,1000
    mov esi,616
    lea rdx,[k_hud_slash]
    mov ecx,TUI_DIM
    mov r8d,TUI_BG_PANEL
    call fb_text1x
    lea rdi,[hud_str_buf]
    mov rsi,[q35_hud_metrics+HM_CTX_MAX]
    mov edx,5
    mov cl,' '
    call tui_fmt_u64
    mov edi,1016
    mov esi,616
    lea rdx,[hud_str_buf]
    mov ecx,TUI_TEAL
    mov r8d,TUI_BG_PANEL
    call fb_text1x
    mov edi,1064
    mov esi,616
    lea rdx,[k_hud_fp16]
    mov ecx,TUI_MUTED
    mov r8d,TUI_BG_PANEL
    call fb_text1x

    ; GEN : XXXXX tok | TURNS: XXX
    mov edi,HUD_IN_X
    mov esi,634
    lea rdx,[k_hud_gen]
    mov ecx,TUI_MUTED
    mov r8d,TUI_BG_PANEL
    call fb_text1x
    lea rdi,[hud_str_buf]
    mov rsi,[q35_hud_metrics+HM_TOTAL_GEN]
    mov edx,5
    mov cl,' '
    call tui_fmt_u64
    mov edi,956
    mov esi,634
    lea rdx,[hud_str_buf]
    mov ecx,TUI_TEXT
    mov r8d,TUI_BG_PANEL
    call fb_text1x
    mov edi,1004
    mov esi,634
    lea rdx,[k_hud_turns]
    mov ecx,TUI_MUTED
    mov r8d,TUI_BG_PANEL
    call fb_text1x
    lea rdi,[hud_str_buf]
    mov rsi,[q35_hud_metrics+HM_TURNS]
    mov edx,3
    mov cl,' '
    call tui_fmt_u64
    mov edi,1116
    mov esi,634
    lea rdx,[hud_str_buf]
    mov ecx,TUI_TEXT
    mov r8d,TUI_BG_PANEL
    call fb_text1x

    ; === G. Card 5 Dynamic: Ring-0 Live Uptime (HH:MM:SS) & LAN Endpoint ===
    mov edi,HUD_IN_X
    mov esi,697
    lea rdx,[k_hud_uptm]
    mov ecx,TUI_MUTED
    mov r8d,TUI_BG_PANEL
    call fb_text1x

    mov rax,[hud_uptime_ticks]
    xor edx,edx
    mov rcx,3579545
    div rcx                             ; rax = total seconds
    xor edx,edx
    mov rcx,3600
    div rcx                             ; rax = hours, rdx = rem_s
    mov r13,rax
    mov rax,rdx
    xor edx,edx
    mov rcx,60
    div rcx                             ; rax = mins, rdx = secs
    mov r14,rax
    mov r15,rdx

    lea rdi,[hud_str_buf]
    mov rsi,r13
    mov edx,2
    mov cl,'0'
    call tui_fmt_u64
    mov byte [hud_str_buf+2],':'
    lea rdi,[hud_str_buf+3]
    mov rsi,r14
    mov edx,2
    mov cl,'0'
    call tui_fmt_u64
    mov byte [hud_str_buf+5],':'
    lea rdi,[hud_str_buf+6]
    mov rsi,r15
    mov edx,2
    mov cl,'0'
    call tui_fmt_u64
    mov edi,956
    mov esi,697
    lea rdx,[hud_str_buf]
    mov ecx,TUI_TEXT
    mov r8d,TUI_BG_PANEL
    call fb_text1x

    mov edi,1036
    mov esi,697
    lea rdx,[k_hud_64k]
    mov ecx,TUI_TEAL
    mov r8d,TUI_BG_PANEL
    call fb_text1x

    ; Live Bare-Metal LAN Endpoint line (y=742): NET  : 192.168.1.xxx:8080 [e1000]
    mov edi,HUD_IN_X
    mov esi,742
    mov edx,HUD_IN_W
    mov ecx,10
    mov r8d,TUI_BG_PANEL
    call fb_rect

    mov edi,HUD_IN_X
    mov esi,742
    lea rdx,[k_hud_net_lbl]
    mov ecx,TUI_MUTED
    mov r8d,TUI_BG_PANEL
    call fb_text1x

    cmp byte [net_up],0
    je .net_off
    lea rdi,[net_fmt_buf]
    mov esi,[net_ip]
    call net_fmt_ip
    mov rdi,rax                         ; ptr to NUL after IP
    lea r14,[net_fmt_buf+60]
    lea rsi,[k_hud_net_p8080]
    call http_buf_puts
    mov rsi,[net_name_ptr]
    test rsi,rsi
    jnz .net_nm
    lea rsi,[k_nic_82540em]
.net_nm:
    call http_buf_puts
    lea rsi,[k_hud_net_rb]
    call http_buf_puts
    mov byte [rdi],0

    mov edi,956
    mov esi,742
    lea rdx,[net_fmt_buf]
    mov ecx,TUI_CYAN
    mov r8d,TUI_BG_PANEL
    call fb_text1x
    jmp .ret

.net_off:
    mov edi,956
    mov esi,742
    lea rdx,[k_hud_net_off]
    mov ecx,TUI_MUTED
    mov r8d,TUI_BG_PANEL
    call fb_text1x

.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; tui_hud_idle_tick() - Called inside read_key_dual idle loop (~350ms refresh!)
; ----------------------------------------------------------------------------
tui_hud_idle_tick:
    cmp byte [tui_active],0
    je .ret
    ; Only touch ACPI PM timer port every 32 idle ticks (~10 ms) to avoid VMEXIT storms
    inc dword [hud_idle_skip]
    test dword [hud_idle_skip],31
    jnz .ret
    push rax
    push rcx
    push rdx
    push rdi
    mov dx,[timer_port]
    test dx,dx
    jz .done
    in eax,dx
    and eax,0xffffff
    mov ecx,eax
    sub ecx,[hud_idle_pm]
    and ecx,0xffffff
    cmp ecx,1250000                     ; ~0.35 sec at 3.579545 MHz
    jb .done
    mov [hud_idle_pm],eax
    xor edi,edi
    inc byte [hud_idle_cnt]
    cmp byte [hud_idle_cnt],6           ; query live GSP-RM temp+pstate every ~2s
    jb .do_ref
    mov byte [hud_idle_cnt],0
    mov edi,1
.do_ref:
    call tui_hud_refresh
.done:
    pop rdi
    pop rdx
    pop rcx
    pop rax
.ret:
    ret
