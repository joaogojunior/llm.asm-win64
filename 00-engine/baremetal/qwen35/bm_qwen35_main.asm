; ============================================================================
; bm_qwen35_main.asm - Zero-Linux Bare-Metal Host for Qwen3.5 (0.8B & 35B-A3B)
;
; Linked at fixed VA 0x400000 alongside unmodified qwen35-moe kernels.o,
; math.o, and tokenizer.o. Replaces Linux syscalls + NVRM ioctls with direct
; calls into BOOTX64.EFI's bare-metal M1/M2 GSP-RM + GMMU v2 + GOP/COM1 layer.
; ============================================================================

bits 64
default rel

%define CHUNK 512
%include "nvrm_consts.inc"

extern exp_f64
extern sass_begin,sass_end

%macro DECLARE_TYPES 1
extern %1 %+ _f32,%1 %+ _f16,%1 %+ _q8,%1 %+ _q4k,%1 %+ _q5k,%1 %+ _q6k
%endmacro
DECLARE_TYPES k_gemv
DECLARE_TYPES k_embed
DECLARE_TYPES k_moe_expert_gate_up_swiglu
DECLARE_TYPES k_moe_expert_down_accum
extern k_argmax_tiles,k_argmax_token,k_l2_128,k_norm,k_add,k_swiglu,k_attn_gate,k_shared_gate,k_conv4,k_delta128
extern k_moe_router_topk_sm86,k_rope,k_attn128,k_attn256
extern k_embed_q8_fast,k_gemv_q8_1w,k_gemv_q8_4w,k_gemv_q8_swiglu_1w,k_gemv_q8_swiglu_4w
extern k_gemv_q4k_1w,k_moe_gate_up_swiglu_q4k,k_moe_down_q5k_accum,k_moe_down_q4k_accum,k_gemv_q6k_1w,k_gemv_f32_4w
extern k_rmsnorm_256,k_conv4_l2_fused,k_delta128_fast,k_rmsnorm_swiglu_heads
extern k_quant_q8_1_vec,k_matvec_q6_k_q8_1,k_moe_gate_up_dp4a,k_moe_gate_up_dp4a_softmax
extern k_flash256_half
extern k_gemv_q8_planar
extern k_shared_gu_q8_dp4a
extern k_router_rank256,k_router_gemv2048
extern k_gemv_q8_dp4a,k_norm_quant256
extern k_qk_norm_rope_kv_half,k_attn_gate_128_half,k_attn_gate_256_half,k_attn_gate_256_prefill_half
extern k_qk_norm_rope_kv,k_attn_gate_128,k_attn_gate_256
extern k_argmax_fast_p1,k_argmax_fast_p2,k_vec_add_128,k_moe_router_topk_256
extern k_gemm_imma_16x16_sk4_q8_0
extern k_q8_planar
extern k_quant_q8_batch,k_gemm_imma_q8_0,k_gemm_imma_64x128_q8_0
extern k_gemm_q8_0_hmma_sm86,k_gemm_f32_hmma_sm86
extern k_attn_gate_256_stripes,k_attn_merge_stripes
extern k_moe_bucket_512,k_moe_grouped_q4k_hmma,k_moe_grouped_q5k_hmma,k_moe_grouped_q4k_down_hmma,k_moe_scatter_add
extern k_moe_bucket_p1_cnt,k_moe_bucket_p2_scan,k_moe_bucket_p3_scatter
extern k_delta_gates_precompute,k_delta128_prefill,k_attn_gate_256_prefill

; Bare-metal environment table passed by BOOTX64.EFI in RDI
%define ENV_GGUF_BASE       0
%define ENV_GGUF_SIZE       8
%define ENV_GPU_ALLOC       16
%define ENV_GPU_DMA_COPY    24
%define ENV_GPU_SUBMIT      32
%define ENV_GPU_WAIT_U64    40
%define ENV_GPU_FILL_QMD    48
%define ENV_EMIT            56
%define ENV_EMIT_SER        64
%define ENV_UI_ENTER        72
%define ENV_READ_LINE       80
%define ENV_SET_FG          88
%define ENV_REBOOT          96
%define ENV_POWEROFF        104
%define ENV_TIMER_PORT      112
%define ENV_TUI_INIT        120
%define ENV_TUI_CLEAR       128
%define ENV_HUD_REFRESH     136
%define ENV_HUD_METRICS     144
%define ENV_VRAM_FREE       152
%define ENV_NET_POLL        160
%define ENV_NET_REGISTER    168
%define ENV_NET_INFO        176
%define ENV_NET_POLL_RX     184
%define ENV_NET_ANNOUNCE    192
%define ENV_NET_INIT        200

; HTTP generation request/stats struct offsets (matches net/http_openai.inc)
%define HREQ_MSGS_PTR       0
%define HREQ_MSG_COUNT      8
%define HREQ_MAX_TOKENS     16
%define HREQ_STREAM_CB      24
%define HREQ_CB_CTX         32
%define HSTAT_PROMPT_TOKS   0
%define HSTAT_COMP_TOKS     8
%define HSTAT_TPS10         16
%define HSTAT_FINISH        24

; Shared HUD metrics struct offsets (matches gpu/tui_hud.inc)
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

global bm_qwen35_entry
global sys_write_all
global str_len

; ============================================================================
; Entry point pinned at exact 0x400000 (.text.entry)
; RDI = pointer to bm_env in BOOTX64.EFI
; ============================================================================
section .text.entry
bm_qwen35_entry:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov [bm_env_ptr],rdi
    mov [bm_saved_rsp],rsp
    fninit

    ; Default engine configuration (auto-sized FP16 KV up to 64K, IMMA Tensor Cores)
    mov byte [use_imma],1
    mov byte [kv_half],1
    mov dword [device],0
    mov qword [max_seq],8192
    mov qword [gen_count],192
    mov byte [no_think],1
    mov byte [raw_mode],0
    mov dword [temperature],0

    lea rdi,[k_bm_open]
    call sys_write_str
    lea rdi,[k_dummy_path]
    call gg_open

    lea rdi,[k_bm_init]
    call sys_write_str
    call graph_init

    ; Auto-size max_seq (64K -> 32K -> 16K -> 8K -> 4K -> 2K) to exact free VRAM!
    ; Reserve: data_bytes + IMMA Q8 planar (~1.45 GiB on MoE, ~0.35 GiB dense) + 260 MiB safety
    mov rax,[bm_env_ptr]
    mov rbx,[rax+ENV_VRAM_FREE]
    mov rcx,[data_bytes]
    add rcx,260*1024*1024               ; activations + DeltaNet + alignment headroom
    mov rdx,350*1024*1024
    cmp qword [experts],0
    je .imma_est
    mov rdx,1460*1024*1024              ; ~1.43 GiB IMMA Q8 planar views on 35B MoE
.imma_est:
    add rcx,rdx
    xor r8d,r8d                         ; r8 = free bytes available for FP16 KV
    cmp rbx,rcx
    jbe .ctx_floor
    mov r8,rbx
    sub r8,rcx
    ; bytes_per_token = (nlayer - nlinear) * 2 (K+V) * kvwidth * 2 (FP16)
    mov rax,[nlayer]
    sub rax,[nlinear]
    shl rax,2
    imul rax,[kvwidth]                  ; rax = bytes_per_tok (20 KiB on 35B!)
    mov rcx,65536
.ctx_try:
    mov rdx,rax
    imul rdx,rcx
    cmp rdx,r8
    jbe .ctx_pick
    shr rcx,1
    cmp rcx,2048
    jae .ctx_try
.ctx_floor:
    mov ecx,2048
.ctx_pick:
    mov [max_seq],rcx
    mov rax,[kvwidth]
    imul rax,rcx
    shl rax,1                           ; FP16 KV bytes per K or V buffer
    mov [kv_bytes],rax

    call tokenizer_init

    lea rdi,[k_bm_upload]
    call sys_write_str
    xor edi,edi
    call device_init

    lea rdi,[k_bm_alloc]
    call sys_write_str
    call graph_alloc

    lea rdi,[k_bm_ready]
    call sys_write_str

    ; Populate shared HUD metrics struct (exact geometry + VRAM breakdown + 64K ctx)
    mov rbx,[bm_env_ptr]
    mov rbx,[rbx+ENV_HUD_METRICS]
    mov qword [rbx+HM_CTX_POS],0
    mov rax,[max_seq]
    mov [rbx+HM_CTX_MAX],rax
    mov rax,[nlayer]
    mov [rbx+HM_LAYERS],rax
    mov rcx,[experts]
    mov [rbx+HM_EXPERTS],rcx
    ; Detect Qwen3.5-0.8B (0), Qwen3.5-35B-A3B (1), or Qwen3.6-35B-A3B (2) from GGUF general.name
    xor edx,edx
    test rcx,rcx
    jz .set_mflag
    mov edx,1
    lea rdi,[k_meta_name]
    call gg_meta
    test rax,rax
    jz .set_mflag
    cmp dword [rax],8
    jne .set_mflag
    mov rcx,[rax+4]
    cmp rcx,3
    jb .set_mflag
    sub rcx,2
    lea rsi,[rax+12]
.chk_36:
    cmp byte [rsi],'3'
    jne .chk_36_n
    cmp byte [rsi+1],'.'
    jne .chk_36_n
    cmp byte [rsi+2],'6'
    je .is_36
.chk_36_n:
    inc rsi
    dec rcx
    jnz .chk_36
    jmp .set_mflag
.is_36:
    mov edx,2
.set_mflag:
    mov [rbx+HM_IS_35B],edx
    mov rax,[data_bytes]
    shr rax,20
    mov [rbx+HM_WTS_MB],rax
    ; Exact FP16 KV MiB = (nlayer - nlinear) * 2 * kv_bytes / 1 MiB
    mov rax,[nlayer]
    sub rax,[nlinear]
    shl rax,1
    imul rax,[kv_bytes]
    shr rax,20
    mov [rbx+HM_KV_MB],rax
    mov dword [rbx+HM_INFERRING],0
    mov dword [rbx+HM_THINK_ON],0

    ; Bring up bare-metal NIC + DHCPv4 AFTER 20.5 GiB GPU weight upload so
    ; the e1000 RX ring never overflows during boot!
    mov rax,[bm_env_ptr]
    call [rax+ENV_NET_INIT]

    ; Launch full 1280x800 llm.asm split-pane TUI + live nvtop GPU HUD!
    mov rax,[bm_env_ptr]
    call [rax+ENV_TUI_INIT]

    ; Register bare-metal OpenAI HTTP/SSE inference callback & refresh LAN ARP!
    mov rax,[bm_env_ptr]
    lea rdi,[bm_http_generate]
    call [rax+ENV_NET_REGISTER]
    mov rax,[bm_env_ptr]
    call [rax+ENV_NET_ANNOUNCE]

    mov edi,0x004ade80
    call bm_set_fg
    mov rax,[bm_env_ptr]
    mov rax,[rax+ENV_HUD_METRICS]
    mov eax,[rax+HM_IS_35B]
    lea rdi,[k_banner_08b]
    cmp eax,1
    je .ban_35
    cmp eax,2
    jne .ban_go
    lea rdi,[k_banner_36b]
    jmp .ban_go
.ban_35:
    lea rdi,[k_banner_35b]
.ban_go:
    call sys_write_str
    mov edi,0x007d8ea3
    call bm_set_fg
    lea rdi,[k_banner_sub]
    call sys_write_str
    mov edi,0x00e6edf3
    call bm_set_fg
    lea rdi,[newline]
    call sys_write_str

    ; Automatic 1-prompt boot smoke test on real RTX 3090!
    mov edi,0x004ade80
    call bm_set_fg
    lea rdi,[k_ui_you]
    call sys_write_str
    mov edi,0x00e6edf3
    call bm_set_fg
    lea rdi,[k_smoke_prompt]
    call sys_write_str
    lea rdi,[newline]
    call sys_write_str
    lea rdi,[k_smoke_prompt]
    mov esi,96
    call bm_run_turn

    ; Interactive multi-turn Chat Loop (PS/2 keyboard in noVNC + COM1 serial!)
.chat_lp:
    mov edi,0x004ade80
    call bm_set_fg
    lea rdi,[k_ui_you]
    call sys_write_str
    mov edi,0x00e6edf3
    call bm_set_fg

    lea rdi,[bm_input_buf]
    mov esi,1020
    mov rax,[bm_env_ptr]
    call [rax+ENV_READ_LINE]
    test rax,rax
    jz .chat_lp

    cmp byte [bm_input_buf],'/'
    jne .prompt_go

    lea rdi,[bm_input_buf]
    lea rsi,[k_cmd_clear]
    call str_eq
    test eax,eax
    jz .chk_think
    call clear_state
    mov rbx,[bm_env_ptr]
    mov rcx,[rbx+ENV_HUD_METRICS]
    mov qword [rcx+HM_CTX_POS],0
    call [rbx+ENV_TUI_CLEAR]
    jmp .chat_lp

.chk_think:
    lea rdi,[bm_input_buf]
    lea rsi,[k_cmd_think]
    call str_eq
    test eax,eax
    jz .chk_stats
    xor byte [no_think],1
    mov rbx,[bm_env_ptr]
    mov rcx,[rbx+ENV_HUD_METRICS]
    xor eax,eax
    cmp byte [no_think],0
    sete al
    mov [rcx+HM_THINK_ON],eax
    xor edi,edi
    call [rbx+ENV_HUD_REFRESH]
    mov edi,0x007d8ea3
    call bm_set_fg
    lea rdi,[k_think_off]
    cmp byte [no_think],0
    jne .th_p
    lea rdi,[k_think_on]
.th_p:
    call sys_write_str
    jmp .chat_lp

.chk_stats:
    lea rdi,[bm_input_buf]
    lea rsi,[k_cmd_stats]
    call str_eq
    test eax,eax
    jz .chk_net
    mov edi,0x00f59e0b
    call bm_set_fg
    lea rdi,[k_st_pos]
    call sys_write_str
    mov rdi,[position]
    call sys_print_u64
    lea rdi,[k_st_slash]
    call sys_write_str
    mov rdi,[max_seq]
    call sys_print_u64
    lea rdi,[k_st_layers]
    call sys_write_str
    mov rdi,[nlayer]
    call sys_print_u64
    lea rdi,[k_st_exp]
    call sys_write_str
    mov rdi,[experts]
    call sys_print_u64
    lea rdi,[k_ui_stat3]
    call sys_write_str
    lea rdi,[newline]
    call sys_write_str
    jmp .chat_lp

.chk_net:
    lea rdi,[bm_input_buf]
    lea rsi,[k_cmd_net]
    call str_eq
    test eax,eax
    jz .chk_help
    mov edi,0x0022d3ee
    call bm_set_fg
    mov rax,[bm_env_ptr]
    call [rax+ENV_NET_INFO]
    mov edi,0x00e6edf3
    call bm_set_fg
    jmp .chat_lp

.chk_help:
    lea rdi,[bm_input_buf]
    lea rsi,[k_cmd_help]
    call str_eq
    test eax,eax
    jz .chk_shell
    mov edi,0x008b949e
    call bm_set_fg
    lea rdi,[k_ui_help]
    call sys_write_str
    jmp .chat_lp

.chk_shell:
    lea rdi,[bm_input_buf]
    lea rsi,[k_cmd_shell]
    call str_eq
    test eax,eax
    jz .chk_reboot
    jmp bm_return

.chk_reboot:
    lea rdi,[bm_input_buf]
    lea rsi,[k_cmd_reboot]
    call str_eq
    test eax,eax
    jz .chk_shut
    mov rax,[bm_env_ptr]
    call [rax+ENV_REBOOT]
    jmp .chat_lp

.chk_shut:
    lea rdi,[bm_input_buf]
    lea rsi,[k_cmd_shutdown]
    call str_eq
    test eax,eax
    jz .prompt_go
    mov rax,[bm_env_ptr]
    call [rax+ENV_POWEROFF]
    jmp .chat_lp

.prompt_go:
    lea rdi,[bm_input_buf]
    mov esi,256
    call bm_run_turn
    jmp .chat_lp

bm_return:
    mov rsp,[bm_saved_rsp]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; bm_run_turn(rdi=prompt_zstr, esi=max_gen_tokens)
; Encodes ChatML turn, runs IMMA/HMMA batched prefill + persistent DP4A decode,
; streams tokens to GOP + COM1, and prints hardware-timed tok/s!
; ============================================================================
section .text
%macro BM_PUSH_ID 1
    mov eax,[%1]
    stosd
%endmacro
%macro BM_LITERAL 2
    mov esi,%1
    mov edx,%2
    call encode_text
%endmacro

bm_run_turn:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,32
    ; [rsp+0]  = max_gen
    ; [rsp+8]  = gen_ticks (u64)
    ; [rsp+16] = last_pm_tick (u32)
    ; [rsp+24] = gen_count_actual (u64)

    mov [rsp+0],rsi
    mov [prompt_text],rdi

    ; Auto-reset context if close to max_seq
    mov rax,[position]
    add rax,384
    cmp rax,[max_seq]
    jb .pos_ok
    call clear_state
.pos_ok:
    ; Build Qwen3.5 ChatML tokens in text_ids
    lea rdi,[text_ids]
    cmp qword [position],0
    je .first_turn
    BM_PUSH_ID tok_end
    BM_LITERAL lf,1
.first_turn:
    BM_PUSH_ID tok_start
    BM_LITERAL user_role,5
    mov [out_end],rdi

    mov rdi,[prompt_text]
    call str_len
    mov rdx,rax
    mov rdi,[out_end]
    mov rsi,[prompt_text]
    call encode_text

    BM_PUSH_ID tok_end
    BM_LITERAL lf,1
    BM_PUSH_ID tok_start
    BM_LITERAL assistant_role,10
    BM_PUSH_ID tok_think
    cmp byte [no_think],0
    je .do_think
    BM_LITERAL double_lf,2
    BM_PUSH_ID tok_think_end
    BM_LITERAL double_lf,2
    jmp .toks_ready
.do_think:
    BM_LITERAL lf,1
.toks_ready:
    sub rdi,text_ids
    shr rdi,2
    mov [processed],rdi
    test rdi,rdi
    jz .done

    ; Print cyan Qwen3.5> or Qwen3.6> prefix
    mov edi,0x0038bdf8
    call bm_set_fg
    mov rax,[bm_env_ptr]
    mov rax,[rax+ENV_HUD_METRICS]
    lea rdi,[k_ui_qwen]
    cmp dword [rax+HM_IS_35B],2
    jne .qpref_go
    lea rdi,[k_ui_qwen36]
.qpref_go:
    call sys_write_str
    mov edi,0x00e6edf3
    call bm_set_fg

    ; Mark HUD state = PREFILL (1) & refresh live nvtop telemetry!
    mov rbx,[bm_env_ptr]
    mov rcx,[rbx+ENV_HUD_METRICS]
    mov dword [rcx+HM_INFERRING],1
    xor edi,edi
    call [rbx+ENV_HUD_REFRESH]

    ; Batched Tensor Core prefill in chunks of up to 512 tokens!
    lea rsi,[text_ids]
    mov rdx,[processed]
    call bm_prefill_ids

    ; Mark HUD state = DECODE (2) & refresh before decode timing starts!
    mov rbx,[bm_env_ptr]
    mov rcx,[rbx+ENV_HUD_METRICS]
    mov rax,[position]
    mov [rcx+HM_CTX_POS],rax
    mov dword [rcx+HM_INFERRING],2
    xor edi,edi
    call [rbx+ENV_HUD_REFRESH]

    ; Start ACPI PM timer right before greedy head + decode loop!
    mov qword [rsp+8],0
    mov qword [rsp+24],0
    mov rax,[bm_env_ptr]
    mov dx,[rax+ENV_TIMER_PORT]
    test dx,dx
    jz .no_t0
    in eax,dx
    mov [rsp+16],eax
.no_t0:
    call greedy_head
    mov r13d,eax

.gen_lp:
    cmp r13d,[tok_end]
    je .gen_end
    mov edi,r13d
    call write_token
    inc qword [rsp+24]
    ; Keep bare-metal LAN ARP/ICMP alive during interactive generation
    mov rax,[bm_env_ptr]
    call [rax+ENV_NET_POLL_RX]

    ; Accumulate 24-bit ACPI PM timer ticks safely
    mov rax,[bm_env_ptr]
    mov dx,[rax+ENV_TIMER_PORT]
    test dx,dx
    jz .no_t1
    in eax,dx
    mov ecx,eax
    sub ecx,[rsp+16]
    and ecx,0xffffff
    add [rsp+8],rcx
    mov [rsp+16],eax
.no_t1:
    ; Live HUD refresh every 12 tokens (excluding HUD draw time from tok/s!)
    mov rax,[rsp+24]
    xor edx,edx
    mov ecx,12
    div rcx
    test edx,edx
    jnz .no_live_hud
    mov rbx,[bm_env_ptr]
    mov r14,[rbx+ENV_HUD_METRICS]
    mov rax,[position]
    mov [r14+HM_CTX_POS],rax
    mov rcx,[rsp+8]
    test rcx,rcx
    jz .do_live_hud
    mov rax,[rsp+24]
    mov rdx,35795450
    mul rdx
    div rcx
    mov [r14+HM_CUR_TPS10],rax
    cmp rax,[r14+HM_PEAK_TPS10]
    jbe .do_live_hud
    mov [r14+HM_PEAK_TPS10],rax
.do_live_hud:
    xor edi,edi
    call [rbx+ENV_HUD_REFRESH]
    ; Re-anchor ACPI PM timer so HUD redraw never penalizes tok/s!
    mov rax,[bm_env_ptr]
    mov dx,[rax+ENV_TIMER_PORT]
    test dx,dx
    jz .no_live_hud
    in eax,dx
    mov [rsp+16],eax
.no_live_hud:
    mov rax,[rsp+24]
    cmp rax,[rsp+0]
    jae .commit_last
    mov rax,[position]
    inc rax
    cmp rax,[max_seq]
    jae .commit_last

    mov edi,r13d
    call decode_step_and_head
    mov r13d,eax
    jmp .gen_lp

.commit_last:
    mov [bm_last_tok],r13d
    lea rsi,[bm_last_tok]
    mov edx,1
    call forward

.gen_end:
    lea rdi,[newline]
    call sys_write_str
    ; Compute final tenths of tok/s & update HUD metrics + sparklines!
    xor r14d,r14d                       ; final tps10
    mov rcx,[rsp+8]
    test rcx,rcx
    jz .upd_hud_fin
    mov rax,[rsp+24]
    mov rdx,35795450
    mul rdx
    div rcx
    mov r14,rax
.upd_hud_fin:
    mov rbx,[bm_env_ptr]
    mov r15,[rbx+ENV_HUD_METRICS]
    mov rax,[position]
    mov [r15+HM_CTX_POS],rax
    mov rax,[rsp+24]
    add [r15+HM_TOTAL_GEN],rax
    inc qword [r15+HM_TURNS]
    mov dword [r15+HM_INFERRING],0
    test r14,r14
    jz .hud_ref_fin
    mov [r15+HM_CUR_TPS10],r14
    cmp r14,[r15+HM_PEAK_TPS10]
    jbe .hud_ref_fin
    mov [r15+HM_PEAK_TPS10],r14
.hud_ref_fin:
    mov edi,3                           ; bit0=query_pstate, bit1=push_tps_hist
    call [rbx+ENV_HUD_REFRESH]

    ; Print amber metrics: [XX tok | XXX.X tok/s | ctx=YYY/65536]
    mov edi,0x00f59e0b
    call bm_set_fg
    lea rdi,[k_ui_stat0]
    call sys_write_str
    mov rdi,[rsp+24]
    call sys_print_u64
    lea rdi,[k_ui_stat1]
    call sys_write_str
    test r14,r14
    jz .no_tps
    mov rax,r14
    xor edx,edx
    mov rcx,10
    div rcx
    push rdx
    mov rdi,rax
    call sys_print_u64
    mov al,'.'
    call bm_emit
    pop rdi
    call sys_print_u64
    lea rdi,[k_ui_stat2]
    call sys_write_str
.no_tps:
    mov rdi,[position]
    call sys_print_u64
    lea rdi,[k_st_slash]
    call sys_write_str
    mov rdi,[max_seq]
    call sys_print_u64
    lea rdi,[k_ui_stat3]
    call sys_write_str
    mov edi,0x00e6edf3
    call bm_set_fg
    lea rdi,[newline]
    call sys_write_str
.done:
    add rsp,32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

bm_prefill_ids:
    mov [bm_chunk_in],rsi
    mov [bm_chunk_rem],rdx
.lp:
    mov rdx,[bm_chunk_rem]
    test rdx,rdx
    jz .done
    mov eax,CHUNK
    cmp rdx,rax
    cmova rdx,rax
    mov [bm_chunk_sz],rdx
    mov rsi,[bm_chunk_in]
    call forward
    mov rax,[bm_env_ptr]
    call [rax+ENV_NET_POLL_RX]
    mov rax,[bm_chunk_sz]
    sub [bm_chunk_rem],rax
    shl rax,2
    add [bm_chunk_in],rax
    jmp .lp
.done:
    ret

; ============================================================================
; bm_http_generate(rdi=req_ptr, rsi=out_stats_ptr) -> eax = 1 ok
; Stateless OpenAI ChatML inference entry point called by net/http_openai.inc!
; Resets KV/DeltaNet cleanly, formats full messages[] array, streams every
; token to req.stream_cb(rdi=bytes, esi=len, rdx=cb_ctx), updates live HUD!
; ============================================================================
bm_http_generate:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,80
    ; Stack locals (survive encode_text / decode_token_piece clobbers!):
    ;   [rsp+0]  = req_ptr
    ;   [rsp+8]  = out_stats_ptr
    ;   [rsp+16] = gen_ticks (u64)
    ;   [rsp+24] = last_pm_tick (u32)
    ;   [rsp+32] = comp_tokens (u64)
    ;   [rsp+40] = finish_reason (0=stop, 1=length, 2=abort)
    ;   [rsp+48] = msg_idx (u64)
    ;   [rsp+56] = msg_count (u64)
    ;   [rsp+64] = msgs_ptr (u64)
    ;   [rsp+72] = tok_cursor (u64)

    mov [rsp+0],rdi
    mov [rsp+8],rsi
    mov qword [rsp+16],0
    mov qword [rsp+32],0
    mov qword [rsp+40],0

    ; Fresh KV + DeltaNet state for every stateless OpenAI HTTP request
    call clear_state

    mov rax,[rsp+0]
    mov rcx,[rax+HREQ_MSGS_PTR]
    mov rdx,[rax+HREQ_MSG_COUNT]
    mov [rsp+64],rcx
    mov [rsp+56],rdx
    mov qword [rsp+48],0
    lea rdi,[text_ids]
    mov [rsp+72],rdi

.enc_msg:
    mov rax,[rsp+48]
    cmp rax,[rsp+56]
    jae .enc_asst

    ; Compute pointer to msgs[i] (24 bytes each)
    imul rcx,rax,24
    add rcx,[rsp+64]
    mov rdx,[rcx+0]                     ; role: 0=system, 1=user, 2=assistant
    push qword [rcx+16]                 ; text_len
    push qword [rcx+8]                  ; text_ptr

    mov rdi,[rsp+72+16]
    BM_PUSH_ID tok_start
    cmp rdx,0
    je .r_sys
    cmp rdx,2
    je .r_asst
    BM_LITERAL user_role,5
    jmp .r_txt
.r_sys:
    BM_LITERAL system_role,7
    jmp .r_txt
.r_asst:
    BM_LITERAL assistant_role,10
.r_txt:
    pop rsi                             ; text_ptr
    pop rdx                             ; text_len
    test rdx,rdx
    jz .r_end
    call encode_text
.r_end:
    BM_PUSH_ID tok_end
    BM_LITERAL lf,1
    mov [rsp+72],rdi
    inc qword [rsp+48]
    jmp .enc_msg

.enc_asst:
    mov rdi,[rsp+72]
    BM_PUSH_ID tok_start
    BM_LITERAL assistant_role,10
    BM_PUSH_ID tok_think
    cmp byte [no_think],0
    je .h_think
    BM_LITERAL double_lf,2
    BM_PUSH_ID tok_think_end
    BM_LITERAL double_lf,2
    jmp .h_toks_ready
.h_think:
    BM_LITERAL lf,1
.h_toks_ready:
    sub rdi,text_ids
    shr rdi,2
    ; Clamp prompt length safely below max_seq - 64
    mov rax,[max_seq]
    sub rax,64
    cmp rdi,rax
    jbe .p_ok
    mov rdi,rax
.p_ok:
    mov [processed],rdi
    xor r14d,r14d
    test rdi,rdi
    jz .h_fin_stats

    ; Mark HUD state = PREFILL (1) & refresh live nvtop telemetry
    mov rbx,[bm_env_ptr]
    mov rcx,[rbx+ENV_HUD_METRICS]
    mov dword [rcx+HM_INFERRING],1
    xor edi,edi
    call [rbx+ENV_HUD_REFRESH]

    ; Prefill full ChatML prompt on RTX 3090 Tensor Cores
    lea rsi,[text_ids]
    mov rdx,[processed]
    call bm_prefill_ids

    ; Mark HUD state = DECODE (2)
    mov rbx,[bm_env_ptr]
    mov rcx,[rbx+ENV_HUD_METRICS]
    mov rax,[position]
    mov [rcx+HM_CTX_POS],rax
    mov dword [rcx+HM_INFERRING],2
    xor edi,edi
    call [rbx+ENV_HUD_REFRESH]

    ; Start ACPI PM timer right before first token!
    mov rax,[bm_env_ptr]
    mov dx,[rax+ENV_TIMER_PORT]
    test dx,dx
    jz .h_no_t0
    in eax,dx
    mov [rsp+24],eax
.h_no_t0:
    call greedy_head
    mov r13d,eax

.h_gen_lp:
    cmp r13d,[tok_end]
    je .h_stop_eos

    ; Decode token bytes -> rsi=bytes_ptr, rdx=len (note: clobbers rbx!)
    mov edi,r13d
    call decode_token_piece
    ; Invoke HTTP callback: cb(rdi=bytes, esi=len, rdx=cb_ctx) -> eax=1/0
    mov rdi,rsi
    mov esi,edx
    mov rax,[rsp+0]
    mov rdx,[rax+HREQ_CB_CTX]
    call [rax+HREQ_STREAM_CB]
    inc qword [rsp+32]                  ; comp_tokens++
    test eax,eax
    jnz .h_cb_ok
    mov qword [rsp+40],2                ; finish = abort (client disconnected)
    jmp .h_gen_end

.h_cb_ok:
    ; Accumulate 24-bit ACPI PM timer ticks
    mov rax,[bm_env_ptr]
    mov dx,[rax+ENV_TIMER_PORT]
    test dx,dx
    jz .h_no_t1
    in eax,dx
    mov ecx,eax
    sub ecx,[rsp+24]
    and ecx,0xffffff
    add [rsp+16],rcx
    mov [rsp+24],eax
.h_no_t1:
    ; Live HUD refresh every 12 tokens (re-anchoring PM timer!)
    mov rax,[rsp+32]
    xor edx,edx
    mov ecx,12
    div rcx
    test edx,edx
    jnz .h_no_hud
    mov rbx,[bm_env_ptr]
    mov r14,[rbx+ENV_HUD_METRICS]
    mov rax,[position]
    mov [r14+HM_CTX_POS],rax
    mov rcx,[rsp+16]
    test rcx,rcx
    jz .h_do_hud
    mov rax,[rsp+32]
    mov rdx,35795450
    mul rdx
    div rcx
    mov [r14+HM_CUR_TPS10],rax
    cmp rax,[r14+HM_PEAK_TPS10]
    jbe .h_do_hud
    mov [r14+HM_PEAK_TPS10],rax
.h_do_hud:
    xor edi,edi
    call [rbx+ENV_HUD_REFRESH]
    mov rax,[bm_env_ptr]
    mov dx,[rax+ENV_TIMER_PORT]
    test dx,dx
    jz .h_no_hud
    in eax,dx
    mov [rsp+24],eax
.h_no_hud:
    mov rax,[rsp+0]
    mov rcx,[rax+HREQ_MAX_TOKENS]
    cmp [rsp+32],rcx
    jae .h_stop_len
    mov rax,[position]
    inc rax
    cmp rax,[max_seq]
    jae .h_stop_len

    mov edi,r13d
    call decode_step_and_head
    mov r13d,eax
    jmp .h_gen_lp

.h_stop_eos:
    mov qword [rsp+40],0                ; finish = "stop"
    jmp .h_gen_end

.h_stop_len:
    mov qword [rsp+40],1                ; finish = "length"
    mov [bm_last_tok],r13d
    lea rsi,[bm_last_tok]
    mov edx,1
    call forward

.h_gen_end:
    ; Compute final tenths of tok/s & update HUD metrics + sparklines!
    xor r14d,r14d
    mov rcx,[rsp+16]
    test rcx,rcx
    jz .h_upd_hud
    mov rax,[rsp+32]
    mov rdx,35795450
    mul rdx
    div rcx
    mov r14,rax
.h_upd_hud:
    mov rbx,[bm_env_ptr]
    mov r15,[rbx+ENV_HUD_METRICS]
    mov rax,[position]
    mov [r15+HM_CTX_POS],rax
    mov rax,[rsp+32]
    add [r15+HM_TOTAL_GEN],rax
    inc qword [r15+HM_TURNS]
    mov dword [r15+HM_INFERRING],0
    test r14,r14
    jz .h_ref_fin
    mov [r15+HM_CUR_TPS10],r14
    cmp r14,[r15+HM_PEAK_TPS10]
    jbe .h_ref_fin
    mov [r15+HM_PEAK_TPS10],r14
.h_ref_fin:
    mov edi,3
    call [rbx+ENV_HUD_REFRESH]

.h_fin_stats:
    mov rbx,[rsp+8]
    test rbx,rbx
    jz .h_ret
    mov rax,[processed]
    mov [rbx+HSTAT_PROMPT_TOKS],rax
    mov rax,[rsp+32]
    mov [rbx+HSTAT_COMP_TOKS],rax
    mov [rbx+HSTAT_TPS10],r14
    mov rax,[rsp+40]
    mov [rbx+HSTAT_FINISH],rax
.h_ret:
    mov eax,1
    add rsp,80
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Bare-Metal Shims replacing nvrm.o & syscalls.o (ZERO Linux syscalls!)
; ============================================================================
gpu_init:
    xor eax,eax
    ret

gpu_alloc:
    mov rax,[bm_env_ptr]
    jmp [rax+ENV_GPU_ALLOC]

gpu_dma_copy:
    mov rax,[bm_env_ptr]
    jmp [rax+ENV_GPU_DMA_COPY]

gpu_submit_compute:
    mov rax,[bm_env_ptr]
    jmp [rax+ENV_GPU_SUBMIT]

gpu_wait_u64:
    mov rax,[bm_env_ptr]
    jmp [rax+ENV_GPU_WAIT_U64]

; host_device.asm calls gpu_fill_qmd_base(rdi=qmd, rsi=prog_va, edx=prog_sz,
;   rcx=cbuf0_ptr, r8d=regs, r9d=shmem); m2_fill_qmd_base also wants r10=cbuf0_cpu_ptr!
gpu_fill_qmd_base:
    mov r10,rcx
    mov rax,[bm_env_ptr]
    jmp [rax+ENV_GPU_FILL_QMD]

bm_emit:
    push rcx
    mov rcx,[bm_env_ptr]
    call [rcx+ENV_EMIT]
    pop rcx
    ret

bm_emit_ser:
    push rcx
    mov rcx,[bm_env_ptr]
    call [rcx+ENV_EMIT_SER]
    pop rcx
    ret

bm_set_fg:
    push rax
    mov rax,[bm_env_ptr]
    call [rax+ENV_SET_FG]
    pop rax
    ret

; File shims for gg_open (points directly to GGUF already loaded in RAM!)
sys_openat_ro:
    mov eax,3
    ret

sys_fstat:
    mov rax,[bm_env_ptr]
    mov rax,[rax+ENV_GGUF_SIZE]
    mov [rsi+48],rax
    xor eax,eax
    ret

sys_mmap_file:
    mov rax,[bm_env_ptr]
    mov rax,[rax+ENV_GGUF_BASE]
    ret

sys_close:
    xor eax,eax
    ret

; sys_write_all(edi=fd, rsi=buf, rdx=len) -> streams to GOP + COM1
sys_write_all:
    push rbx
    push r12
    push r13
    mov r12,rsi
    mov r13,rdx
    xor ebx,ebx
.lp:
    cmp rbx,r13
    jae .done
    movzx eax,byte [r12+rbx]
    cmp al,10
    jne .not_nl
    mov al,13
    call bm_emit
    mov al,10
    call bm_emit
    jmp .nxt
.not_nl:
    cmp al,9
    jne .not_tab
    mov al,' '
    call bm_emit
    call bm_emit
    jmp .nxt
.not_tab:
    cmp al,32
    jb .nxt
    cmp al,126
    jbe .raw
    call bm_emit_ser
    jmp .nxt
.raw:
    call bm_emit
.nxt:
    inc rbx
    jmp .lp
.done:
    mov rax,r13
    pop r13
    pop r12
    pop rbx
    ret

sys_write_str:
    push rdi
    call str_len
    pop rsi
    mov rdx,rax
    mov edi,1
    jmp sys_write_all

sys_print_u64:
    push rbx
    push rcx
    push rdx
    sub rsp,32
    lea rbx,[rsp+31]
    mov byte [rbx],0
    mov rax,rdi
    test rax,rax
    jnz .div
    dec rbx
    mov byte [rbx],'0'
    jmp .pr
.div:
    test rax,rax
    jz .pr
    xor edx,edx
    mov ecx,10
    div rcx
    add dl,'0'
    dec rbx
    mov [rbx],dl
    jmp .div
.pr:
    mov rdi,rbx
    call sys_write_str
    add rsp,32
    pop rdx
    pop rcx
    pop rbx
    ret

str_len:
    xor eax,eax
.lp:
    cmp byte [rdi+rax],0
    je .done
    inc rax
    jmp .lp
.done:
    ret

str_eq:
.lp:
    mov al,[rdi]
    cmp al,[rsi]
    jne .ne
    test al,al
    jz .eq
    inc rdi
    inc rsi
    jmp .lp
.eq:
    mov eax,1
    ret
.ne:
    xor eax,eax
    ret

; Minimal stubs for unused CLI/sampling helpers referenced by included files
usage_error:
fatal:
    call sys_write_str
    lea rdi,[newline]
    call sys_write_str
    jmp bm_return
success:
    jmp bm_return
next_option:
parse_f32:
    xorps xmm0,xmm0
    ret

; ============================================================================
; Data & BSS
; ============================================================================
section .rodata
k_dummy_path: db 'QWEN35.GGUF',0
system_role:  db 'system',10
user_role:    db 'user',10
assistant_role: db 'assistant',10
lf:           db 10
double_lf:    db 10,10
newline:      db 10,0
k_bm_open:    db 'M3-Qwen3.5: Parsing GGUF v3 header in RAM...',10,0
k_bm_init:    db 'M3-Qwen3.5: Building graph geometry & BPE tokenizer...',10,0
k_bm_upload:  db 'M3-Qwen3.5: Uploading weights -> RTX 3090 GDDR6X via 0xC7B5 DMA...',10,0
k_bm_alloc:   db 'M3-Qwen3.5: Packing IMMA Q8 views, DeltaNet/KV states & decode graph...',10,0
k_bm_ready:   db '*** Qwen3.5 BARE-METAL ENGINE READY ON REAL RTX 3090 (ZERO LINUX!) ***',10,0
k_hdr_35b:    db 'ZERO LINUX  |  RTX 3090 GA102 24GB  |  PURE NASM + SM86 SASS  |  Qwen3.5-35B-A3B Q4_K_M  |  /help',0
k_hdr_08b:    db 'ZERO LINUX  |  RTX 3090 GA102 24GB  |  PURE NASM + SM86 SASS  |  Qwen3.5-0.8B Q8_0  |  /help',0
k_banner_35b: db 'llm.asm :: Qwen3.5-35B-A3B Online (RTX 3090)',10,0
k_banner_36b: db 'llm.asm :: Qwen3.6-35B-A3B Online (RTX 3090)',10,0
k_banner_08b: db 'llm.asm :: Qwen3.5-0.8B Online (RTX 3090)',10,0
k_banner_sub: db '64K FP16 KV + Gated DeltaNet + 256-MoE SASS',10,0
k_ui_you:     db 'You> ',0
k_ui_qwen:    db 'Qwen3.5> ',0
k_ui_qwen36:  db 'Qwen3.6> ',0
k_meta_name:  db 'general.name',0
k_ui_stat0:   db '[',0
k_ui_stat1:   db ' tok | ',0
k_ui_stat2:   db ' tok/s | ctx=',0
k_ui_stat3:   db ']',0
k_smoke_prompt: db 'Explain in two short sentences what a GPU is.',0
k_cmd_clear:  db '/clear',0
k_cmd_think:  db '/think',0
k_cmd_stats:  db '/stats',0
k_cmd_net:    db '/net',0
k_cmd_help:   db '/help',0
k_cmd_shell:  db '/shell',0
k_cmd_reboot: db '/reboot',0
k_cmd_shutdown: db '/shutdown',0
k_think_on:   db '[Thinking mode: ON]',10,0
k_think_off:  db '[Thinking mode: OFF]',10,0
k_st_pos:     db '[ctx=',0
k_st_slash:   db '/',0
k_st_layers:  db ' | layers=',0
k_st_exp:     db ' | experts=',0
k_ui_help:    db 'Commands: /clear (reset KV+DeltaNet)  /think  /stats  /net  /shell  /reboot  /shutdown',10,0

section .bss
bm_env_ptr:   resq 1
bm_saved_rsp: resq 1
bm_chunk_in:  resq 1
bm_chunk_rem: resq 1
bm_chunk_sz:  resq 1
bm_last_tok:  resd 1
first_id:     resd 1
device:       resd 1
kv_half:      resb 1
use_imma:     resb 1
no_think:     resb 1
raw_mode:     resb 1
alignb 8
gen_count:    resq 1
prompt_text:  resq 1
processed:    resq 1
bm_input_buf: resb 1024

; Include the EXACT unmodified battle-tested Qwen3.5 engine modules!
%include "gguf_qwen35.asm"
%include "host_device.asm"
%include "host_graph.asm"
%include "host_tokenizer.asm"
%include "host_sampling.asm"
