; ============================================================================
; drivers/net_e1000/e1000.inc - Pure x86-64 NASM Intel e1000/e1000e NIC Driver
;
; Implements hal/net_ops.inc for Intel 82540EM (8086:100E — QEMU/Proxmox),
; 82574L (8086:10D3 — e1000e), 82545EM (8086:100F), and 82543GC (8086:1004).
; Zero Linux, zero interrupts (pure polling Ring-0), full 64-bit DMA PA rings.
; ============================================================================

; Intel e1000 MMIO Register Offsets (BAR0, mapped UC by build_tables)
%define E1000_CTRL          0x0000
%define E1000_STATUS        0x0008
%define E1000_EERD          0x0014
%define E1000_ICR           0x00C0
%define E1000_IMS           0x00D0
%define E1000_IMC           0x00D8
%define E1000_RCTL          0x0100
%define E1000_TCTL          0x0400
%define E1000_TIPG          0x0410
%define E1000_RDBAL         0x2800
%define E1000_RDBAH         0x2804
%define E1000_RDLEN         0x2808
%define E1000_RDH           0x2810
%define E1000_RDT           0x2818
%define E1000_TDBAL         0x3800
%define E1000_TDBAH         0x3804
%define E1000_TDLEN         0x3808
%define E1000_TDH           0x3810
%define E1000_TDT           0x3818
%define E1000_MTA_BASE      0x5200
%define E1000_RAL0          0x5400
%define E1000_RAH0          0x5404

; Control / Status / Ring bitmasks
%define E1000_CTRL_LRST     (1 << 3)
%define E1000_CTRL_ASDE     (1 << 5)
%define E1000_CTRL_SLU      (1 << 6)
%define E1000_CTRL_RST      (1 << 26)
%define E1000_CTRL_VME      (1 << 30)
%define E1000_CTRL_PHY_RST  (1 << 31)
%define E1000_STATUS_LU     (1 << 1)

; RCTL: EN(1<<1) | BAM(1<<15) | BSIZE_2048(0<<16) | SECRC(1<<26)
%define E1000_RCTL_VAL      0x04008002
; TCTL: EN(1<<1) | PSP(1<<3) | CT=0x10(<<4) | COLD=0x40(<<12)
%define E1000_TCTL_VAL      0x0004010A
; TIPG: IPGT=10 | IPGR1=8(<<10) | IPGR2=6(<<20)
%define E1000_TIPG_VAL      0x0060200A

; TX descriptor command flags: EOP(1) | IFCS(2) | RS(8)
%define E1000_TXD_CMD       0x0B
%define E1000_DESC_DD       0x01
%define E1000_RXD_EOP       0x02

; ----------------------------------------------------------------------------
; e1000_delay_ms(edi = milliseconds) - bounded wait using ACPI PM timer
; ----------------------------------------------------------------------------
e1000_delay_ms:
    push rbx
    push rcx
    push rdx
    mov dx,[timer_port]
    test dx,dx
    jz .fallback
    mov eax,edi
    imul eax,3580                       ; ~3,579.545 ticks/ms
    mov ebx,eax
    in eax,dx
    and eax,0xffffff
    mov ecx,eax
.pm_lp:
    push rcx
    mov ecx,500
.pm_p:
    pause
    dec ecx
    jnz .pm_p
    pop rcx
    in eax,dx
    and eax,0xffffff
    sub eax,ecx
    and eax,0xffffff
    cmp eax,ebx
    jb .pm_lp
    jmp .done
.fallback:
    mov ecx,edi
    shl ecx,16
.fb_lp:
    pause
    dec ecx
    jnz .fb_lp
.done:
    pop rdx
    pop rcx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; e1000_eerd_word(rdi=bar0, esi=word_addr) -> eax=u16 word (or -1 on timeout)
; Supports both 82540EM (addr<<8, done=bit4) and 82574L (addr<<2, done=bit1).
; ----------------------------------------------------------------------------
e1000_eerd_word:
    push rcx
    push rdx
    mov eax,esi
    mov edx,0x10                        ; 82540EM DONE bit = bit 4
    cmp dword [net_pci_id],0x10d38086   ; 82574L e1000e?
    jne .sh8
    shl eax,2
    mov edx,0x02                        ; 82574L DONE bit = bit 1
    jmp .start
.sh8:
    shl eax,8
.start:
    or eax,1                            ; START bit
    mov [rdi+E1000_EERD],eax
    mov ecx,200000
.poll:
    mov eax,[rdi+E1000_EERD]
    test eax,edx
    jnz .ok
    pause
    dec ecx
    jnz .poll
    mov eax,-1
    jmp .ret
.ok:
    shr eax,16
    and eax,0xffff
.ret:
    pop rdx
    pop rcx
    ret

; ----------------------------------------------------------------------------
; e1000_init() -> eax = 1 ready, 0 if reset or MAC discovery failed
; ----------------------------------------------------------------------------
e1000_init:
    push r12
    push r13
    push r14
    mov r14,[net_mmio]

    ; Capture pre-reset MAC from RAL0/RAH0 if firmware already loaded it.
    mov eax,[r14+E1000_RAL0]
    mov edx,[r14+E1000_RAH0]
    and edx,0xffff
    mov [net_mac+0],eax
    mov [net_mac+4],dx

    ; Mask interrupts and issue software reset (CTRL.RST).
    mov dword [r14+E1000_IMC],0xffffffff
    mov dword [r14+E1000_IMS],0
    mov eax,[r14+E1000_ICR]             ; read-to-clear pending ICR

    mov eax,[r14+E1000_CTRL]
    or eax,E1000_CTRL_RST
    mov [r14+E1000_CTRL],eax
    mov edi,10
    call e1000_delay_ms

    ; Wait for CTRL.RST self-clear (bounded)
    mov ecx,100000
.wait_rst:
    test dword [r14+E1000_CTRL],E1000_CTRL_RST
    jz .rst_ok
    pause
    dec ecx
    jnz .wait_rst
    jmp .no_nic
.rst_ok:
    ; Disable interrupts again after reset
    mov dword [r14+E1000_IMC],0xffffffff
    mov dword [r14+E1000_IMS],0
    mov eax,[r14+E1000_ICR]

    ; Set Link Up (SLU | ASDE), clear LRST / VME / PHY_RST
    mov eax,[r14+E1000_CTRL]
    and eax,~(E1000_CTRL_LRST | E1000_CTRL_VME | E1000_CTRL_PHY_RST)
    or eax,(E1000_CTRL_SLU | E1000_CTRL_ASDE)
    mov [r14+E1000_CTRL],eax
    mov edi,10
    call e1000_delay_ms

    ; Prefer post-reset RAL0/RAH0, then the saved MAC, then EEPROM.
    mov eax,[r14+E1000_RAL0]
    mov edx,[r14+E1000_RAH0]
    and edx,0xffff
    mov ecx,eax
    or ecx,edx
    jz .chk_saved_mac
    mov [net_mac+0],eax
    mov [net_mac+4],dx
    jmp .mac_ready

.chk_saved_mac:
    mov eax,[net_mac+0]
    movzx edx,word [net_mac+4]
    or eax,edx
    jnz .mac_ready

    ; Fallback: read EEPROM words 0, 1, 2 via EERD
    mov rdi,r14
    xor esi,esi
    call e1000_eerd_word
    cmp eax,-1
    je .no_nic
    mov [net_mac+0],ax

    mov rdi,r14
    mov esi,1
    call e1000_eerd_word
    cmp eax,-1
    je .no_nic
    mov [net_mac+2],ax

    mov rdi,r14
    mov esi,2
    call e1000_eerd_word
    cmp eax,-1
    je .no_nic
    mov [net_mac+4],ax

.mac_ready:
    ; Program RAL0 / RAH0 (with AV bit 31 set) so unicast filter matches our MAC
    mov eax,[net_mac+0]
    mov [r14+E1000_RAL0],eax
    movzx eax,word [net_mac+4]
    or eax,0x80000000
    mov [r14+E1000_RAH0],eax

    ; Zero 128-entry Multicast Table Array (MTA)
    xor ecx,ecx
.clr_mta:
    mov dword [r14+E1000_MTA_BASE+rcx*4],0
    inc ecx
    cmp ecx,128
    jb .clr_mta

    ; Initialize the RX ring with identity-mapped 64-bit DMA addresses.
    lea r12,[net_rx_ring]
    lea r13,[net_rx_bufs]
    xor ecx,ecx
.init_rx:
    mov [r12+0],r13                     ; 64-bit physical buffer address
    mov qword [r12+8],0                 ; length=0, cksum=0, status=0, errors=0, special=0
    add r12,16
    add r13,NET_PKT_BUF_STRIDE
    inc ecx
    cmp ecx,NET_RX_DESC_CNT
    jb .init_rx
    sfence

    lea rax,[net_rx_ring]
    mov [r14+E1000_RDBAL],eax
    shr rax,32
    mov [r14+E1000_RDBAH],eax
    mov dword [r14+E1000_RDLEN],NET_RX_DESC_CNT * 16
    mov dword [r14+E1000_RDH],0
    mov dword [r14+E1000_RDT],NET_RX_DESC_CNT - 1
    mov dword [net_rx_cur],0
    mov dword [r14+E1000_RCTL],E1000_RCTL_VAL

    ; 7. Initialize 32-descriptor TX Ring (status=DD so all slots start free)
    lea r12,[net_tx_ring]
    lea r13,[net_tx_bufs]
    xor ecx,ecx
.init_tx:
    mov [r12+0],r13                     ; 64-bit physical buffer address
    mov qword [r12+8],0
    mov byte [r12+12],E1000_DESC_DD     ; mark descriptor ready/free
    add r12,16
    add r13,NET_PKT_BUF_STRIDE
    inc ecx
    cmp ecx,NET_TX_DESC_CNT
    jb .init_tx
    sfence

    lea rax,[net_tx_ring]
    mov [r14+E1000_TDBAL],eax
    shr rax,32
    mov [r14+E1000_TDBAH],eax
    mov dword [r14+E1000_TDLEN],NET_TX_DESC_CNT * 16
    mov dword [r14+E1000_TDH],0
    mov dword [r14+E1000_TDT],0
    mov dword [net_tx_cur],0
    mov dword [r14+E1000_TIPG],E1000_TIPG_VAL
    mov dword [r14+E1000_TCTL],E1000_TCTL_VAL

    mov eax,1

.done:
    pop r14
    pop r13
    pop r12
    ret
.no_nic:
    xor eax,eax
    jmp .done

; ----------------------------------------------------------------------------
; e1000_rx_poll(rdi=dst_buf, esi=max_len) -> eax = frame_len or 0
; Non-blocking! Zero MMIO reads when RX ring is empty.
; ----------------------------------------------------------------------------
e1000_rx_poll:
    push rbx
    push r12
    push r13
    mov r12,rdi                         ; dst_buf
    mov r13d,esi                        ; max_len
.again:
    mov ebx,[net_rx_cur]
    mov eax,ebx
    shl eax,4
    lea rdx,[net_rx_ring]
    add rdx,rax                         ; rdx = &rx_ring[cur]
    lfence
    movzx eax,byte [rdx+12]             ; status
    test al,E1000_DESC_DD
    jz .none

    movzx ecx,word [rdx+8]              ; frame length
    movzx r8d,byte [rdx+13]             ; errors
    mov r9d,eax                         ; save status (check EOP)

    ; Copy payload if valid single-descriptor Ethernet frame
    xor r10d,r10d                       ; copied_len = 0
    test r9b,E1000_RXD_EOP
    jz .recycle
    test r8b,r8b
    jnz .recycle
    cmp ecx,14
    jb .recycle
    cmp ecx,1522
    ja .recycle
    cmp ecx,r13d
    cmova ecx,r13d
    mov r10d,ecx

    mov rax,rbx
    shl rax,11                          ; idx * 2048
    lea rsi,[net_rx_bufs]
    add rsi,rax
    mov rdi,r12
    rep movsb
    inc qword [net_rx_pkts]

.recycle:
    mov qword [rdx+8],0                 ; clear length/status/errors for HW reuse
    sfence
    mov r11,[net_mmio]
    mov [r11+E1000_RDT],ebx             ; return descriptor ebx to hardware
    lea eax,[ebx+1]
    and eax,NET_RX_DESC_MASK
    mov [net_rx_cur],eax

    test r10d,r10d
    jz .again                           ; skipped bad/runt frame, check next
    mov eax,r10d
    pop r13
    pop r12
    pop rbx
    ret

.none:
    pop r13
    pop r12
    pop rbx
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; e1000_tx_send(rdi=frame_ptr, esi=len) -> eax = 1 ok / 0 busy or invalid
; ----------------------------------------------------------------------------
e1000_tx_send:
    cmp esi,14
    jb .fail
    cmp esi,1518
    ja .fail

    push rbx
    push rcx
    push rsi
    push rdi
    push r12

    mov ebx,[net_tx_cur]
    mov eax,ebx
    shl eax,4
    lea r12,[net_tx_ring]
    add r12,rax                         ; r12 = &tx_ring[cur]

    ; Wait briefly for TX slot DD bit (usually already 1)
    mov ecx,200000
.wait_dd:
    lfence
    test byte [r12+12],E1000_DESC_DD
    jnz .slot_ok
    pause
    dec ecx
    jnz .wait_dd
    pop r12
    pop rdi
    pop rsi
    pop rcx
    pop rbx
.fail:
    xor eax,eax
    ret

.slot_ok:
    ; Copy frame into DMA TX buffer
    mov rax,rbx
    shl rax,11                          ; idx * 2048
    lea rdx,[net_tx_bufs]
    add rdx,rax
    mov rcx,rsi                         ; len (zero-extended from esi)
    mov rsi,rdi                         ; src = frame_ptr
    mov rdi,rdx                         ; dst = net_tx_bufs[idx]
    mov edx,ecx                         ; save len
    rep movsb

    ; Fill descriptor and ring TDT doorbell
    mov [r12+8],dx                      ; length
    mov byte [r12+10],0                 ; cso
    mov byte [r12+11],E1000_TXD_CMD     ; EOP | IFCS | RS
    mov byte [r12+12],0                 ; clear DD status
    mov byte [r12+13],0                 ; css
    mov word [r12+14],0                 ; special
    sfence

    lea eax,[ebx+1]
    and eax,NET_TX_DESC_MASK
    mov [net_tx_cur],eax
    mov rdx,[net_mmio]
    mov [rdx+E1000_TDT],eax
    inc qword [net_tx_pkts]

    pop r12
    pop rdi
    pop rsi
    pop rcx
    pop rbx
    mov eax,1
    ret

; ----------------------------------------------------------------------------
; e1000_link_status() -> eax = 1 link up, 0 down
; ----------------------------------------------------------------------------
e1000_link_status:
    xor eax,eax
    mov rdx,[net_mmio]
    test dword [rdx+E1000_STATUS],E1000_STATUS_LU
    setnz al
    ret

align 4, db 0
e1000_ops:
    dd e1000_init - e1000_ops, e1000_rx_poll - e1000_ops
    dd e1000_tx_send - e1000_ops, e1000_link_status - e1000_ops
