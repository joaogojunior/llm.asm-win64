; ============================================================================
; hal/net_ops.inc - Bare-Metal NIC Driver HAL Contract (Pure x86-64 NASM)
;
; Every NIC driver under baremetal/drivers/net_<chip>/ implements this stable
; interface so the ARP/IPv4/ICMP/UDP/DHCP/TCP stack, OpenAI HTTP/SSE server,
; embedded Web Chat UI, and 1280x800 llm.asm HUD require ZERO NIC changes.
; ============================================================================

; PCI ID table entry layout (16 bytes per supported NIC SKU, 100% PIC-safe!):
;   +0  : dd pci_dev_vendor  ((device_id << 16) | vendor_id; 0 = end)
;   +4  : dd flags           (driver capability / chip-variant flags)
;   +8  : dd name_rel_off    (offset from net_pci_id_table to name zstr)
;   +12 : dd reserved
%define NET_PCI_ENTRY_SIZE  16
%define NET_PCI_DEV_VENDOR  0
%define NET_PCI_FLAGS       4
%define NET_PCI_NAME_OFF    8

; Unified bare-metal NIC driver vtable (48 bytes, 6 qword slots)
; Each driver populates `net_ops_table` at init time:
;   +0  : init()                        -> eax=1 ready / 0 absent or error
;   +8  : rx_poll(rdi=dst, esi=max_len) -> eax=frame_len (0 if ring empty)
;   +16 : tx_send(rdi=src, esi=len)     -> eax=1 ok / 0 busy or error
;   +24 : get_mac(rdi=out_6bytes)
;   +32 : link_status()                 -> eax=1 link up / 0 down
;   +40 : reserved
%define NET_OPS_INIT        0
%define NET_OPS_RX_POLL     8
%define NET_OPS_TX_SEND     16
%define NET_OPS_GET_MAC     24
%define NET_OPS_LINK_STATUS 32

; ----------------------------------------------------------------------------
; net_match_pci_id(eax = (device_id<<16)|vendor_id) -> rax = entry_ptr or 0
; Walks active driver's `net_pci_id_table` (terminated by dword 0).
; ----------------------------------------------------------------------------
net_match_pci_id:
    push rbx
    lea rbx,[net_pci_id_table]
.lp:
    mov edx,[rbx+NET_PCI_DEV_VENDOR]
    test edx,edx
    jz .not_found
    cmp edx,eax
    je .found
    add rbx,NET_PCI_ENTRY_SIZE
    jmp .lp
.found:
    mov rax,rbx
    pop rbx
    ret
.not_found:
    xor eax,eax
    pop rbx
    ret
