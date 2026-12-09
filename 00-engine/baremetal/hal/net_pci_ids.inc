; ============================================================================
; hal/net_pci_ids.inc - Supported bare-metal Ethernet controllers
; ============================================================================

%macro NET_SKU 5
    dd ((%2 << 16) | %1)
    dd %5
    dd (%3 - net_pci_id_table)
    dd (%4 - net_pci_id_table)
%endmacro

align 8, db 0
net_pci_id_table:
    NET_SKU 0x8086, 0x100e, k_nic_e1000,  e1000_ops,    0
    NET_SKU 0x8086, 0x10d3, k_nic_e1000e, e1000_ops,    0
    NET_SKU 0x8086, 0x100f, k_nic_e1000,  e1000_ops,    0
    NET_SKU 0x8086, 0x1004, k_nic_e1000,  e1000_ops,    0
    NET_SKU 0x10ec, 0x8168, k_nic_8168h,  rtl8168h_ops, 2
    dd 0, 0, 0, 0

k_nic_e1000:  db `e1000`,0
k_nic_e1000e: db `e1000e`,0
k_nic_8168h:  db `RTL8168H`,0
