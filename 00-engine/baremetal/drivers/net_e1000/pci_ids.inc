; ============================================================================
; drivers/net_e1000/pci_ids.inc - Supported Intel e1000 / e1000e NIC Table
; ============================================================================

%macro NET_SKU 3
    dd ((%2 << 16) | %1)
    dd 0
    dd (%3 - net_pci_id_table)
    dd 0
%endmacro

align 8, db 0
net_pci_id_table:
    NET_SKU 0x8086, 0x100e, k_nic_82540em
    NET_SKU 0x8086, 0x10d3, k_nic_82574l
    NET_SKU 0x8086, 0x100f, k_nic_82545em
    NET_SKU 0x8086, 0x1004, k_nic_82543gc
    dd 0, 0, 0, 0

k_nic_82540em: db `e1000`,0
k_nic_82574l:  db `e1000e`,0
k_nic_82545em: db `e1000`,0
k_nic_82543gc: db `e1000`,0
