; ============================================================================
; net/net_data.inc - Read-Only Strings & Protocol Constants for Bare-Metal Net
; ============================================================================

k_eth_bcast:     db 0xff,0xff,0xff,0xff,0xff,0xff
k_net_no_nic:    db `NET: no supported NIC detected (offline mode)\r\n`,0
k_net_dhcp_start: db `NET: Intel e1000 online, running DHCPv4...\r\n`,0
k_net_offline:   db `NET: OFFLINE (no NIC)\r\n`,0
k_net_st0:       db `NET: [`,0
k_net_st_mac:    db `] MAC=`,0
k_net_st_link:   db ` link=`,0
k_net_up:        db `UP`,0
k_net_down:      db `DOWN`,0
k_net_st_ip:     db `NET: http://`,0
k_net_st_port:   db `:8080/  GW=`,0
k_net_st_gw:     db ``,0
k_net_dhcp_tag:  db ` (DHCP)`,0
k_net_stat_tag:  db ` (STATIC)`,0
k_net_st_rx:     db `NET: rx_pkts=`,0
k_net_st_tx:     db ` tx_pkts=`,0
k_net_st_http:   db ` http_reqs=`,0
c_net:           db `net`,0

; HUD Card 5 Network Line strings
k_hud_net_lbl:   db `NET  : `,0
k_hud_net_off:   db `OFFLINE (no NIC)`,0
k_hud_net_p8080: db `:8080 [`,0
k_hud_net_rb:    db `]`,0

; Left chat pane LAN activity log strings
k_lan_log0:      db `[LAN `,0
k_lan_log1:      db `] POST /v1/chat/completions -> `,0
k_lan_log2:      db ` tok @ `,0
k_lan_log3:      db ` tok/s`,0

; HTTP routing & header tokens
k_hdr_cl:        db `content-length:`,0
k_hdr_expect:    db `expect:`,0
k_m_get:         db `GET`,0
k_m_post:        db `POST`,0
k_m_options:     db `OPTIONS`,0
k_p_root:        db `/`,0
k_p_index:       db `/index.html`,0
k_p_health:      db `/health`,0
k_p_models:      db `/v1/models`,0
k_p_chat:        db `/v1/chat/completions`,0

; JSON keys
k_jk_stream:     db `stream`,0
k_jk_max_tokens: db `max_tokens`,0
k_jk_max_comp:   db `max_completion_tokens`,0
k_jk_messages:   db `messages`,0
k_jk_role:       db `role`,0
k_jk_content:    db `content`,0
k_jk_text:       db `text`,0
k_jr_system:     db `system`,0
k_jr_assistant:  db `assistant`,0

; HTTP headers & status lines
k_http_100:      db `HTTP/1.1 100 Continue\r\n\r\n`
K_HTTP_100_LEN   equ ($ - k_http_100)
k_http_200:      db `HTTP/1.1 200 OK\r\n`,0
k_http_400:      db `HTTP/1.1 400 Bad Request\r\n`,0
k_http_404:      db `HTTP/1.1 404 Not Found\r\n`,0
k_http_413:      db `HTTP/1.1 413 Payload Too Large\r\n`,0
k_http_503:      db `HTTP/1.1 503 Service Unavailable\r\n`,0
k_http_ct_hdr:   db `Content-Type: `,0
k_ct_json:       db `application/json`,0
k_ct_html:       db `text/html; charset=utf-8`,0
k_http_crlf:     db `\r\n`,0
k_http_cors_cl:  db `Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\nContent-Length: `,0
k_http_hdr_end:  db `\r\n\r\n`,0

k_http_204_opts: db `HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nContent-Length: 0\r\nConnection: close\r\n\r\n`
K_HTTP_204_OPTS_LEN equ ($ - k_http_204_opts)

k_http_sse_hdr:  db `HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n\r\n`
K_HTTP_SSE_HDR_LEN equ ($ - k_http_sse_hdr)

; Static JSON responses & fragments
k_models_json:      db `{"object":"list","data":[{"id":"qwen3.5-35b-a3b","object":"model","created":1735689600,"owned_by":"llm.asm"}]}`
K_MODELS_JSON_LEN equ ($ - k_models_json)
k_models_json_36:   db `{"object":"list","data":[{"id":"qwen3.6-35b-a3b","object":"model","created":1735689600,"owned_by":"llm.asm"}]}`
K_MODELS_JSON_36_LEN equ ($ - k_models_json_36)

k_err_badreq:    db `{"error":{"message":"Bad HTTP request","type":"invalid_request_error"}}`
K_ERR_BADREQ_LEN equ ($ - k_err_badreq)
k_err_badjson:   db `{"error":{"message":"Invalid JSON or empty messages array","type":"invalid_request_error"}}`
K_ERR_BADJSON_LEN equ ($ - k_err_badjson)
k_err_notfound:  db `{"error":{"message":"Not found","type":"not_found"}}`
K_ERR_NOTFOUND_LEN equ ($ - k_err_notfound)
k_err_large:     db `{"error":{"message":"Request body exceeds 24 KiB buffer","type":"invalid_request_error"}}`
K_ERR_LARGE_LEN  equ ($ - k_err_large)
k_err_noeng:     db `{"error":{"message":"Inference engine not loaded","type":"server_error"}}`
K_ERR_NOENG_LEN  equ ($ - k_err_noeng)

; /health JSON fragments
k_hlth_0:        db `{"status":"ok","engine":"llm.asm","model":"`,0
k_hlth_m35:      db `Qwen3.5-35B-A3B-Q4_K_M`,0
k_hlth_m36:      db `Qwen3.6-35B-A3B-Q4_K_M`,0
k_hlth_m08:      db `Qwen3.5-0.8B-Q8_0`,0
k_hlth_gpu:      db `","gpu":"RTX 3090 GA102","temp_c":`,0
k_hlth_ps:       db `,"pstate":`,0
k_hlth_vu:       db `,"vram_used_mib":`,0
k_hlth_vt:       db `,"vram_total_mib":`,0
k_hlth_cu:       db `,"ctx_used":`,0
k_hlth_cm:       db `,"ctx_max":`,0
k_hlth_tps:      db `,"last_tps":`,0
k_hlth_ip:       db `,"ip":"`,0
k_hlth_port:     db `","port":8080,"rx_pkts":`,0
k_hlth_tx:       db `,"tx_pkts":`,0
k_hlth_end:      db `}`,0

; SSE chunks
k_sse_pre:          db `data: {"id":"chatcmpl-asm","object":"chat.completion.chunk","model":"qwen3.5-35b-a3b","choices":[{"index":0,"delta":{"content":"`,0
k_sse_pre_36:       db `data: {"id":"chatcmpl-asm","object":"chat.completion.chunk","model":"qwen3.6-35b-a3b","choices":[{"index":0,"delta":{"content":"`,0
k_sse_post:         db `"},"finish_reason":null}]}\n\n`,0

k_sse_done_stop:    db `data: {"id":"chatcmpl-asm","object":"chat.completion.chunk","model":"qwen3.5-35b-a3b","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n`
K_SSE_DONE_STOP_LEN equ ($ - k_sse_done_stop)
k_sse_done_stop_36: db `data: {"id":"chatcmpl-asm","object":"chat.completion.chunk","model":"qwen3.6-35b-a3b","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n`
K_SSE_DONE_STOP_36_LEN equ ($ - k_sse_done_stop_36)

k_sse_done_len:     db `data: {"id":"chatcmpl-asm","object":"chat.completion.chunk","model":"qwen3.5-35b-a3b","choices":[{"index":0,"delta":{},"finish_reason":"length"}]}\n\ndata: [DONE]\n\n`
K_SSE_DONE_LEN_LEN equ ($ - k_sse_done_len)
k_sse_done_len_36:  db `data: {"id":"chatcmpl-asm","object":"chat.completion.chunk","model":"qwen3.6-35b-a3b","choices":[{"index":0,"delta":{},"finish_reason":"length"}]}\n\ndata: [DONE]\n\n`
K_SSE_DONE_LEN_36_LEN equ ($ - k_sse_done_len_36)

; Non-streaming OpenAI chat.completion JSON fragments
k_cmpl_0:           db `{"id":"chatcmpl-asm","object":"chat.completion","created":1735689600,"model":"qwen3.5-35b-a3b","choices":[{"index":0,"message":{"role":"assistant","content":"`,0
k_cmpl_0_36:        db `{"id":"chatcmpl-asm","object":"chat.completion","created":1735689600,"model":"qwen3.6-35b-a3b","choices":[{"index":0,"message":{"role":"assistant","content":"`,0
k_cmpl_1:        db `"},"finish_reason":"`,0
k_fin_stop:      db `stop`,0
k_fin_length:    db `length`,0
k_cmpl_2:        db `"}],"usage":{"prompt_tokens":`,0
k_cmpl_3:        db `,"completion_tokens":`,0
k_cmpl_4:        db `,"total_tokens":`,0
k_cmpl_5:        db `}}`,0
