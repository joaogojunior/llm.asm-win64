O repositório llm.asm traz uma versão portada nativamente para Windows x64 utilizando puro Assembly x86-64 AVX2, sem dependências de libc, CUDA ou frameworks pesados. Ele compila uma DLL independente (llm_core.dll) e oferece servidores HTTP compatíveis com a API da OpenAI para rodar modelos Qwen3 locais (0.6B, 1.7B, 4B) em CPUs comuns.

Resumo dos Recursos

• Windows x64 Nativo: Alocação de memória e threads integradas diretamente à API do Windows (VirtualAlloc, CreateThread, WaitOnAddress) e kernels AVX2 otimizados para ganhos de performance.
• Eficiência e Decodificação: Suporta KV-Cache por prefixo, speculative decoding (N-Gram + Batch) e arquitetura dual-agent em servidores locais.

Comandos Rápidos

1. Compilar a DLL:bat
build_dll.bat
copy /Y build_win64\llm_core.dll build_win64\llm_core_draft.dll
Use o código com cuidado.
2. Exportar modelos Qwen3 para .asmbin:bat
python exportar_quantizacoes.py
Use o código com cuidado.
3. Rodar os servidores HTTP (8080 e 8081):bat
iniciar_servidores.bat
Use o código com cuidado.
