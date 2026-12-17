@echo off
cd /d "%~dp0"
start "ASM Agente Executor (8081)" cmd /k "python server_agente_standalone.py --port 8081"
timeout /t 2 /nobreak >nul
start "ASM Orquestrador OpenAI (8080)" cmd /k "python server_openai_http.py --model 1.7b-q8 --mode standalone"
REM start "ASM Orquestrador OpenAI (8080)" cmd /k "python server_openai_http.py --model 1.7b-q8 --mode megatron --remote-pct 95 --dtype delta-q4 --worker 192.168.1.8 --mtu 1500"
timeout /t 2 /nobreak >nul