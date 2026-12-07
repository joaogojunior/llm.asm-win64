@echo off
cd /d "%~dp0"
start "ASM Agente Executor (8081)" cmd /k "python server_agente_standalone.py --port 8081"
timeout /t 2 /nobreak >nul
start "ASM Orquestrador OpenAI (8080)" cmd /k "python server_openai_http.py"
timeout /t 2 /nobreak >nul