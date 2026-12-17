@echo off
set PATH=C:\win apps\dev utils\w64devkit\bin;%PATH%

mkdir build_win64 2>nul

echo Compilando net_proxy.dll (Mestre)...
gcc -O3 -march=native -shared remote/net_proxy.c -lws2_32 -o build_win64/net_proxy.dll

echo Compilando udp_worker.exe (Remoto)...
gcc -O3 -march=native remote/udp_worker.c -lsynchronization -lws2_32 -o build_win64/udp_worker.exe

echo Concluido!

copy /Y build_win64\net_proxy.dll .
