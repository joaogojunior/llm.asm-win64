@echo off
set NASM="C:\win apps\dev utils\NASM\nasm.exe"
set PATH=C:\win apps\dev utils\w64devkit\bin;%PATH%
set LD="C:\win apps\dev utils\w64devkit\bin\ld.exe"
set W64_LIB="C:\win apps\dev utils\w64devkit\x86_64-w64-mingw32\lib"

mkdir build_sse2 2>nul

echo Compilando llm_core.dll (SSE2 + Q4_0 para Core 2 Duo)...
%NASM% -f win64 -DSSE2=1 -DFAST_Q8=1 -I shared/ shared/math.asm -o build_sse2/math.obj
%NASM% -f win64 -DSSE2=1 -DFAST_Q8=1 -I shared/ shared/matmul_sse2.asm -o build_sse2/matmul.obj
%NASM% -f win64 -DSSE2=1 -DFAST_Q8=1 -I shared/ shared/matmul_q4_sse2.asm -o build_sse2/matmul_q4_sse2.obj
%NASM% -f win64 -DSSE2=1 -DFAST_Q8=1 -I shared/ shared/pretok.asm -o build_sse2/pretok.obj
%NASM% -f win64 -DSSE2=1 -DFAST_Q8=1 -I shared/ shared/tokenizer.asm -o build_sse2/tokenizer.obj
%NASM% -f win64 -DSSE2=1 -DFAST_Q8=1 -I shared/ shared/transformer.asm -o build_sse2/transformer.obj
%NASM% -f win64 -DSSE2=1 -DFAST_Q8=1 -I shared/ shared/syscalls_win64.asm -o build_sse2/syscalls_win64.obj
%NASM% -f win64 -DSSE2=1 -DFAST_Q8=1 -I shared/ shared/threads_win64.asm -o build_sse2/threads_win64.obj
%NASM% -f win64 -DSSE2=1 -DFAST_Q8=1 -I shared/ shared/dll_exports_win64.asm -o build_sse2/dll_exports_win64.obj

%LD% --shared -e DllMain -s -L %W64_LIB% ^
  build_sse2/dll_exports_win64.obj ^
  build_sse2/transformer.obj ^
  build_sse2/tokenizer.obj ^
  build_sse2/pretok.obj ^
  build_sse2/matmul.obj ^
  build_sse2/matmul_q4_sse2.obj ^
  build_sse2/math.obj ^
  build_sse2/syscalls_win64.obj ^
  build_sse2/threads_win64.obj ^
  -lkernel32 -lsynchronization ^
  -o build_sse2/llm_core.dll

echo Compilando udp_worker.exe (SSE2 puro)...
gcc -O3 -msse2 -mno-avx -mno-avx2 -mno-fma remote/udp_worker.c -lws2_32 -lsynchronization -o build_sse2/udp_worker.exe

