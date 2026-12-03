@echo off
set NASM="C:\win apps\dev utils\NASM\nasm.exe"
set LD="C:\win apps\dev utils\w64devkit\bin\ld.exe"

mkdir build_win64 2>nul

%NASM% -f win64 -DFAST_Q8=1 -I shared/ shared/math.asm -o build_win64/math.obj
%NASM% -f win64 -DFAST_Q8=1 -I shared/ shared/matmul.asm -o build_win64/matmul.obj
%NASM% -f win64 -DFAST_Q8=1 -I shared/ shared/tokenizer.asm -o build_win64/tokenizer.obj
%NASM% -f win64 -DFAST_Q8=1 -I shared/ shared/transformer.asm -o build_win64/transformer.obj
%NASM% -f win64 -DFAST_Q8=1 -I shared/ shared/syscalls_win64.asm -o build_win64/syscalls_win64.obj
%NASM% -f win64 -DFAST_Q8=1 -I shared/ shared/threads_win64.asm -o build_win64/threads_win64.obj
%NASM% -f win64 -DFAST_Q8=1 -I shared/ 01-qwen3-inference/main.asm -o build_win64/main.obj
%NASM% -f win64 -DFAST_Q8=1 -I shared/ 01-qwen3-inference/test_math.asm -o build_win64/test_math.obj

set W64_LIB="C:\win apps\dev utils\w64devkit\x86_64-w64-mingw32\lib"

%LD% -e _start -s --gc-sections -L %W64_LIB% ^
  build_win64/main.obj ^
  build_win64/transformer.obj ^
  build_win64/tokenizer.obj ^
  build_win64/matmul.obj ^
  build_win64/math.obj ^
  build_win64/syscalls_win64.obj ^
  build_win64/threads_win64.obj ^
  -lkernel32 -lsynchronization ^
  -o build_win64/asm-llm.exe

%LD% -e _start -s --gc-sections -L %W64_LIB% ^
  build_win64/test_math.obj ^
  build_win64/matmul.obj ^
  build_win64/math.obj ^
  build_win64/syscalls_win64.obj ^
  -lkernel32 ^
  -o build_win64/test_math.exe

