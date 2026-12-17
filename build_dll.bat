@echo off
set NASM="C:\win apps\dev utils\NASM\nasm.exe"
set LD="C:\win apps\dev utils\w64devkit\bin\ld.exe"
set W64_LIB="C:\win apps\dev utils\w64devkit\x86_64-w64-mingw32\lib"

mkdir build_win64 2>nul

%NASM% -f win64 -DFAST_Q8=1 -DPREFILL_BATCHED=1 -I shared/ shared/math.asm -o build_win64/math.obj
%NASM% -f win64 -DFAST_Q8=1 -DPREFILL_BATCHED=1 -I shared/ shared/matmul.asm -o build_win64/matmul.obj
%NASM% -f win64 -DFAST_Q8=1 -DPREFILL_BATCHED=1 -I shared/ shared/pretok.asm -o build_win64/pretok.obj
%NASM% -f win64 -DFAST_Q8=1 -DPREFILL_BATCHED=1 -I shared/ shared/tokenizer.asm -o build_win64/tokenizer.obj
%NASM% -f win64 -DFAST_Q8=1 -DPREFILL_BATCHED=1 -I shared/ shared/transformer.asm -o build_win64/transformer.obj
%NASM% -f win64 -DFAST_Q8=1 -DPREFILL_BATCHED=1 -I shared/ shared/syscalls_win64.asm -o build_win64/syscalls_win64.obj
%NASM% -f win64 -DFAST_Q8=1 -DPREFILL_BATCHED=1 -I shared/ shared/threads_win64.asm -o build_win64/threads_win64.obj
%NASM% -f win64 -DFAST_Q8=1 -DPREFILL_BATCHED=1 -I shared/ shared/dll_exports_win64.asm -o build_win64/dll_exports_win64.obj
%NASM% -f win64 -DFAST_Q8=1 -DPREFILL_BATCHED=1 -I shared/ shared/matmul_win64_2row.asm -o build_win64/matmul_win64_2row.obj

%LD% --shared -e DllMain -s -L %W64_LIB% ^
  build_win64/dll_exports_win64.obj ^
  build_win64/transformer.obj ^
  build_win64/tokenizer.obj ^
  build_win64/pretok.obj ^
  build_win64/matmul.obj ^
  build_win64/math.obj ^
  build_win64/syscalls_win64.obj ^
  build_win64/threads_win64.obj ^
  build_win64/matmul_win64_2row.obj ^
  -lkernel32 -lsynchronization ^
  -o build_win64/llm_core.dll

copy /Y build_win64\llm_core.dll .\llm_core_draft.dll
copy /Y build_win64\llm_core.dll .