# Pure x86-64 NASM + Hand-Assembled Ampere SM86 SASS Q4_K / Q6_K Kernel Suite
# Zero libcuda.so. Zero libc. Zero nvcc. Zero ptxas. Built ONLY with nasm + ld.

NASM      := nasm
LD        := ld
PARENT    := ..
SHARED    := ../../../../../shared
BUILD     := build
NASMFLAGS := -Werror -f elf64 -I. -I$(PARENT) -I$(SHARED)
LDFLAGS   := -static -nostdlib --gc-sections -s -z noexecstack

OBJS := \
	$(BUILD)/nvrm.o \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(BUILD)/kernels_q4k_sm86.o \
	$(BUILD)/test_q4k_bench.o

.PHONY: all clean verify-disasm

all: $(BUILD)/test_q4k_bench

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/nvrm.o: $(PARENT)/nvrm.asm $(PARENT)/nvrm_consts.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/syscalls.o: $(SHARED)/syscalls.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/math.o: $(SHARED)/math.asm $(SHARED)/isa.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/kernels_q4k_sm86.o: kernels_q4k_sm86.asm kernels_q4k_prefill_sm86.asm kernels_q4k_imma_sm86.inc sass_q4k_ext.inc $(PARENT)/sass_sm86.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/test_q4k_bench.o: test_q4k_bench.asm $(PARENT)/nvrm_consts.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/test_q4k_bench: $(OBJS)
	$(LD) $(LDFLAGS) -o $@ $(OBJS)
	ls -lh $@

# Optional offline verification against NVIDIA nvdisasm -b SM86 (not used at build/runtime)
verify-disasm: $(BUILD)/kernels_q4k_sm86.o
	objcopy -O binary -j .rodata $(BUILD)/kernels_q4k_sm86.o $(BUILD)/kernels_q4k_sm86.bin
	nvdisasm -b SM86 $(BUILD)/kernels_q4k_sm86.bin > $(BUILD)/kernels_q4k_sm86.dis
	@echo "[OK] nvdisasm -b SM86 passed with 0 errors ($$(stat -c%s $(BUILD)/kernels_q4k_sm86.bin) bytes)"

clean:
	rm -rf $(BUILD)
