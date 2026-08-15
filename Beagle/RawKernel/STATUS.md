RAW-PTX WORKING STATUS (branch perf/rawptx) - honest, session-accurate.

WORKING & VERIFIED:
1. Engine BEAGLE_DUMP hook: dumps a real generation (1M organisms x 512 experiments):
   starts/ops/vals/inputs/correct/engine-rewards -> /tmp/beagle_dump/gen.bin. Verified.
2. Raw driver pipeline (RawPTXDev harness, Run project):
   CudaAPI.CurrentAPI.LoadModule(rawPTX string) -> GetModuleFunction('beagle_raw')
   -> AllocateMemory/MemcpyAsync/LaunchKernel/readback. Verified end-to-end with stage0.ptx:
   rewards came back [0,1,2] = block ids (correct launch+params+readback).
3. stage1.ptx: the real interpreter (script staging in shared, shared stack stride 33,
   LOAD/CONST/ADD/MUL/DUP/SQRT/SIN handlers, std-fit accumulate, warp+block reduce, M3 flag) -
   translation complete; blocked on ONE ptxas addressing quirk below.

BLOCKER (single line): `cvta.to.shared.u32 %r12, smem;` -> ptxas: "Argument 1 of instruction
'cvta.to': must be register" - even with static `.shared .align 4 .b8 smem[12288];` (probe with a
minimal kernel compiled fine for cvta.to.shared on STATIC smem; the quirk appears in the fuller
kernel: likely 64-bit vs 32-bit base or instruction-order interaction). Workaround candidates:
  (a) cvta.to.shared.u64 base + 64-bit pointer math (mul.wide.u32/ add.s64) with
      single-register [%rd] addressing (reg+reg offsets rejected by this ptxas);
  (b) address static smem symbolically in offsets (mixed results);
  (c) use dynamic shared (.extern) with proper cuLaunchKernel sharedMemSize.
Also observed (this CUDA13 ptxas): immediate operands REJECTED for mul/shl/and/xor (use
mul.lo.u32 regs, add-doubling for shifts, and.b32/xor.b32 with registers) - all already worked
around in stage1.

NEXT (one focused session, with a plain ptxas available):
1) settle the cvta base (candidates above, 20-40 min)
2) correct any op-math mismatches vs CodeMachine.cs
3) validate stage1 vs stage0-harness CPU reference (LoadModule already prints ptxas errors with
   line numbers, so this loop is fast)
4) complete the remaining ops (Div,Del,Sign,Cbrt,Sub,Swap,Paste,Square,Cube,Ln,Cos,Tan,Arcsin,
   Arccos,Arctan,Tanh,Exp,Pow,Copy) + corr branch + halfDone -> full kernel
5) validate on real dumps (std+corr) with tolerance; benchmark cells/s vs ILGPU kernel.
