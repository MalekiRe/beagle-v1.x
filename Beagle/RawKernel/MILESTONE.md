
RAW-PTX MILESTONE (branch perf/rawptx):
- RawPTXDev harness (driver LoadModule/LaunchKernel/readback) verified.
- stage1.ptx: hand-written raw-PTX interpreter (shared-staged script, stride-33 shared stack,
  LOAD/CONST/ADD/SUB/MUL/DUP/SQRT/SIN ops, std-fit accumulate, per-lane partial store + unrolled
  block sum reduction) now spot-on: rewards match C# reference EXACTLY (0 diff) on random data.
  Kill-switches discovered with real ptxas (nvidia-cuda-nvcc-cu12 wheel): no immediates for
  mul/shl/and/xor; mul must be mul.lo; logic ops .b32; shared symbol address via 'mov.u32 d, sym'
  (not cvta); single-reg addresses; cvta must be first instr or use mov-from-symbol.
Next: full op set (Div/Sign/Swap/Cube/Cbrt/Ln/Cos/Tan/Arc*/Tanh/Exp/Pow/Copy/Paste) + correlation
fit + half-flag; validate on engine dumps; benchmark vs ILGPU kernel.
