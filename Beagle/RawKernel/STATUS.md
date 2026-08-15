STATUS: raw-PTX interpreter WIP (hand-written).
- part1.ptx : prologue + shared staging + dispatch + all 26 op handlers (draft, unverified).
- part2.ptx : per-experiment accumulation (std + corr) and reduction start (draft, unverified).
- Engine BEAGLE_DUMP hook and ILGPU driver-API path (CudaAPI.LoadModule/GetModuleFunction/
  LaunchKernel) are real and verified as APIs; the dump was verified (1M x 512 gen.bin).

Honest assessment (see RESULTS.md / agent notes): finishing the interpreter to bit-correct status is a
multi-hour careful pass; the microbenchmark that would prove the upside (raw per-op cost vs current
ILGPU ~9-11M cells/s) was started but not completed in this session. Not production-ready.
