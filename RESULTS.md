# Beagle births/deaths benchmark — optimization log
Machine: linux, 24 CPUs, NVIDIA GeForce RTX 3080 (10 GB), .NET 10, ILGPU 1.5.3
Harness: QuickBenchmark MLSetup — fixed 1,000,000-organism colony, 512 experiments/generation,
stead-state metrics over gens 2..N. Medians of 3-4 runs per config (stochastic workload, no fixed RNG seed).

Metrics:
- births/s, deaths/s — offspring/deaths throughput (colony-size dependent)
- genAvg, genAccelAvg — mean seconds per generation (wall), mean accelerator seconds per generation
- cells/accelSec — organisms scored per second of GPU time (Σ colony / Σ accel time)
- cells/cpuSec — organisms scored per second of non-GPU time (CPU-side cost per scored cell)

## Final (4 reps x 20 gens)
| metric | baseline | HEAD (A,B,D,E,F,G) | delta |
|---|---|---|---|
| std births/s | 1,266,776 | 1,412,400 | +11.5% |
| std deaths/s | 1,264,769 | 1,427,858 | +12.9% |
| std genAvg | 0.7955s | 0.693s | -12.9% |
| std accelAvg | 0.6245s | 0.5805s | -7.0% |
| std cells/accelSec | 1,610,161 | 1,704,025 | +5.8% |
| std cells/cpuSec | 5,882,239 | 8,923,717 | +51.7% |
| corr births/s | 556,255 | 1,533,618 | +175.7% |
| corr deaths/s | 552,297 | 1,547,220 | +180.2% |
| corr genAvg | 2.3035s | 0.788s | -65.7% |
| corr accelAvg | 2.072s | 0.659s | -68.2% |
| corr cells/accelSec | 612,071 | 1,861,688 | 3.0x |
| corr cells/cpuSec | 5,459,381 | 9,161,812 | +67.8% |

## Patch-by-patch measurements (3 reps x 12 gens unless noted)

| patch | std genAvg (before -> after) | notes |
|---|---|---|
| A persistent streams/buffers/sync | 0.741 -> 0.655 (1 run) / 0.729 (4x20) | small consistent GPU gain |
| B std block reduction | neutral (+-3% noise; exact-score tests added) | identical scores by exact-input test; kept |
| C grid-stride + tunable group size | 0.68 -> 0.92-1.17 | REGRESSION on this workload (one-shot 512-thread block wins) -> REVERTED |
| D correlation reductions | corr genAvg 2.08 -> 0.68-0.79 | corr slightly faster than std now; +3x cells/accelSec |
| E two-phase reproduction (no Interlocked) | births/s +4-5% | removes shared per-child atomics |
| F precomputed valid-opcode table | genAvg -4..-7% | small consistent CPU win |
| G thread-local dead pools | births/s +11%, genAvg 0.715->0.602; cells/cpuSec 6.3M->9.6M | biggest CPU win |

Correctness: BeagleLib.Test kernel-equivalence suite (GPU vs CPU exact on power-of-2 inputs; tolerance on random inputs)
passes for std at block 512 and for correlation. Pre-existing failure: CodeMachineTests.TestTan (float expectation
off by 2 ulp) fails identically on pristine upstream.

git history: f665676 baseline harness -> f74fbee A -> 7d141ac B -> e73c9c2 C ([reverted] 22639b7) -> a88b7cd D
-> 9c38388 E -> 636aed2 F -> 63cbadd G (HEAD)


## Phase 2 (branch perf/hard-optimizations) - "go even harder"

Profile of 1M-colony correlation generation before/after phase 1: GPU kernel ~69% of gen time,
births/deaths loop ~24% - so the target was per-thread kernel state and reduction structure.

| change | what | measured result (corr, median 3-4 runs) |
|---|---|---|
| H2 | correlation single-pass covariance identity (n, sum x, sum y, sum xx, sum xy, sum yy), one reduction round, float accumulators | neutral (fewer barriers, same speed) |
| H3 | compact clipboard: float values[] + int indices[] + uint occupancy mask, same first-slot semantics | **big**: corr +22% births/s, gen -15%; (ClipboardItem[32] ~384-512B/thread -> ~260B) |
| H5 | RemoveRedundantCommands localized backtrack (was rescan-from-zero after every rewrite) | small CPU win |
| H6 | Insert/RemoveAt via overlapping Span.CopyTo (was element-by-element loops) | small CPU win |
| I | opt-in fast approximate transcendentals (BEAGLE_FAST_MATH=1; poly sin/cos/exp/ln/tanh/pow) | neutral on QuickBenchmark (ILGPU already lowers math ops well) - kept as default-off option |

Safety note: the naive "direct-map" clipboard (values[idx] += mask) from the original suggestion list is NOT
semantics-safe here: Paste indices are maxCopyIdx+1 and routinely exceed the 32-slot clipboard, so index-keyed
storage would break valid genomes. H3 keeps identical first-unused-slot/matching-index semantics.

### Final vs pristine baseline (same harness, 4 reps x 20 generations)

| metric | baseline | phase-1 | phase-2 HEAD | vs baseline |
|---|---|---|---|---|
| std births/s | 1,266,776 | 1,412,400 | 1,834,217 | +44.8% |
| std generation time | 0.795 s | 0.693 s | 0.560 s | -29.6% |
| std GPU cells/s | 1.61M | 1.70M | 2.32M | +44% |
| corr births/s | 556,255 | 1,533,618 | 1,989,146 | +257.6% |
| corr deaths/s | 552,297 | 1,547,220 | 1,992,523 | +260.8% |
| corr generation time | 2.30 s | 0.79 s | 0.66 s | -71.5% |
| corr GPU accel time | 2.07 s | 0.66 s | 0.52 s | -74.8% |
| corr GPU cells/s | 0.61M | 1.86M | 2.52M | 4.1x |
| corr CPU cells/s | 5.46M | 9.16M | 9.53M | +74.6% |

Current cost split (corr, 1M colony): ~80% GPU kernel, ~20% CPU (births/mutation/updates).


## Phase 3 (branch perf/max-optimizations) - PTX-driven
Dumped the compiled PTX to find the real walls:
- barriers: 24 (reductions) -> tried single-barrier warp+staging reduce (J3): NEUTRAL, reverted (not the wall).
- math: ILGPU already lowers Sin/Cos/Exp/Log to sin.approx/cos.approx/ex2/lg2 - confirms fast-math opt-in is moot here.
- global memory: every thread re-fetches the same (block-uniform) script -> staged the script into shared memory once per
  block (J1): corr gen -5%, std gen -2%, kept.

### Phase-3 final (4 reps x 20 gens)
| metric | baseline | PR main (phase1) | phase2 branch | perf/max (now) |
|---|---|---|---|---|
| std births/s | 1,266,776 | 1,412,400 | 1,834,217 | 1,873,189 |
| std generation | 0.795 s | 0.693 s | 0.560 s | 0.528 s |
| corr births/s | 556,255 | 1,533,618 | 1,989,146 | 2,051,179 |
| corr generation | 2.30 s | 0.79 s | 0.66 s | 0.62 s |
| corr GPU accel | 2.07 s | 0.66 s | 0.52 s | 0.495 s |

Remaining structural cost at 1M colony: ~79% GPU kernel (CodeMachine local-memory stack + dispatch, inherent to the
32-deep fixed stack), ~21% CPU. Headroom ideas not yet implemented: per-batch double-buffered pipelining (matters at
5M+ colonies with multiple batches), stack-in-registers via unrolled dispatch, parallel top-K update (last ~4%).


## Phase 4 (perf/optimize-harder) - pipelining + RNG
- K1: double-buffered host staging + device buffers; all batches queued in-order, ONE stream.Synchronize
  before readback (was per-batch sync). Wins hide CPU assembly behind GPU execution when >1 batch exists.
  Measured: 1M colony -2% gen, 5M colony -2% gen (batch count is still 1 for these sizes; helps mostly
  at very large colonies / long scripts).
- K2: per-thread xoshiro256** replacing System.Random (405 NextSingle sites in the mutation path): neutral
  on total time (CPU is memory-bound), kept as a strict cost-per-draw improvement.
- Added BenchColony=N knob to the harness for multi-size testing.

### Phase-4 final (4 reps x 20 gens, 1M colony)
| metric | baseline | PR main | max-opt (prev) | optimize-harder (now) |
|---|---|---|---|---|
| corr births/s | 556,255 | 1,533,618 | 2,051,179 | 1,964,035 |
| corr generation | 2.30 s | 0.79 s | 0.62 s | 0.63 s |
| std births/s | 1,266,776 | 1,412,400 | 1,873,189 | 1,825,656 |
| std generation | 0.795 s | 0.693 s | 0.53 s | 0.51 s |


## Phase 5 (perf/optimize-harder v2) - K3 kernel decomposition: THE breakthrough
Restructured the scoring kernel: one block = one organism, threads stride over experiments in steps of
Group.DimX, and - crucially - a SINGLE CodeMachine instance per thread REUSED across its experiments
(VM arrays allocated once via InitArrays, only pointers/masks reset per call). Earlier grid-stride
attempts re-allocated the VM arrays per experiment, which is why they regressed. Also: block size is now
fully decoupled from ExperimentsPerGeneration for BOTH fit modes, with small blocks (64) winning
handily: 16 experiments/thread amortize the VM state and the reductions become tiny.

Measured (1M colony, 4 reps x 20 gens, default group=64):

| metric | baseline | PR main | pre-K3 (phase4) | K3 now |
|---|---|---|---|---|
| corr births/s | 556,255 | 1,533,618 | 1,964,035 | 4,866,999 |
| corr generation | 2.30 s | 0.79 s | 0.63 s | 0.267 s |
| corr GPU accel | 2.07 s | 0.66 s | 0.50 s | 0.134 s |
| corr GPU cells/s | 0.61M | 1.86M | 2.42M | 9.52M |
| std births/s | 1,266,776 | 1,412,400 | 1,825,656 | 3,807,827 |
| std generation | 0.795 s | 0.693 s | 0.51 s | 0.249 s |
| std GPU cells/s | 1.61M | 1.70M | 2.28M | 6.81M |

vs pristine baseline: corr = 8.75x births/s, 8.6x faster generations; std = 3.0x births/s, 3.2x faster.
vs the current PR: corr = 3.2x births/s; std = 2.7x.

10-minute corr projection (linear steady-state): ~2.92 billion births vs 333.8M baseline (+2.59B);
vs PR (0.92B) +2.0B.


## Phase 6 (perf/optimize-harder v3) - CPU-side wins
- L1: bulk Span.CopyTo for child command copy (was element loop).
- L2: parallel chunked top-K "update most accurate" + shortest-satisfactory with same comparator,
  folded in worker order (deterministic equivalent); post-merge bookkeeping preserved.
Measured (1M, 4x20, default block 64):
  corr: gen 0.267 -> 0.2495 s, births/s 4.87M -> 5.28M
  std:  gen 0.240 -> 0.218 s,  births/s 3.78M -> 4.08M


## Phase 6b - L3/L4 notes
- L3: fused the score/tax assignment into the parallel top-K sweep (one fewer full population pass) - neutral-ish, kept.
- L4 (attempted): running stack depth in MutateOnce to eliminate per-mutation GetStackAt O(n) rescans. DEBUG validation
  caught that the depth invariant breaks for REPLACE-mode mutations (depth at the next command advances by the
  replacing command's effect, not the old one). Reverted - GetStackAt restored. This is the remaining safe, quantified
  CPU win (~2-4% total) if someone wants to redo it carefully with per-branch depth bookkeeping.

FINAL state of perf/optimize-harder (1M colony, 4 reps x 20 gens, block=64):
  corr births/s = 5,282,350  (baseline 556,255 => 9.5x; PR main 1,533,618 => 3.4x)
  corr gen      = 0.25 s     (baseline 2.30 s => 9.2x)
  std  births/s = 4,081,546  (baseline 1,266,776 => 3.2x)
  std  gen      = 0.22 s      (baseline 0.80 s => 3.6x)
  10-min corr projection: ~3.17B births vs 0.33B baseline.
  GPU cells/s now ~9.5-11.8M; CPU/GPU roughly 50/50.


## Phase 7 (perf/software-pipeline) - pipeline experiment (heavy hitter attempt #2)
Goal: hide the CPU death/birth phase (~50% of gen time) under GPU scoring via split-generation overlap.
- v1: Task.Run per half (2 chunks): corr gen 0.232 vs 0.251 serial (-8%); 4 chunks: regression (per-chunk
  launch overhead); GPU accel inflated 0.111 -> 0.132-0.134 (extra launch+sync round trip per half).
- v2 (this commit): dedicated PERSISTENT worker thread (event handoff, zero per-gen scheduling, black-loop)
  for the births half so the main thread submits the second GPU half immediately - removes Task.Run/threadpool
  contention: accel back to serial levels, but the overlap benefit remains marginal (~0-8%) because the extra
  GPU round-trip (2 launches/2 syncs/2 input copies vs 1) costs about as much as the CPU time hidden on this
  machine.
Verdict: kept as BEAGLE_PIPELINE=1 opt-in experiment, default OFF. Not a reliable win on RTX 3080 + 24 core.

Final stable numbers on this branch (default path, 4 reps x 20 gens):
  corr births/s = 5,348,829 (baseline 556,255 => 9.6x; PR main 1,533,618 => 3.5x)
  corr gen      = 0.241 s   (baseline 2.30 s => 9.5x)
  std  births/s = 4,304,708 (baseline 1,266,776 => 3.4x)
  std  gen      = 0.225 s   (baseline 0.795 s => 3.5x)


## Phase 8 (perf/software-pipeline v2) - M3: THE single-kernel-launch pipeline
Implemented the single-launch experiment: ONE kernel covers the whole colony; first-half blocks atomically
increment a device counter after writing their reward (MemoryScope device release; host polls via a side
stream + 4-byte CopyToCPU/SpinYIELD loop); the host reads the first half's rewards WHILE the kernel is still
rating the second half and runs half-0 births on the dedicated persistent worker thread. Single-batch
assumption with graceful fallback to the two-round path. Also fixed a latent crash: correlation
linear-regression with <2 valid output samples now keeps identity scale/offset.

Measured (1M, 3 reps x 20 gens, BEAGLE_PIPELINE=2 vs default):
| metric | baseline | PR main | stable path | M3 single-launch |
|---|---|---|---|---|
| corr births/s | 556,255 | 1,533,618 | 5,653,564 | 6,075,315 (10.9x) |
| corr gen | 2.30 s | 0.79 s | 0.230 s | 0.225 s (10.2x) |
| std births/s | 1,266,776 | 1,412,400 | 4,511,808 | 4,975,762 (3.9x) |
| std gen | 0.795 s | 0.693 s | 0.202 s | 0.186 s (4.3x) |

10-min corr projection (linear): ~3.65B births vs 0.33B baseline (~11x).
M3 note: accelAvg inflates because the generationAcceleratorWatch now also covers the host poll wait;
the true gen time is genAvg. Poll adds ~10-20ms/gen? (measured accel 0.135->0.162 at corr).


## Phase 9 (perf/specialized-vm)
(non-raw attempts per the "maximize" discussion)
1. Per-script specialized kernels (ILGPU KernelSpecialization): REJECTED before coding - evolved genomes are
   effectively unique per organism (confirmed by inspection), so script batching/specialization has no win.
2. SHARED-MEMORY VM STACK (N1): for small blocks (<=64), the interpreter stack lives in per-block shared
   memory with stride 33 (uniform StackPointer across lanes => 32-way bank conflict with stride 32; 33
   makes lanes hit distinct banks). Clipboard stays per-thread local. Larger blocks fall back to local.
   All kernel-equivalence tests pass (including block 64 = shared path, larger = local path).
Measured (3 reps x 20 gens, M3 single-launch default ON both sides):
   corr: N0 5,829,318 bps / 0.216 s -> N1 6,065,306 bps (+4.1%) / 0.209 s
   std : N0 4,590,300 bps / 0.203 s -> N1 4,791,501 bps (+4.4%) / 0.206 s
   GPU cells/s neutral; win comes from removing per-thread local-memory stack traffic.

Current state on this branch: corr ~11.4x births/s vs baseline; ~11x generations.
