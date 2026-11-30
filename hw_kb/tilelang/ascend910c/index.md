# Ascend 910C (Ascend NPU / Da Vinci) interface index — TileLang mode

The ascend910c tree of the TileLang mode (a Python `kernel_tl.py` student). Demand-driven: a recipe
is written when the student gets stuck on that interface, following `../TEMPLATE.md` (examples are
TileLang, not `cute.*`), and is marked ✅ on **only** one of the two kinds of evidence the other
trees accept:

- **a device probe returning `PROBE PASS`** — the default kind (timed with `msprof`, the Ascend
  profiler, not CUDA events);
- **a shipped KEEP whose own `msprof` census shows the contract axis moved** — for knobs that are
  numerically invisible.

This file is not a plan; it is the ledger of what has already been earned. **Every row is empty on
purpose — this tree was opened for the Ascend backend and no probe has run on an NPU yet.** A
TileLang entry may not be produced by translating a CUDA (`cute.*` / `sm*`) entry: the Ascend engine
is a different machine (Cube / Vector / Scalar units over an on-chip UB + L1/L0 hierarchy, lowered
by TileLang's `tilelang.ascend.*` backend to Ascend C / the Bisheng compiler), and instruction
families that exist on one do not exist on the other.

**Not finding something here does not mean it cannot be done** — for interface details, TileLang's
own `examples/`, the `tilelang.ascend.language` API reference, and your own probes are
authoritative; what you win on a probe gets written in here in the finish round.

> **Target form.** An Ascend task names `arch = "ascend910c"` (not `smNN`). The compile target is
> TileLang's Ascend backend (`tilelang.ascend.target`); there is **no CUDA `-arch=` spelling** for
> this token, and `arch.sm_code` refuses it on purpose. Keep the language `tilelang`.

## What this arch is, and how it differs from the CUDA engines

Ascend 910C is a Da Vinci-class NPU: compute runs on **Cube** (matrix), **Vector** (elementwise /
special functions) and **Scalar** units over an on-chip **Unified Buffer (UB)** plus a multi-level
L1/L0 memory hierarchy — not the SM/register-file/TMEM model of the CUDA trees. Consequently:

- **No `wgmma` / `tcgen05` / TMEM / `cp.async` / TMA / CTA-cluster / `mbarrier`** — none of those
  CUDA families apply. A kernel written against them will not lower here. The CUDA instruction
  gate (`arch.unsupported`) returns `[]` for an Ascend token exactly because none of it is
  meaningful on an NPU; do not port a CUDA stage by translating its memory movement.
- **GEMM lowers through `tilelang.ascend.op.gemm.gemm_mad`** (and `gemm_mad_blockscaled` for
  block-scaled formats) onto the Cube unit — `T.gemm` selects this on the Ascend target; do not
  force a CUDA MMA spelling.
- **Data movement is DMA into the on-chip buffers** (`tilelang.ascend.language.dma`,
  `copy_op`), orchestrated by the pipeline (`tilelang.ascend.pipeline`) — the analogue of a
  CUDA global→shared copy, but a different engine with its own scheduling.
- **Elementwise / vector math** goes through `tilelang.ascend.language.simd` / `math` /
  `reduce_op`; **schedule hints** (`schedule_hint`, `tile_schedule`, `transform.z3_scheduler`)
  drive the pipeline placement; `vmi`/`mode` carry backend-specific modes.
- **Profiling is `msprof`** (`tilelang.profiler.msprof`), not Nsight Compute — a reading's
  `## Measured on` block records the CANN / torch_npu / Bisheng versions instead of a CUDA
  toolkit + TileLang version pairing.

## Recipes (skeletons — mechanism documented, readings not taken)

A row here is **not** a certified recipe. These files exist so the interface a student needs is
written down with the pitfalls mapped; each carries `[to be measured]` where the evidence goes. A
row becomes certified only when its `## Measured on` block holds a `PROBE PASS` (msprof-timed) job
or a moved census axis, and records the CANN / torch_npu / Bisheng versions and `arch = "ascend910c"`.

| Interface | Entry | Evidence |
|---|---|---|
| `T.gemm` → Cube `gemm_mad` (and `gemm_mad_blockscaled`); tile shape vs UB/L0 capacity | `cube_gemm_tile_and_ub_budget.md` | `[to be measured]` |
| DMA into UB/L1 (`tilelang.ascend.language.dma` / `copy_op`) and pipeline placement (`ascend.pipeline`) | `dma_copy_and_pipeline.md` | `[to be measured]` |
| Vector/SIMD + reductions (`language.simd` / `reduce_op`) for elementwise and norm/RoPE-style ops | `vector_simd_and_reduce.md` | `[to be measured]` |
| Writing a device probe: one rung per process, `msprof`-timed, verdicts to a file | `device_probe_ladder.md` | `[to be measured]` |

## Symptoms that will demand a recipe (no entry yet — probe it, then write it)

| What you see / what you are about to do | The reading that turns it into an entry |
|---|---|
| **`T.gemm` fails to lower, or the emitted code names a CUDA instruction** | The Ascend target uses `gemm_mad`, not CUDA MMA; confirm the lowering picked the Cube path and record the CANN / Bisheng versions |
| **A UB / L1 buffer overflows at a tile size that was fine on a GPU** | Budget `tile bytes × stages` against the on-chip capacity the way the CUDA trees budget smem; the UB is a different size and granularity |
| **A copy that was async on a GPU is synchronous here** | Movement is DMA into on-chip buffers via `ascend.language.dma` + `ascend.pipeline`, not `cp.async`; prove the DMA/pipeline placement before adding stages |
| **Kernel hangs / never returns after launch** | One rung per process, each with its own seconds budget; a bare timed run only burns the whole clock |
| **A reading differs run to run under the same code** | Lock clocks where the NPU allows it and time with `msprof`; wall clock is not the device time |
| **A TileLang API refuses my spelling** (`T.copy` src/dst, `T.gemm` operand layout, a `schedule_hint`) | Read the refusal against the `tilelang.ascend.language` reference for the installed version, and record that version in the entry's `Measured on` block |
