# Communication and compute are one schedule, not two phases

> State: PARTIAL — the principle is stated from a server-side multi-GPU deployment and has no
> TileLang-kernel probe on this box yet; use it as a design constraint when a kernel is
> collective-adjacent, and confirm the win on the box before claiming a number.

> Applies to collective-adjacent kernels on the sm12X family (PCIe-only, no NVLink). It is a
> **scheduling principle**, not a TileLang API recipe: it does not teach a new `T.*` call, it
> changes how an existing kernel is laid out around a peer transfer.

## Purpose

A kernel that computes a tile and then participates in a collective (all-gather, all-reduce,
reduce-scatter) usually has two phases: fill the local contribution, then block on the collective.
On a PCIe-only box the collective half is latency/bandwidth-bound and the local half is
compute-bound, so running them back to back wastes whichever resource is idle. The principle is to
**overlap the peer transfer with local compute inside one kernel** instead of issuing them as a
compute pass followed by a host-level collective.

## Measured on

- TileLang version: `unknown` (no TileLang probe of this entry on this box yet)
- arch: `sm120` (RTX 6000D, PCIe-only, no NVLink)
- Certification: none — this is a **PARTIAL** principle carried from a multi-GPU serving
  deployment, not a `PROBE PASS`. The selection evidence for the collective backend itself lives in
  `sm120_pcie_collectives.md`; the bandwidth-bound decode picture lives in
  `decode_is_the_one_bandwidth_bound_case.md`.

## When needed (trigger)

- A profiler shows the kernel itself near its compute roof but wall time is dominated by gaps
  waiting on a peer transfer / collective.
- Message size picks a different collective backend (`sm120_pcie_collectives.md`, Finding 2), which
  means the default path is latency-bound and there is room to hide that latency behind compute.
- The workload is tensor-parallel or MoE, where every layer has a GEMM followed by a communication.

## Contract

```
provides:  local tile computed while the peer transfer for its neighbour is in flight
requires:  peer-visible storage for the outgoing tile; the receiving side can wait on a signal/barrier
resources: one in-flight peer transfer per stage; shared memory for the staged tile
sync:      a producer/consumer handoff (signal + wait) so compute on tile k overlaps the copy of tile k-1
```

This is a reading of the *principle*, not a measured build: the fields that depend on TileLang's
own lowering (how `T.Pipelined` stages the copy, whether the peer path is direct load/store, TMA,
or a copy engine) are `unknown` until a probe records them. Do not fill them with guesses.

## Minimal runnable example

```python
# Principle only -- there is no certified TileLang-API example for this entry yet.
# The shape a later probe should demonstrate:
#   1. compute the local contribution for tile k,
#   2. start the peer copy of tile k-1 (load/store, TMA, or copy engine),
#   3. wait on the peer signal / barrier for the incoming tile,
#   4. repeat so step 1 of one stage overlaps step 2 of the previous stage.
# Until the probe exists, read the real API surface in the TileLang docs, not here.
```

## What TileLang decides for you here (and what it does not)

- TileLang decides software-pipeline staging (`T.Pipelined(num_stages=)`) and the MMA path, so how
  much of the overlap the compiler already gets for free is `unknown` on this box.
- It does **not** decide whether the peer transfer is issued as a direct load/store, TMA, or a
  separate copy engine — that is a property of the distributed path, not of the tile language.

## Gotchas

- On a PCIe-only box the collective can dominate `sm120_pcie_collectives.md` notes: check the
  backend before blaming the kernel. Optimising the kernel while the collective path is the
  bottleneck tunes the wrong layer.
- Overlap only helps if the peer transfer and the local compute actually use different resources;
  if both saturate the same HBM/L2 port they serialise anyway.
- Do not turn this into "always overlap": a small message may be cheaper to just send than to
  pipeline, and the overlap machinery (signals, barriers) has its own cost.

## Sources

1. TileLang docs (`tilelang.com`, `tile-ai/tilelang`) for the pipeline and copy surface.
2. This tree: `sm120_pcie_collectives.md` (backend selection), `decode_is_the_one_bandwidth_bound_case.md`
   (bandwidth-bound decode), `software_pipeline_stage_budget.md` (staging budget).
3. Public principle statement from `tile-ai/tilescale`'s distributed-kernel design: communication and
   compute scheduled together rather than a compute pass followed by a host collective.
