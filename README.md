# NLopt-MMA-CCSA

A self-contained build of NLopt's MMA and CCSAQ optimizers with serializable,
process-portable checkpoint state. Strict subset of NLopt upstream — no
external dependency on a sibling NLopt checkout, no package manager.

## What's in the library

- **MMA** (method of moving asymptotes) — upstream `mma.c`, with a
  `checkpoint_state` parameter threaded through.
- **CCSAQ** (CCSA with quadratic approximations) — upstream
  `ccsa_quadratic.c`, same checkpoint treatment.
- **Dual subproblem solver** — NLopt's Luksan **PLIS** (bound-constrained
  limited-memory variable-metric L-BFGS), vendored under `src/luksan/`, plus
  its `mssubs.c` / `pssubs.c` dependencies. Reached via a narrow
  `nlopt_optimize_limited` shim in `src/nlopt_stub.c` that hard-dispatches
  `NLOPT_LD_LBFGS` to `luksan_plis`. Any other algorithm returns
  `NLOPT_INVALID_ARGS`.
- **Checkpoint** — `mma_state_*` API in `src/mma_state.c`: owned/deep clone,
  magic-stamped and versioned binary serialization, no process pointers in
  the serialized blob.

See `NOTICE` for the per-file provenance table and `LICENSE` for the MIT /
LGPL breakdown.

## Known limits of the checkpoint format

- **Same-machine, same-ABI only.** Serialization `memcpy`s a POD header with
  natural struct padding and writes the `double` workspace array in host
  byte order. Moving a checkpoint between architectures, compilers, or
  anything that changes struct layout is not supported.
- **Magic + version are checked** on deserialize, so a mismatched layout
  bounces rather than silently corrupting state — but the format intentionally
  does not try to be portable beyond the process-restart use case.

## Build

```bash
cmake -S . -B build
cmake --build build
```

Produces `build/libmmaccsa.dylib` (macOS) / `.so` (Linux). All sources are
local — no `find_package`, no sibling checkout required.

## Test

From the repo root:

```bash
julia test_mma.jl                  # in-process MMA + CCSAQ smoke test
julia test_process_checkpoint.jl   # save in one process, resume in another
julia test_parity.jl               # compare against full NLopt (see note below)
```

### Parity test dependency

`test_parity.jl` compares results against a separately built full NLopt
shared library. The path is hard-coded:

```julia
const FULL_NLOPT = "/path/to/NLopt/build/libnlopt.dylib"
```

Adjust if your NLopt checkout lives elsewhere. The parity test intentionally
runs the standalone and full libraries in **separate Julia processes** —
both export overlapping `nlopt_*` symbols, so loading them in the same
process causes dynamic-linker interposition. The other tests don't need
full NLopt.

Parity tolerances are loose (`atol=2e-3 rtol=2e-3` on `minf`, `atol=2e-2
rtol=2e-2` on `x`) — close enough to catch algorithmic drift, not bit-exact.

## Library design note

The standalone does **not** re-use NLopt's real `nlopt_opt` struct. It
declares its own minimal `struct nlopt_opt_s` (see `src/nlopt_stub.c`) that
carries just the fields the MMA/CCSAQ dual solve needs. The full NLopt
algorithm dispatch table, preconditioners, stochastic populations, and
stop-message buffer are absent by design.
