# NLopt-MMA-CCSA

A self-contained build of NLopt's MMA and CCSAQ optimizers with serializable,
process-portable checkpoint state. Strict subset of NLopt upstream — no
external dependency on a sibling NLopt checkout, no package manager.

## What's in the library

- **MMA** (method of moving asymptotes) — upstream `mma.c`, with a
  `checkpoint_state` parameter threaded through.
- **CCSAQ** (CCSA with quadratic approximations) — upstream
  `ccsa_quadratic.c`, same checkpoint treatment.
- **Dual subproblem solver** — chosen by the algorithm of the `dual_opt`
  passed to `mma_minimize` / `ccsa_quadratic_minimize`, through a narrow
  `nlopt_optimize_limited` shim in `src/nlopt_stub.c`:
  - `NLOPT_LD_MMA` — the vendored MMA, called recursively. This is upstream
    NLopt's default dual algorithm, and the recommended choice. MMA's own
    dual is zero-dimensional here, because the dual problem has bounds only.
  - `NLOPT_LD_LBFGS` — NLopt's Luksan **PLIS** (bound-constrained
    limited-memory variable-metric L-BFGS), vendored under `src/luksan/`,
    plus its `mssubs.c` / `pssubs.c` dependencies. It can return
    `NLOPT_FAILURE` when its line search fails on a dual that is already
    converged but badly conditioned (for example an epigraph variable with an
    infinite upper bound, whose sigma grows without a cap).

  Any other algorithm returns `NLOPT_INVALID_ARGS`. The dual optimizer's
  defaults match upstream's dual defaults: `ftol_rel` 1e-14, `ftol_abs` 0,
  `xtol` 0, `maxeval` 100000.
- **Stop tests** — NLopt's own, copied unchanged from its `src/util/stop.c`
  into `src/nlopt_stub.c` (`relstop`, `nlopt_stop_ftol`, `nlopt_stop_x`,
  `nlopt_stop_dx`): `xtol_rel` compares L1 norms weighted by `x_weights`,
  `xtol_abs` is per component, `ftol_rel` is relative to the mean of `|f|`
  and `|oldf|`. With tolerances set, on the problem or on the dual, a run
  stops at the same evaluation as in upstream NLopt.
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

## Requirements

- CMake 3.10 or newer and a C99 compiler (GCC or Clang).
- Julia, only for the Julia bindings (`Mmaccsa.jl`) and the tests (tested
  with Julia 1.12). They use only the standard library (`Libdl`, `Test`, `SHA`).
- A separately built full NLopt, only for the parity tests.

## Build

```bash
git clone https://github.com/ianmatthewhammond/NLopt-MMA-CCSA.git
cd NLopt-MMA-CCSA
cmake -S . -B build
cmake --build build
```

Produces `build/libmmaccsa.dylib` (macOS) / `.so` (Linux). All sources are
local — no `find_package`, no sibling checkout required. `Mmaccsa.jl` loads
the library from `build/` next to itself.

## Test

From the repo root:

```bash
julia test_mma.jl                  # in-process MMA + CCSAQ smoke test
julia test_process_checkpoint.jl   # save in one process, resume in another
julia test_parity.jl               # compare against full NLopt (see note below)
julia test_upstream.jl             # upstream NLopt's bounded test functions
julia test_constrained_parity.jl   # constrained, bit-for-bit against full NLopt
julia test_process_checkpoint_constrained.jl  # constrained resume in a new process, bit-for-bit
julia test_stop_parity.jl          # stop tolerances set, bit-for-bit against full NLopt
```

### Parity test dependency

`test_parity.jl` compares results against a separately built full NLopt
shared library. To build one:

```bash
git clone https://github.com/stevengj/nlopt.git
cmake -S nlopt -B nlopt/build -DNLOPT_PYTHON=OFF -DNLOPT_OCTAVE=OFF \
      -DNLOPT_MATLAB=OFF -DNLOPT_GUILE=OFF -DNLOPT_SWIG=OFF
cmake --build nlopt/build
```

Set its path explicitly for the parity suites:

```bash
FULL_NLOPT_LIB=/path/to/libnlopt.dylib julia test_parity.jl
FULL_NLOPT_LIB=/path/to/libnlopt.dylib julia test_constrained_parity.jl
FULL_NLOPT_LIB=/path/to/libnlopt.dylib julia test_stop_parity.jl
```

Use `.so` on Linux. An unset variable or missing file produces a clear error before any
library call. The parity test intentionally
runs the standalone and full libraries in **separate Julia processes** —
both export overlapping `nlopt_*` symbols, so loading them in the same
process causes dynamic-linker interposition. The other tests don't need
full NLopt.

Parity tolerances are loose (`atol=2e-3 rtol=2e-3` on `minf`, `atol=2e-2
rtol=2e-2` on `x`) — close enough to catch algorithmic drift, not bit-exact.

`test_constrained_parity.jl` is the strict one. Every case has constraints,
so the dual solver matters. It runs each case three times, in separate
processes: full NLopt, this library with the MMA dual, and this library with
the L-BFGS dual. Every objective and constraint evaluation is hashed, so the
MMA-dual run must visit exactly the same points in the same order as full
NLopt, and return the same bits. The L-BFGS-dual run is a negative control:
it must differ, or the test could not see the dual solver. Set
`FULL_NLOPT_LIB` to point at another NLopt build, and `CPARITY_DUMP=<dir>` to
write every evaluation as text. Bit-for-bit agreement needs both libraries
built with `-ffp-contract=off`. Upstream NLopt sets this by default, and so
does this library's CMake (`DISABLE_FP_CONTRACT`).

`test_stop_parity.jl` is as strict, with the stop tolerances set:
`xtol_rel`, `xtol_abs`, `x_weights`, `ftol_rel` and `ftol_abs` on the
problem, and `ftol_rel` and `xtol_rel` on the dual, for both the MMA dual and
the L-BFGS dual (selected in full NLopt with its `dual_algorithm` parameter).
It includes a problem with components held at a bound of 0, which NLopt's
`xtol_rel` test (on the L1 norm of the whole step) stops and a per-component
relative test never does, and problems whose dual stops at a different
iteration if its `ftol_rel` test is relative to `max(|f|, |oldf|)` instead of
the mean. Every evaluation, gradients included, is hashed; `SPARITY_DUMP=<dir>`
writes them as text.

## Library design note

The standalone does **not** re-use NLopt's real `nlopt_opt` struct. It
declares its own minimal `struct nlopt_opt_s` (see `src/nlopt_stub.c`) that
carries just the fields the MMA/CCSAQ dual solve needs. The full NLopt
algorithm dispatch table, preconditioners, stochastic populations, and
stop-message buffer are absent by design.

## License

MIT for the code written here and for the NLopt-derived MMA/CCSAQ sources,
LGPL-2.1-or-later for the vendored Luksan subroutines, so the compiled
library as a whole is LGPL, as upstream NLopt's is by default. See
`LICENSE` and `NOTICE`.

The L-BFGS dual solver uses Ladislav Luksan's PLIS subroutines, as
distributed with NLopt. Copyright Ladislav Luksan, 2007; licensed under the
GNU LGPL, version 2.1 or later; available from
http://www.cs.cas.cz/~luksan/subroutines.html. Used by permission. The full
notice is in `src/luksan/COPYRIGHT`.

MMA and CCSAQ are Steven G. Johnson's implementations in
[NLopt](https://github.com/stevengj/nlopt), of the algorithms in Krister
Svanberg, "A class of globally convergent optimization methods based on
conservative convex separable approximations," SIAM J. Optim. 12 (2),
p. 555-573 (2002).
