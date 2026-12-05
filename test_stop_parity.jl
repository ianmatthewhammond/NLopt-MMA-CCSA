# Stop-test parity against full upstream NLopt.
#
# MMA and CCSAQ decide where to stop with NLopt's stop tests (src/util/stop.c):
# xtol_rel compares L1 norms weighted by x_weights, xtol_abs is per component,
# ftol_rel is relative to the mean of |f| and |oldf|, and ftol_abs is absolute.
# Every dual subproblem stops on the same tests with the dual's own tolerances.
# This test sets those tolerances, runs every case once in full NLopt and once
# in this library, each in its own process, and hashes every objective and
# constraint evaluation (x, value and gradient). The two runs agree only if they
# evaluate the same points in the same order, get the same values, and stop at
# the same evaluation with the same result, bit for bit.
#
# Cases, each run with MMA and with CCSAQ:
#   pinned_xtol        xtol_rel with three components held at a bound of 0. A
#                      test relative to each component can never pass there,
#                      because |0 - 0| < xtol_rel * 0 is false; NLopt's L1 test
#                      does pass.
#   dual_ftol_mean_*   problems whose dual subproblem stops at a different
#                      iteration, and so changes the outer trace, if the dual's
#                      ftol_rel test is relative to max(|f|, |oldf|) instead of
#                      their mean.
#   random_*           constrained problems from a fixed generator, with
#                      xtol_rel, xtol_abs, x_weights, ftol_rel and ftol_abs set
#                      on the outer problem, and ftol_rel and xtol_rel set on
#                      the dual, for the MMA dual (NLopt's default) and for the
#                      L-BFGS dual.
#
#   FULL_NLOPT_LIB=/path/to/libnlopt.dylib julia --startup-file=no test_stop_parity.jl
#
# SPARITY_DUMP=<dir> writes every evaluation as text, one file per case and
# mode, so the first differing evaluation can be found with diff.

using Libdl
using SHA
using Test

const FULL_NLOPT = get(ENV, "FULL_NLOPT_LIB", "")
isempty(FULL_NLOPT) && error("Set FULL_NLOPT_LIB to a separately built full NLopt shared library before running parity tests.")
isfile(FULL_NLOPT) || error("FULL_NLOPT_LIB does not name an existing shared library: $FULL_NLOPT")

const DATA_PREFIX = "SPARITY,"
const LD_LBFGS = 11
const LD_MMA = 24
const LD_CCSAQ = 41
const FTOL_REACHED = 3
const XTOL_REACHED = 4
const MAXEVAL_REACHED = 5

# ---------------------------------------------------------------------------
# A small deterministic generator (SplitMix64), so that every Julia version
# builds the same problems.
# ---------------------------------------------------------------------------

mutable struct SplitMix64
    s::UInt64
end

function next!(r::SplitMix64)
    r.s += 0x9e3779b97f4a7c15
    z = r.s
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return z ⊻ (z >> 31)
end

uniform(r::SplitMix64) = Float64(next!(r) >> 11) * 0x1p-53
uniform(r::SplitMix64, a, b) = a + (b - a) * uniform(r)
pick(r::SplitMix64, v) = v[1 + Int(next!(r) % UInt64(length(v)))]

# ---------------------------------------------------------------------------
# Problems and settings
# ---------------------------------------------------------------------------

struct Problem
    n::Int
    f::Function                 # (x, grad) -> value; fills grad when non-empty
    cons::Vector{Function}      # each (x, grad) -> value, enforced as c(x) <= 0
    tols::Vector{Float64}
    lb::Vector{Float64}
    ub::Vector{Float64}
    x0::Vector{Float64}
end

Base.@kwdef struct Settings
    maxeval::Int = 300
    xtol_rel::Float64 = 0.0
    xtol_abs::Union{Nothing,Vector{Float64}} = nothing
    x_weights::Union{Nothing,Vector{Float64}} = nothing
    ftol_rel::Float64 = 0.0
    ftol_abs::Float64 = 0.0
    dual::Int = LD_MMA          # the dual solver: NLopt's default (MMA) or L-BFGS
    dual_ftol_rel::Float64 = NaN    # NaN keeps the dual's default, 1e-14
    dual_xtol_rel::Float64 = 0.0
end

struct Case
    name::String
    p::Problem
    s::Settings
end

# Six variables in [0, 1]. The unconstrained minimizer lies below the box for
# x1, x3 and x5, so MMA and CCSAQ take them to the bound 0 and keep them
# there; the linear constraint is active at the solution.
const PIN_T = [-0.4, 0.3, -0.2, 0.6, -0.7, 0.45]
function pin_f(x, g)
    v = 0.0
    for i in eachindex(x)
        v += (x[i] - PIN_T[i])^2
        isempty(g) || (g[i] = 2 * (x[i] - PIN_T[i]))
    end
    return v
end
function pin_c(x, g)
    isempty(g) || fill!(g, 1.0)
    return sum(x) - 1.0
end
const PINNED = Problem(6, pin_f, Function[pin_c], [0.0], zeros(6), ones(6), fill(0.15, 6))

# Constrained problems: n in 2..10, m in 1..4, some lower bounds at 0, an
# objective whose unconstrained minimizer is outside the box for some
# components, and linear or convex quadratic constraints.
function random_problem(seed::Integer)
    r = SplitMix64(0x243f6a8885a308d3 ⊻ UInt64(seed))
    n = 2 + Int(next!(r) % 9)
    m = 1 + Int(next!(r) % 4)
    lb = [uniform(r) < 0.5 ? 0.0 : uniform(r, -2.0, -0.2) for _ in 1:n]
    ub = [lb[i] + uniform(r, 0.5, 3.0) for i in 1:n]
    a = [uniform(r, 0.5, 3.0) for _ in 1:n]
    c = [uniform(r, lb[i] - 0.5, ub[i] + 0.5) for i in 1:n]
    b = [uniform(r, -0.2, 0.2) for _ in 1:n]
    w = [uniform(r, 1.0, 3.0) for _ in 1:n]
    gamma = uniform(r, 0.0, 0.3)
    f = function (x, g)
        s = 0.0
        v = 0.0
        for i in 1:n
            s += x[i]
            v += a[i] * (x[i] - c[i])^2 + b[i] * sin(w[i] * x[i])
        end
        v += gamma * s^2
        if !isempty(g)
            for i in 1:n
                g[i] = 2 * a[i] * (x[i] - c[i]) + b[i] * w[i] * cos(w[i] * x[i]) + 2 * gamma * s
            end
        end
        return v
    end
    xc = [(lb[i] + ub[i]) / 2 for i in 1:n]
    cons = Function[]
    for _ in 1:m
        if uniform(r) < 0.5
            A = [uniform(r, -1.0, 1.0) for _ in 1:n]
            beta = sum(A[j] * xc[j] for j in 1:n) + uniform(r, -0.3, 0.3) * sum(abs, A)
            push!(cons, function (x, g)
                isempty(g) || (g .= A)
                v = 0.0
                for j in 1:n
                    v += A[j] * x[j]
                end
                return v - beta
            end)
        else
            q = [uniform(r, 0.2, 2.0) for _ in 1:n]
            d = [uniform(r, lb[j], ub[j]) for j in 1:n]
            rho = uniform(r, 0.2, 1.0) * sum(q[j] * ((ub[j] - lb[j]) / 2)^2 for j in 1:n)
            push!(cons, function (x, g)
                v = 0.0
                for j in 1:n
                    v += q[j] * (x[j] - d[j])^2
                    isempty(g) || (g[j] = 2 * q[j] * (x[j] - d[j]))
                end
                return v - rho
            end)
        end
    end
    tols = [pick(r, (0.0, 1e-8)) for _ in 1:m]
    x0 = [lb[i] + uniform(r, 0.05, 0.95) * (ub[i] - lb[i]) for i in 1:n]
    return Problem(n, f, cons, tols, lb, ub, x0), r
end

const PROFILES = (:xtol_rel, :xtol_abs, :x_weights, :ftol_rel, :ftol_abs, :mixed,
                  :dual_ftol, :dual_xtol, :lbfgs_dual)

function random_settings(profile::Symbol, p::Problem, r::SplitMix64)
    xabs() = [uniform(r, 1e-6, 1e-3) * (p.ub[i] - p.lb[i]) for i in 1:p.n]
    weights() = [uniform(r, 0.2, 3.0) for _ in 1:p.n]
    profile === :xtol_rel && return Settings(xtol_rel = pick(r, (1e-2, 1e-3, 1e-4, 1e-6)))
    profile === :xtol_abs && return Settings(xtol_abs = xabs())
    profile === :x_weights && return Settings(xtol_rel = pick(r, (1e-3, 1e-5)), x_weights = weights())
    profile === :ftol_rel && return Settings(ftol_rel = pick(r, (1e-2, 1e-3, 1e-6)))
    profile === :ftol_abs && return Settings(ftol_abs = pick(r, (1e-3, 1e-6)))
    profile === :mixed && return Settings(xtol_rel = 1e-4, xtol_abs = xabs(), x_weights = weights(),
                                          ftol_rel = 1e-6, ftol_abs = 1e-9)
    profile === :dual_ftol && return Settings(dual_ftol_rel = pick(r, (1e-1, 1e-2, 1e-3)))
    profile === :dual_xtol && return Settings(xtol_rel = 1e-4, dual_xtol_rel = pick(r, (1e-2, 1e-4)))
    profile === :lbfgs_dual && return Settings(xtol_rel = 1e-4, dual = LD_LBFGS,
                                               dual_ftol_rel = pick(r, (NaN, 1e-8)),
                                               dual_xtol_rel = pick(r, (0.0, 1e-6, 1e-3)))
    error("unknown profile $profile")
end

const NSEEDS = 6    # random problems per profile

function cases()
    cs = Case[Case("pinned_xtol", PINNED, Settings(xtol_rel = 1e-6, maxeval = 3000))]
    # Found by search over the generator with only the dual's ftol_rel set: a
    # dual ftol test relative to max(|f|, |oldf|), as this library used before
    # it took NLopt's stop tests, ends one dual solve an iteration early in
    # each of these, because the relative change of the dual value lies
    # between ftol_rel * max(|f|, |oldf|) and ftol_rel * their mean. The outer
    # trace then leaves NLopt's (MMA for 1036 and 1257, CCSAQ for 1033).
    for (seed, tol) in ((1036, 1e-1), (1033, 1e-2), (1257, 1e-2))
        p, _ = random_problem(seed)
        push!(cs, Case("dual_ftol_mean_$(seed)", p, Settings(dual_ftol_rel = tol)))
    end
    seed = 0
    for profile in PROFILES, _ in 1:NSEEDS
        seed += 1
        p, r = random_problem(seed)
        push!(cs, Case("random_$(profile)_$(seed)", p, random_settings(profile, p, r)))
    end
    return cs
end

# ---------------------------------------------------------------------------
# C callbacks with an evaluation trace: x, value and gradient, in order
# ---------------------------------------------------------------------------

hexbits(v::Float64) = string(reinterpret(UInt64, v); base=16, pad=16)

const CURRENT = Ref{Problem}(PINNED)
const TRACE = Ref(SHA2_256_CTX())
const NCALLS = Ref(0)
const DUMP = Ref{Union{Nothing,IO}}(nothing)

function trace!(tag::UInt8, x::AbstractVector{Float64}, v::Float64, g::AbstractVector{Float64})
    if DUMP[] !== nothing
        println(DUMP[], Int(tag), " ", join(hexbits.(x), " "), " -> ", hexbits(v), " | ", join(hexbits.(g), " "))
    end
    SHA.update!(TRACE[], [tag])
    SHA.update!(TRACE[], collect(reinterpret(UInt8, collect(x))))
    SHA.update!(TRACE[], collect(reinterpret(UInt8, [v])))
    SHA.update!(TRACE[], [isempty(g) ? 0x00 : 0x01])
    SHA.update!(TRACE[], collect(reinterpret(UInt8, collect(g))))
end

function c_obj(n::Cuint, x_ptr::Ptr{Cdouble}, g_ptr::Ptr{Cdouble}, ::Ptr{Cvoid})::Cdouble
    x = unsafe_wrap(Array, x_ptr, n)
    g = g_ptr == C_NULL ? Float64[] : unsafe_wrap(Array, g_ptr, n)
    v = CURRENT[].f(x, g)
    NCALLS[] += 1
    trace!(0x00, x, v, g)
    return v
end

function c_con(n::Cuint, x_ptr::Ptr{Cdouble}, g_ptr::Ptr{Cdouble}, data::Ptr{Cvoid})::Cdouble
    i = Int(UInt(data))
    x = unsafe_wrap(Array, x_ptr, n)
    g = g_ptr == C_NULL ? Float64[] : unsafe_wrap(Array, g_ptr, n)
    v = CURRENT[].cons[i](x, g)
    trace!(UInt8(i), x, v, g)
    return v
end

# ---------------------------------------------------------------------------
# Runners
# ---------------------------------------------------------------------------

function run_full(c::Case, alg::Int)
    p, s = c.p, c.s
    obj = @cfunction(c_obj, Cdouble, (Cuint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}))
    con = @cfunction(c_con, Cdouble, (Cuint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}))
    x = copy(p.x0)
    minf = Ref{Cdouble}(0.0)
    opt = ccall((:nlopt_create, FULL_NLOPT), Ptr{Cvoid}, (Cint, Cuint), alg, p.n)
    opt == C_NULL && error("nlopt_create failed")
    check(ret, what) = ret < 0 && error("$what failed: $ret")
    param(name, v) = check(ccall((:nlopt_set_param, FULL_NLOPT), Cint, (Ptr{Cvoid}, Cstring, Cdouble), opt, name, v), name)
    try
        check(ccall((:nlopt_set_min_objective, FULL_NLOPT), Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}), opt, obj, C_NULL),
              "nlopt_set_min_objective")
        check(ccall((:nlopt_set_lower_bounds, FULL_NLOPT), Cint, (Ptr{Cvoid}, Ptr{Cdouble}), opt, p.lb), "nlopt_set_lower_bounds")
        check(ccall((:nlopt_set_upper_bounds, FULL_NLOPT), Cint, (Ptr{Cvoid}, Ptr{Cdouble}), opt, p.ub), "nlopt_set_upper_bounds")
        for i in eachindex(p.cons)
            check(ccall((:nlopt_add_inequality_constraint, FULL_NLOPT), Cint,
                        (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Cdouble), opt, con, Ptr{Cvoid}(UInt(i)), p.tols[i]),
                  "nlopt_add_inequality_constraint")
        end
        check(ccall((:nlopt_set_maxeval, FULL_NLOPT), Cint, (Ptr{Cvoid}, Cint), opt, s.maxeval), "nlopt_set_maxeval")
        check(ccall((:nlopt_set_xtol_rel, FULL_NLOPT), Cint, (Ptr{Cvoid}, Cdouble), opt, s.xtol_rel), "nlopt_set_xtol_rel")
        check(ccall((:nlopt_set_ftol_rel, FULL_NLOPT), Cint, (Ptr{Cvoid}, Cdouble), opt, s.ftol_rel), "nlopt_set_ftol_rel")
        check(ccall((:nlopt_set_ftol_abs, FULL_NLOPT), Cint, (Ptr{Cvoid}, Cdouble), opt, s.ftol_abs), "nlopt_set_ftol_abs")
        s.xtol_abs === nothing ||
            check(ccall((:nlopt_set_xtol_abs, FULL_NLOPT), Cint, (Ptr{Cvoid}, Ptr{Cdouble}), opt, s.xtol_abs), "nlopt_set_xtol_abs")
        s.x_weights === nothing ||
            check(ccall((:nlopt_set_x_weights, FULL_NLOPT), Cint, (Ptr{Cvoid}, Ptr{Cdouble}), opt, s.x_weights), "nlopt_set_x_weights")
        s.dual == LD_MMA || param("dual_algorithm", s.dual)
        isnan(s.dual_ftol_rel) || param("dual_ftol_rel", s.dual_ftol_rel)
        s.dual_xtol_rel == 0 || param("dual_xtol_rel", s.dual_xtol_rel)
        ret = ccall((:nlopt_optimize, FULL_NLOPT), Cint, (Ptr{Cvoid}, Ptr{Cdouble}, Ref{Cdouble}), opt, x, minf)
        return Int(ret), minf[], x
    finally
        ccall((:nlopt_destroy, FULL_NLOPT), Cvoid, (Ptr{Cvoid},), opt)
    end
end

function run_lib(c::Case, alg::Int)
    M = Main.Mmaccsa
    p, s = c.p, c.s
    obj = @cfunction(c_obj, Cdouble, (Cuint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}))
    con = @cfunction(c_con, Cdouble, (Cuint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}))
    x = copy(p.x0)
    m = length(p.cons)
    tols = copy(p.tols)
    constraints = [M.nlopt_constraint(1, con, C_NULL, C_NULL, Ptr{Cvoid}(UInt(i)), pointer(tols, i)) for i in 1:m]
    xtol_abs = s.xtol_abs === nothing ? nothing : copy(s.xtol_abs)
    x_weights = s.x_weights === nothing ? nothing : copy(s.x_weights)
    nevals = Ref{Cint}(0)
    dual_opt = M.nlopt_create(s.dual, m)
    dual_opt == C_NULL && error("nlopt_create failed")
    state = Ref{Ptr{Cvoid}}(C_NULL)
    lib = Libdl.dlopen(M.libmmaccsa)       # the image Mmaccsa.jl already uses
    GC.@preserve tols constraints xtol_abs x_weights nevals try
        isnan(s.dual_ftol_rel) ||
            ccall(Libdl.dlsym(lib, :nlopt_set_ftol_rel), Cint, (Ptr{Cvoid}, Cdouble), dual_opt, s.dual_ftol_rel)
        s.dual_xtol_rel == 0 ||
            ccall(Libdl.dlsym(lib, :nlopt_set_xtol_rel), Cint, (Ptr{Cvoid}, Cdouble), dual_opt, s.dual_xtol_rel)
        stop = Ref(M.nlopt_stopping(
            p.n, -Inf, s.ftol_rel, s.ftol_abs, s.xtol_rel,
            xtol_abs === nothing ? Ptr{Cdouble}(C_NULL) : pointer(xtol_abs),
            x_weights === nothing ? Ptr{Cdouble}(C_NULL) : pointer(x_weights),
            Base.unsafe_convert(Ptr{Cint}, nevals), s.maxeval, 0.0, 0.0, C_NULL, C_NULL))
        f = alg == LD_MMA ? M.mma_minimize : M.ccsa_quadratic_minimize
        ret, minf, xo = f(p.n, obj, C_NULL, m, pointer(constraints), copy(p.lb), copy(p.ub), x, stop, dual_opt, state)
        return Int(ret), minf, xo
    finally
        M.free_state!(state)
        M.nlopt_destroy(dual_opt)
    end
end

function emit(mode::String, cs::Vector{Case} = cases())
    mode == "full" || include(joinpath(@__DIR__, "Mmaccsa.jl"))
    dumpdir = get(ENV, "SPARITY_DUMP", "")
    for c in cs, (alg_name, alg) in (("mma", LD_MMA), ("ccsaq", LD_CCSAQ))
        CURRENT[] = c.p
        DUMP[] = isempty(dumpdir) ? nothing : open(joinpath(mkpath(dumpdir), "$(mode)_$(c.name)_$(alg_name).txt"), "w")
        TRACE[] = SHA2_256_CTX()
        NCALLS[] = 0
        ret, minf, x = mode == "full" ? run_full(c, alg) : Base.invokelatest(run_lib, c, alg)
        DUMP[] === nothing || close(DUMP[])
        println(DATA_PREFIX, join((c.name, alg_name, ret, hexbits(minf), NCALLS[],
                                   bytes2hex(SHA.digest!(TRACE[])), join(hexbits.(x), ";")), ","))
        flush(stdout)
    end
end

function parse_emit(out::String)
    res = Dict{Tuple{String,String},NamedTuple}()
    for line in split(out, '\n')
        startswith(line, DATA_PREFIX) || continue
        f = split(line[length(DATA_PREFIX)+1:end], ",")
        tobits(h) = reinterpret(Float64, parse(UInt64, h; base=16))
        res[(f[1], f[2])] = (ret=parse(Int, f[3]), minf=tobits(f[4]), ncalls=parse(Int, f[5]),
                             trace=f[6], x=tobits.(split(f[7], ";")))
    end
    return res
end

bitwise_equal(A, F) = A.ret == F.ret && A.ncalls == F.ncalls && A.trace == F.trace &&
                      reinterpret(UInt64, A.minf) == reinterpret(UInt64, F.minf) &&
                      reinterpret.(UInt64, A.x) == reinterpret.(UInt64, F.x)

function main()
    outdir = get(ENV, "SPARITY_OUTDIR", mktempdir())
    mkpath(outdir)
    function runmode(m)
        out = read(pipeline(`$(Base.julia_cmd()) --startup-file=no $(@__FILE__) --emit $m`;
                            stderr=joinpath(outdir, "emit_$m.stderr")), String)
        write(joinpath(outdir, "emit_$m.txt"), out)
        return out
    end
    full, lib = parse_emit(runmode("full")), parse_emit(runmode("lib"))
    maxeval = Dict(c.name => c.s.maxeval for c in cases())

    println(rpad("case", 26), rpad("alg", 7), "| full: ret ncalls | this library")
    for key in sort!(collect(keys(full)))
        F = full[key]
        L = get(lib, key, nothing)
        println(rpad(key[1], 26), rpad(key[2], 7), "| ", lpad(F.ret, 4), " ", lpad(F.ncalls, 6), " | ",
                L === nothing ? "MISSING" : bitwise_equal(L, F) ? "IDENTICAL" : "DIFFERS (ret $(L.ret), ncalls $(L.ncalls))")
    end

    @testset "stop-test parity vs upstream NLopt" begin
        @test keys(full) == keys(lib)
        @test length(full) == 2 * length(cases())
        for key in sort!(collect(keys(full)))
            F, L = full[key], lib[key]
            @test L.ret == F.ret
            @test L.ncalls == F.ncalls
            @test L.trace == F.trace           # same points, values and gradients, same order
            @test reinterpret(UInt64, L.minf) == reinterpret(UInt64, F.minf)
            @test reinterpret.(UInt64, L.x) == reinterpret.(UInt64, F.x)
        end
    end
    @testset "the stop tests decide where these runs stop" begin
        # Without this, cases that all ran to maxeval would pass without ever
        # reaching a stop test.
        for alg in ("mma", "ccsaq")
            F = full[("pinned_xtol", alg)]
            @test F.ret == XTOL_REACHED
            @test F.ncalls < maxeval["pinned_xtol"]
        end
        early(prefix, code) = count(k -> startswith(k[1], prefix) && full[k].ret == code, collect(keys(full)))
        @test early("random_xtol_rel", XTOL_REACHED) >= 4
        @test early("random_xtol_abs", XTOL_REACHED) >= 4
        @test early("random_x_weights", XTOL_REACHED) >= 4
        @test early("random_ftol_rel", FTOL_REACHED) >= 4
        @test early("random_ftol_abs", FTOL_REACHED) >= 4
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) == 2 && ARGS[1] == "--emit"
        emit(ARGS[2])
    else
        main()
    end
end
