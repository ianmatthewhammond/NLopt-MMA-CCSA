# Constrained parity against full upstream NLopt.
#
# Every case here has m > 0, so the dual subproblem is non-trivial and the
# choice of dual solver matters.  Each configuration runs in its own process:
#
#   full     upstream libnlopt, default dual algorithm (MMA)
#   mma      this library, dual_opt = NLOPT_LD_MMA
#   lbfgs    this library, dual_opt = NLOPT_LD_LBFGS
#
# Every objective and constraint evaluation (x and the returned value) is fed
# into a SHA-256 trace, so two runs agree only if they visit exactly the same
# points in the same order.  `mma` must match `full` bitwise.  `lbfgs` is the
# negative control: it must differ from `full` somewhere, otherwise this test
# could not see the dual solver at all.
#
#   julia --startup-file=no test_constrained_parity.jl

using Test
using SHA

const FULL_NLOPT = get(ENV, "FULL_NLOPT_LIB", "/path/to/NLopt/build/libnlopt.dylib")
const FULL_LD_MMA = 24
const FULL_LD_CCSAQ = 41
const DATA_PREFIX = "CPARITY,"

# ---------------------------------------------------------------------------
# Problems
# ---------------------------------------------------------------------------

struct Problem
    name::String
    n::Int
    f::Function                 # (x, grad) -> value; fills grad when non-empty
    cons::Vector{Function}      # each (x, grad) -> value, enforced as c(x) <= 0
    tols::Vector{Float64}
    lb::Vector{Float64}
    ub::Vector{Float64}
    x0::Vector{Float64}
    maxeval::Int
end

# 1. Quadratic with one active linear constraint.
quad_f(x, g) = (isempty(g) || (g[1] = 2(x[1] - 0.25); g[2] = 2(x[2] + 0.5)); (x[1] - 0.25)^2 + (x[2] + 0.5)^2)
quad_c(x, g) = (isempty(g) || (g[1] = -1.0; g[2] = -1.0); 0.5 - x[1] - x[2])

# 2. The NLopt tutorial problem: min sqrt(x2) s.t. x2 >= (a x1 + b)^3.
tut_f(x, g) = (isempty(g) || (g[1] = 0.0; g[2] = 0.5 / sqrt(x[2])); sqrt(x[2]))
function tut_c(a, b)
    return (x, g) -> begin
        if !isempty(g)
            g[1] = 3a * (a * x[1] + b)^2
            g[2] = -1.0
        end
        (a * x[1] + b)^3 - x[2]
    end
end

# 3. Epigraph, shaped like a worst-case maximization: x = [p; t], p in [0,1]^np,
#    t in [0, Inf).  Maximize t subject to t <= g_s(p) for three nearly
#    parallel smooth scenario functions of size O(100).  t rises every
#    iteration, so its sigma grows by 1.2 per outer iteration with no cap.
const EPI_NP = 24
const EPI_W = [0.5 + 0.5 * sin(1.3 * j + 0.7 * s) for s in 1:3, j in 1:EPI_NP]
const EPI_Q = [0.3 + 0.2 * cos(0.9 * j - 0.4 * s) for s in 1:3, j in 1:EPI_NP]
const EPI_SCALE = [100.0, 100.0 * (1 + 3e-3), 100.0 * (1 - 2e-3)]
function epi_g(s, p)
    v = 0.0
    for j in 1:EPI_NP
        v += EPI_W[s, j] * p[j] - EPI_Q[s, j] * p[j]^2 + 0.05 * sin(3.0 * p[j] + s)
    end
    return EPI_SCALE[s] * v / EPI_NP
end
function epi_dg!(dg, s, p)
    for j in 1:EPI_NP
        dg[j] = EPI_SCALE[s] * (EPI_W[s, j] - 2 * EPI_Q[s, j] * p[j] + 0.15 * cos(3.0 * p[j] + s)) / EPI_NP
    end
end
epi_f(x, g) = (isempty(g) || (fill!(g, 0.0); g[end] = -1.0); -x[end])
function epi_c(s)
    return (x, g) -> begin
        p = view(x, 1:EPI_NP)
        if !isempty(g)
            epi_dg!(view(g, 1:EPI_NP), s, p)
            g[1:EPI_NP] .*= -1
            g[end] = 1.0
        end
        x[end] - epi_g(s, p)
    end
end
const EPI_P0 = fill(0.2, EPI_NP)
const EPI_T0 = 0.9 * minimum(epi_g(s, EPI_P0) for s in 1:3)

# 4. Minimax with a free epigraph variable t in (-Inf, Inf): min t s.t.
#    h_i(x) - t <= 0 for four convex quadratics.
const MM_C = [(-1.0, 0.5), (0.8, 1.1), (0.3, -1.2), (-0.6, -0.4)]
mm_f(x, g) = (isempty(g) || (g[1] = 0.0; g[2] = 0.0; g[3] = 1.0); x[3])
function mm_c(i)
    cx, cy = MM_C[i]
    return (x, g) -> begin
        if !isempty(g)
            g[1] = 2 * (x[1] - cx) * i
            g[2] = 2 * (x[2] - cy)
            g[3] = -1.0
        end
        i * (x[1] - cx)^2 + (x[2] - cy)^2 - x[3]
    end
end

# 5. Ten variables, six constraints, infeasible start (exercises the finite
#    1e40 dual upper bound and the switch back to +Inf once feasible).
const MC_N = 10
const MC_TARGET = [1.5 * cos(0.7 * j) for j in 1:MC_N]
const MC_A = [sin(1.1 * i + 0.37 * j) for i in 1:6, j in 1:MC_N]
const MC_B = [0.3 - 0.1 * i for i in 1:6]
function mc_f(x, g)
    isempty(g) || (g .= 2 .* (x .- MC_TARGET))
    return sum(abs2, x .- MC_TARGET)
end
function mc_c(i)
    return (x, g) -> begin
        if i <= 4
            isempty(g) || (g .= view(MC_A, i, :))
            return sum(MC_A[i, j] * x[j] for j in 1:MC_N) - MC_B[i]
        else
            isempty(g) || (g .= 2 .* x .* (i - 3) ./ MC_N)
            return (i - 3) * sum(abs2, x) / MC_N - 1.0
        end
    end
end

const PROBLEMS = Problem[
    Problem("quadlin", 2, quad_f, Function[quad_c], [0.0],
            [-2.0, -2.0], [2.0, 2.0], [0.8, 0.8], 60),
    Problem("tutorial", 2, tut_f, Function[tut_c(2.0, 0.0), tut_c(-1.0, 1.0)], [1e-8, 1e-8],
            [-Inf, 0.0], [Inf, Inf], [1.234, 5.678], 80),
    Problem("epigraph_ub_inf", EPI_NP + 1, epi_f, Function[epi_c(s) for s in 1:3], [0.0, 0.0, 0.0],
            [zeros(EPI_NP); 0.0], [ones(EPI_NP); Inf], [EPI_P0; EPI_T0], 150),
    Problem("minimax_t_free", 3, mm_f, Function[mm_c(i) for i in 1:4], zeros(4),
            [-5.0, -5.0, -Inf], [5.0, 5.0, Inf], [2.0, 2.0, 50.0], 120),
    Problem("manycon_infeasible", MC_N, mc_f, Function[mc_c(i) for i in 1:6], zeros(6),
            fill(-3.0, MC_N), fill(3.0, MC_N), fill(2.5, MC_N), 120),
]

# ---------------------------------------------------------------------------
# C callbacks with an evaluation trace
# ---------------------------------------------------------------------------

hexbits(v::Float64) = string(reinterpret(UInt64, v); base=16, pad=16)

const CURRENT = Ref{Problem}(PROBLEMS[1])
const TRACE = Ref(SHA2_256_CTX())
const NCALLS = Ref(0)

# CPARITY_DUMP=<dir> writes every evaluation as text, one file per case, so the
# first divergent evaluation between two modes can be found with diff.
const DUMP = Ref{Union{Nothing,IO}}(nothing)

function trace!(tag::UInt8, x::AbstractVector{Float64}, v::Float64)
    if DUMP[] !== nothing
        println(DUMP[], Int(tag), " ", join(hexbits.(x), " "), " -> ", hexbits(v))
    end
    SHA.update!(TRACE[], [tag])
    SHA.update!(TRACE[], collect(reinterpret(UInt8, collect(x))))
    SHA.update!(TRACE[], collect(reinterpret(UInt8, [v])))
end

function c_obj(n::Cuint, x_ptr::Ptr{Cdouble}, g_ptr::Ptr{Cdouble}, ::Ptr{Cvoid})::Cdouble
    x = unsafe_wrap(Array, x_ptr, n)
    g = g_ptr == C_NULL ? Float64[] : unsafe_wrap(Array, g_ptr, n)
    v = CURRENT[].f(x, g)
    NCALLS[] += 1
    trace!(0x00, x, v)
    return v
end

function c_con(n::Cuint, x_ptr::Ptr{Cdouble}, g_ptr::Ptr{Cdouble}, data::Ptr{Cvoid})::Cdouble
    i = Int(UInt(data))
    x = unsafe_wrap(Array, x_ptr, n)
    g = g_ptr == C_NULL ? Float64[] : unsafe_wrap(Array, g_ptr, n)
    v = CURRENT[].cons[i](x, g)
    trace!(UInt8(i), x, v)
    return v
end

# ---------------------------------------------------------------------------
# Runners
# ---------------------------------------------------------------------------

function run_full(p::Problem, alg::Int)
    obj = @cfunction(c_obj, Cdouble, (Cuint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}))
    con = @cfunction(c_con, Cdouble, (Cuint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}))
    x = copy(p.x0)
    minf = Ref{Cdouble}(0.0)
    opt = ccall((:nlopt_create, FULL_NLOPT), Ptr{Cvoid}, (Cint, Cuint), alg, p.n)
    opt == C_NULL && error("nlopt_create failed")
    try
        ccall((:nlopt_set_min_objective, FULL_NLOPT), Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}), opt, obj, C_NULL)
        ccall((:nlopt_set_lower_bounds, FULL_NLOPT), Cint, (Ptr{Cvoid}, Ptr{Cdouble}), opt, p.lb)
        ccall((:nlopt_set_upper_bounds, FULL_NLOPT), Cint, (Ptr{Cvoid}, Ptr{Cdouble}), opt, p.ub)
        for i in eachindex(p.cons)
            r = ccall((:nlopt_add_inequality_constraint, FULL_NLOPT), Cint,
                      (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Cdouble), opt, con, Ptr{Cvoid}(UInt(i)), p.tols[i])
            r < 0 && error("add_inequality_constraint failed: $r")
        end
        ccall((:nlopt_set_maxeval, FULL_NLOPT), Cint, (Ptr{Cvoid}, Cint), opt, p.maxeval)
        ret = ccall((:nlopt_optimize, FULL_NLOPT), Cint, (Ptr{Cvoid}, Ptr{Cdouble}, Ref{Cdouble}), opt, x, minf)
        return Int(ret), minf[], x
    finally
        ccall((:nlopt_destroy, FULL_NLOPT), Cvoid, (Ptr{Cvoid},), opt)
    end
end

function run_standalone(p::Problem, alg::Symbol, dual_alg::Integer)
    M = Main.Mmaccsa
    obj = @cfunction(c_obj, Cdouble, (Cuint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}))
    con = @cfunction(c_con, Cdouble, (Cuint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}))
    x = copy(p.x0)
    m = length(p.cons)
    tols = copy(p.tols)
    constraints = [M.nlopt_constraint(1, con, C_NULL, C_NULL, Ptr{Cvoid}(UInt(i)), pointer(tols, i)) for i in 1:m]
    stop, nevals = M.make_stop(p.n, p.maxeval)
    dual_opt = M.nlopt_create(dual_alg, m)
    state = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve tols constraints nevals try
        f = alg === :mma ? M.mma_minimize : M.ccsa_quadratic_minimize
        ret, minf, xo = f(p.n, obj, C_NULL, m, pointer(constraints), copy(p.lb), copy(p.ub), x, stop, dual_opt, state)
        return Int(ret), minf, xo
    finally
        M.free_state!(state)
        M.nlopt_destroy(dual_opt)
    end
end

function emit(mode::String)
    if mode != "full"
        include(joinpath(@__DIR__, "Mmaccsa.jl"))
    end
    for p in PROBLEMS, (alg_name, full_alg, alg) in (("mma", FULL_LD_MMA, :mma), ("ccsaq", FULL_LD_CCSAQ, :ccsaq))
        CURRENT[] = p
        dumpdir = get(ENV, "CPARITY_DUMP", "")
        DUMP[] = isempty(dumpdir) ? nothing : open(joinpath(mkpath(dumpdir), "$(mode)_$(p.name)_$(alg_name).txt"), "w")
        TRACE[] = SHA2_256_CTX()
        NCALLS[] = 0
        t0 = time()
        ret, minf, x = if mode == "full"
            run_full(p, full_alg)
        else
            dual = mode == "mma" ? Base.invokelatest(() -> Main.Mmaccsa.NLOPT_LD_MMA) :
                                   Base.invokelatest(() -> Main.Mmaccsa.NLOPT_LD_LBFGS)
            Base.invokelatest(run_standalone, p, alg, dual)
        end
        println(stderr, "[", mode, "] ", p.name, " ", alg_name, " ret=", ret, " ncalls=", NCALLS[],
                " ", round(time() - t0; digits=2), " s")
        DUMP[] === nothing || close(DUMP[])
        trace = bytes2hex(SHA.digest!(TRACE[]))
        println(DATA_PREFIX, join((p.name, alg_name, ret, hexbits(minf), NCALLS[], trace,
                                   join(hexbits.(x), ";")), ","))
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

relx(a, b) = maximum(abs.(a .- b) ./ max.(1.0, abs.(b)))

function main()
    isfile(FULL_NLOPT) || error("full NLopt library not found at $FULL_NLOPT")
    outdir = get(ENV, "CPARITY_OUTDIR", mktempdir())
    mkpath(outdir)
    function runmode(m)
        path = joinpath(outdir, "emit_$m.txt")
        if get(ENV, "CPARITY_REUSE", "") == "1" && isfile(path)
            return read(path, String)
        end
        out = read(pipeline(`$(Base.julia_cmd()) --startup-file=no $(PROGRAM_FILE) --emit $m`;
                            stderr=joinpath(outdir, "emit_$m.stderr")), String)
        write(path, out)
        return out
    end
    full, mma, lbfgs = parse_emit(runmode("full")), parse_emit(runmode("mma")), parse_emit(runmode("lbfgs"))

    println("case                  alg    | full: ret ncalls minf              | mma: bitwise | lbfgs: ret ncalls  trace==  max rel|dx|  |dminf|")
    lbfgs_differs = 0
    for key in sort!(collect(keys(full)))
        F, A, L = full[key], mma[key], lbfgs[key]
        bitwise = A.ret == F.ret && A.ncalls == F.ncalls && A.trace == F.trace &&
                  reinterpret(UInt64, A.minf) == reinterpret(UInt64, F.minf) &&
                  reinterpret.(UInt64, A.x) == reinterpret.(UInt64, F.x)
        ldiff = L.trace != F.trace
        lbfgs_differs += ldiff
        println(rpad(key[1], 22), rpad(key[2], 7), "| ", lpad(F.ret, 3), " ", lpad(F.ncalls, 5), " ", rpad(repr(F.minf), 22),
                "| ", rpad(bitwise ? "IDENTICAL" : "DIFFERS", 12),
                " | ", lpad(L.ret, 3), " ", lpad(L.ncalls, 5), "  ", rpad(!ldiff, 6),
                " ", rpad(string(round(relx(L.x, F.x); sigdigits=3)), 10), " ", round(abs(L.minf - F.minf); sigdigits=3))
    end

    @testset "constrained parity vs upstream NLopt (MMA dual)" begin
        @test keys(full) == keys(mma) == keys(lbfgs)
        @test length(full) == 2 * length(PROBLEMS)
        for key in sort!(collect(keys(full)))
            F, A = full[key], mma[key]
            @test F.ret > 0                       # the reference itself succeeded
            @test A.ret == F.ret
            @test A.ncalls == F.ncalls
            @test A.trace == F.trace               # same points, same values, same order
            @test reinterpret(UInt64, A.minf) == reinterpret(UInt64, F.minf)
            @test reinterpret.(UInt64, A.x) == reinterpret.(UInt64, F.x)
        end
    end
    @testset "negative control: LBFGS dual is visible to this test" begin
        # If no case separated the LBFGS dual from upstream, the test above
        # would not be able to tell dual solvers apart.
        @test lbfgs_differs >= 1
    end
end

if length(ARGS) == 2 && ARGS[1] == "--emit"
    emit(ARGS[2])
else
    main()
end
