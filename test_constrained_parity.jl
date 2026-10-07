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

const FULL_NLOPT = get(ENV, "FULL_NLOPT_LIB", "")
isempty(FULL_NLOPT) && error("Set FULL_NLOPT_LIB to a separately built full NLopt shared library before running parity tests.")
isfile(FULL_NLOPT) || error("FULL_NLOPT_LIB does not name an existing shared library: $FULL_NLOPT")
const FULL_LD_MMA = 24
const FULL_LD_CCSAQ = 41
const DATA_PREFIX = "CPARITY,"

include(joinpath(@__DIR__, "test_constrained_problems.jl"))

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
