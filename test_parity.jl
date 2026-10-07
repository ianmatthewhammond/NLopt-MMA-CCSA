using Test

const FULL_NLOPT = get(ENV, "FULL_NLOPT_LIB", "")
isempty(FULL_NLOPT) && error("Set FULL_NLOPT_LIB to a separately built full NLopt shared library before running parity tests.")
isfile(FULL_NLOPT) || error("FULL_NLOPT_LIB does not name an existing shared library: $FULL_NLOPT")
const FULL_LD_MMA = 24
const FULL_LD_CCSAQ = 41
const DATA_PREFIX = "PARITY_DATA,"

function emit_results(mode::String)
    include(joinpath(@__DIR__, "test_upstream.jl"))

    function run_full(case, alg::Int)
        x = copy(case.x0)
        minf = Ref{Cdouble}(0.0)
        opt = ccall((:nlopt_create, FULL_NLOPT), Ptr{Cvoid}, (Cint, Cuint), alg, length(x))
        opt == C_NULL && error("failed to create full NLopt optimizer")
        try
            ccall((:nlopt_set_min_objective, FULL_NLOPT), Cint,
                  (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}), opt, case.f, C_NULL)
            ccall((:nlopt_set_lower_bounds, FULL_NLOPT), Cint,
                  (Ptr{Cvoid}, Ptr{Cdouble}), opt, case.lb)
            ccall((:nlopt_set_upper_bounds, FULL_NLOPT), Cint,
                  (Ptr{Cvoid}, Ptr{Cdouble}), opt, case.ub)
            ccall((:nlopt_set_maxeval, FULL_NLOPT), Cint,
                  (Ptr{Cvoid}, Cint), opt, case.maxeval)
            ret = ccall((:nlopt_optimize, FULL_NLOPT), Cint,
                        (Ptr{Cvoid}, Ptr{Cdouble}, Ref{Cdouble}), opt, x, minf)
            return ret, minf[], x
        finally
            ccall((:nlopt_destroy, FULL_NLOPT), Cvoid, (Ptr{Cvoid},), opt)
        end
    end

    function run_standalone(case, alg::Symbol)
        x = copy(case.x0)
        stop, nevals = Base.invokelatest(Main.Mmaccsa.make_stop, length(x), case.maxeval)
        dual_opt = Base.invokelatest(Main.Mmaccsa.nlopt_create, Main.Mmaccsa.NLOPT_LD_LBFGS, 0)
        state = Ref{Ptr{Cvoid}}(C_NULL)
        GC.@preserve nevals try
            if alg === :mma
                return Base.invokelatest(
                    Main.Mmaccsa.mma_minimize,
                    length(x), case.f, C_NULL, 0,
                    Ptr{Main.Mmaccsa.nlopt_constraint}(C_NULL),
                    copy(case.lb), copy(case.ub), x, stop, dual_opt, state
                )
            else
                return Base.invokelatest(
                    Main.Mmaccsa.ccsa_quadratic_minimize,
                    length(x), case.f, C_NULL, 0,
                    Ptr{Main.Mmaccsa.nlopt_constraint}(C_NULL),
                    copy(case.lb), copy(case.ub), x, stop, dual_opt, state
                )
            end
        finally
            Base.invokelatest(Main.Mmaccsa.free_state!, state)
            Base.invokelatest(Main.Mmaccsa.nlopt_destroy, dual_opt)
        end
    end

    for case in Main.CASES
        for (alg_name, full_alg, standalone_alg) in
            (("mma", FULL_LD_MMA, :mma), ("ccsaq", FULL_LD_CCSAQ, :ccsaq))
            ret, minf, x = mode == "full" ? run_full(case, full_alg) :
                                             run_standalone(case, standalone_alg)
            println(DATA_PREFIX, join((case.name, alg_name, ret, minf, join(x, ";")), ","))
        end
    end
end

function parse_results(output::String)
    results = Dict{Tuple{String,String},Tuple{Int,Float64,Vector{Float64}}}()
    for line in split(output, '\n')
        startswith(line, DATA_PREFIX) || continue
        fields = split(line[length(DATA_PREFIX)+1:end], ",")
        name, alg = fields[1], fields[2]
        ret = parse(Int, fields[3])
        minf = parse(Float64, fields[4])
        x = parse.(Float64, split(fields[5], ";"))
        results[(name, alg)] = (ret, minf, x)
    end
    return results
end

if length(ARGS) == 2 && ARGS[1] == "--emit"
    emit_results(ARGS[2])
else
    isfile(FULL_NLOPT) || error("full NLopt library not found at $FULL_NLOPT")

    full_output = read(`$(Base.julia_cmd()) --startup-file=no $(PROGRAM_FILE) --emit full`, String)
    standalone_output = read(`$(Base.julia_cmd()) --startup-file=no $(PROGRAM_FILE) --emit standalone`, String)
    full = parse_results(full_output)
    standalone = parse_results(standalone_output)

    @testset "full NLopt parity" begin
        @test keys(full) == keys(standalone)
        for key in sort!(collect(keys(full)))
            full_ret, full_minf, full_x = full[key]
            standalone_ret, standalone_minf, standalone_x = standalone[key]
            @test standalone_ret == full_ret
            @test standalone_minf ≈ full_minf atol=2e-3 rtol=2e-3
            @test standalone_x ≈ full_x atol=2e-2 rtol=2e-2
        end
    end
end
