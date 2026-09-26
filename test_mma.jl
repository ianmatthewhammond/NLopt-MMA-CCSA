include("Mmaccsa.jl")
using .Mmaccsa
using Test

const NLOPT_INVALID_ARGS = -2

function quadratic(n::Cuint, x_ptr::Ptr{Cdouble}, grad_ptr::Ptr{Cdouble}, data::Ptr{Cvoid})::Cdouble
    x = unsafe_wrap(Array, x_ptr, n)
    if grad_ptr != C_NULL
        grad = unsafe_wrap(Array, grad_ptr, n)
        grad[1] = 2.0 * (x[1] - 0.25)
        grad[2] = 2.0 * (x[2] + 0.5)
    end
    return (x[1] - 0.25)^2 + (x[2] + 0.5)^2
end

function linear_constraint(n::Cuint, x_ptr::Ptr{Cdouble}, grad_ptr::Ptr{Cdouble}, data::Ptr{Cvoid})::Cdouble
    x = unsafe_wrap(Array, x_ptr, n)
    if grad_ptr != C_NULL
        grad = unsafe_wrap(Array, grad_ptr, n)
        grad[1] = 1.0
        grad[2] = 1.0
    end
    return x[1] + x[2] - 0.25
end

const QUADRATIC_C = @cfunction(quadratic, Cdouble, (Cuint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}))
const CONSTRAINT_C = @cfunction(linear_constraint, Cdouble, (Cuint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}))

const NLOPT_MAXEVAL_REACHED = 5
const COUNTING_EVALS = Ref(0)

function counting_quadratic(n::Cuint, x_ptr::Ptr{Cdouble}, grad_ptr::Ptr{Cdouble}, data::Ptr{Cvoid})::Cdouble
    COUNTING_EVALS[] += 1
    return quadratic(n, x_ptr, grad_ptr, data)
end

const COUNTING_QUADRATIC_C = @cfunction(counting_quadratic, Cdouble, (Cuint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}))

function run_algorithm(algorithm::Symbol, x0::Vector{Float64}, maxeval::Integer;
                       state_ref=Ref{Ptr{Cvoid}}(C_NULL),
                       fc_ptr=Ptr{Mmaccsa.nlopt_constraint}(C_NULL),
                       m::Integer=0)
    x = copy(x0)
    lb = fill(-2.0, length(x))
    ub = fill(2.0, length(x))
    stop, nevals = Mmaccsa.make_stop(length(x), maxeval)
    dual_opt = Mmaccsa.nlopt_create(Mmaccsa.NLOPT_LD_LBFGS, m)
    GC.@preserve nevals try
        if algorithm === :mma
            return Mmaccsa.mma_minimize(length(x), QUADRATIC_C, C_NULL, m, fc_ptr, lb, ub, x, stop, dual_opt, state_ref)
        elseif algorithm === :ccsaq
            return Mmaccsa.ccsa_quadratic_minimize(length(x), QUADRATIC_C, C_NULL, m, fc_ptr, lb, ub, x, stop, dual_opt, state_ref)
        else
            error("unknown algorithm: $algorithm")
        end
    finally
        Mmaccsa.nlopt_destroy(dual_opt)
    end
end

function run_counted(algorithm::Symbol, x0::Vector{Float64}, maxeval::Integer;
                     state_ref=Ref{Ptr{Cvoid}}(C_NULL),
                     rho_init::Float64=1e-48)
    x = copy(x0)
    lb = fill(-2.0, length(x))
    ub = fill(2.0, length(x))
    stop, nevals = Mmaccsa.make_stop(length(x), maxeval)
    dual_opt = Mmaccsa.nlopt_create(Mmaccsa.NLOPT_LD_LBFGS, 0)
    COUNTING_EVALS[] = 0
    GC.@preserve nevals try
        ret, minf, xret = if algorithm === :mma
            Mmaccsa.mma_minimize(length(x), COUNTING_QUADRATIC_C, C_NULL, 0,
                Ptr{Mmaccsa.nlopt_constraint}(C_NULL), lb, ub, x, stop,
                dual_opt, state_ref; rho_init)
        elseif algorithm === :ccsaq
            Mmaccsa.ccsa_quadratic_minimize(length(x), COUNTING_QUADRATIC_C, C_NULL, 0,
                Ptr{Mmaccsa.nlopt_constraint}(C_NULL), lb, ub, x, stop,
                dual_opt, state_ref; rho_init)
        else
            error("unknown algorithm: $algorithm")
        end
        return (; ret, minf, x=xret, nevals=Int(nevals[]), callbacks=COUNTING_EVALS[])
    finally
        Mmaccsa.nlopt_destroy(dual_opt)
    end
end

function hard_maxeval()
    for algorithm in (:mma, :ccsaq)
        state = Ref{Ptr{Cvoid}}(C_NULL)
        try
            result = run_counted(algorithm, [-1.2, 1.0], 2; state_ref=state)
            @test result.ret == NLOPT_MAXEVAL_REACHED
            @test result.nevals == 2
            @test result.callbacks == 2
        finally
            Mmaccsa.free_state!(state)
        end
    end
end

function resume_hard_maxeval()
    for algorithm in (:mma, :ccsaq)
        state = Ref{Ptr{Cvoid}}(C_NULL)
        phase1 = run_counted(algorithm, [-1.2, 1.0], 12; state_ref=state, rho_init=1.0)
        mktempdir() do dir
            path = joinpath(dir, "$(algorithm)_checkpoint.bin")
            Mmaccsa.save_state(path, state)
            Mmaccsa.free_state!(state)

            loaded = Mmaccsa.load_state(path)
            try
                phase2 = run_counted(algorithm, phase1.x, 7; state_ref=loaded)
                @test phase2.ret == NLOPT_MAXEVAL_REACHED
                @test phase2.nevals == 7
                @test phase2.callbacks == 7
            finally
                Mmaccsa.free_state!(loaded)
            end
        end
    end
end

function compare_split(algorithm::Symbol)
    x0 = [-1.2, 1.0]

    full_state = Ref{Ptr{Cvoid}}(C_NULL)
    _, full_minf, full_x = run_algorithm(algorithm, x0, 40; state_ref=full_state)

    split_state = Ref{Ptr{Cvoid}}(C_NULL)
    _, _, split_x1 = run_algorithm(algorithm, x0, 12; state_ref=split_state)
    _, split_minf, split_x2 = run_algorithm(algorithm, split_x1, 28; state_ref=split_state)

    try
        @test split_state[] != C_NULL
        @test full_minf ≈ split_minf atol=1e-10 rtol=1e-10
        @test full_x ≈ split_x2 atol=1e-10 rtol=1e-10
    finally
        Mmaccsa.free_state!(full_state)
        Mmaccsa.free_state!(split_state)
    end
end

function constrained_smoke()
    tol = [0.0]
    constraints = [Mmaccsa.nlopt_constraint(1, CONSTRAINT_C, C_NULL, C_NULL, C_NULL, pointer(tol))]
    state = Ref{Ptr{Cvoid}}(C_NULL)

    GC.@preserve tol constraints begin
        fc_ptr = pointer(constraints)
        ret, minf, x = run_algorithm(:mma, [0.8, 0.8], 30; state_ref=state, fc_ptr=fc_ptr, m=1)
        try
            @test ret > 0
            @test isfinite(minf)
            @test all(-2.0 .<= x .<= 2.0)
            @test state[] != C_NULL
        finally
            Mmaccsa.free_state!(state)
        end
    end
end

function dimension_mismatch()
    state = Ref{Ptr{Cvoid}}(C_NULL)
    run_algorithm(:mma, [-1.2, 1.0], 2; state_ref=state)
    try
        ret, _, _ = run_algorithm(:mma, [-1.2, 1.0, 0.0], 2; state_ref=state)
        @test ret == NLOPT_INVALID_ARGS
    finally
        Mmaccsa.free_state!(state)
    end
end

function compare_disk_roundtrip(algorithm::Symbol)
    x0 = [-1.2, 1.0]

    full_state = Ref{Ptr{Cvoid}}(C_NULL)
    _, full_minf, full_x = run_algorithm(algorithm, x0, 40; state_ref=full_state)

    split_state = Ref{Ptr{Cvoid}}(C_NULL)
    _, _, split_x1 = run_algorithm(algorithm, x0, 12; state_ref=split_state)

    mktempdir() do dir
        path = joinpath(dir, "$(algorithm)_checkpoint.bin")
        Mmaccsa.save_state(path, split_state)
        Mmaccsa.free_state!(split_state)

        loaded_state = Mmaccsa.load_state(path)
        try
            @test loaded_state[] != C_NULL
            _, disk_minf, disk_x = run_algorithm(algorithm, split_x1, 28; state_ref=loaded_state)
            @test full_minf ≈ disk_minf atol=1e-10 rtol=1e-10
            @test full_x ≈ disk_x atol=1e-10 rtol=1e-10
        finally
            Mmaccsa.free_state!(loaded_state)
        end
    end

    Mmaccsa.free_state!(full_state)
end

function disk_failure_cases()
    mktempdir() do dir
        truncated = joinpath(dir, "truncated.bin")
        write(truncated, UInt8[0x4d, 0x4d, 0x41])
        @test_throws ErrorException Mmaccsa.load_state(truncated)

        corrupt = joinpath(dir, "corrupt.bin")
        write(corrupt, zeros(UInt8, 128))
        @test_throws ErrorException Mmaccsa.load_state(corrupt)
    end
end

function algorithm_mismatch_from_disk()
    state = Ref{Ptr{Cvoid}}(C_NULL)
    _, _, x = run_algorithm(:mma, [-1.2, 1.0], 4; state_ref=state)

    mktempdir() do dir
        path = joinpath(dir, "mma_checkpoint.bin")
        Mmaccsa.save_state(path, state)
        Mmaccsa.free_state!(state)

        loaded_state = Mmaccsa.load_state(path)
        try
            ret, _, _ = run_algorithm(:ccsaq, x, 2; state_ref=loaded_state)
            @test ret == NLOPT_INVALID_ARGS
        finally
            Mmaccsa.free_state!(loaded_state)
        end
    end
end

@testset "MMA/CCSAQ checkpointing" begin
    hard_maxeval()
    resume_hard_maxeval()
    compare_split(:mma)
    compare_split(:ccsaq)
    constrained_smoke()
    dimension_mismatch()
    compare_disk_roundtrip(:mma)
    compare_disk_roundtrip(:ccsaq)
    disk_failure_cases()
    algorithm_mismatch_from_disk()
end
