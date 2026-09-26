include("Mmaccsa.jl")
using .Mmaccsa
using Test

const X0 = [-1.2, 1.0]

function quadratic(n::Cuint, x_ptr::Ptr{Cdouble}, grad_ptr::Ptr{Cdouble}, data::Ptr{Cvoid})::Cdouble
    x = unsafe_wrap(Array, x_ptr, n)
    if grad_ptr != C_NULL
        grad = unsafe_wrap(Array, grad_ptr, n)
        grad[1] = 2.0 * (x[1] - 0.25)
        grad[2] = 2.0 * (x[2] + 0.5)
    end
    return (x[1] - 0.25)^2 + (x[2] + 0.5)^2
end

const QUADRATIC_C = @cfunction(quadratic, Cdouble, (Cuint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}))

function run_algorithm(algorithm::Symbol, x0::Vector{Float64}, maxeval::Integer;
                       state_ref=Ref{Ptr{Cvoid}}(C_NULL))
    x = copy(x0)
    lb = fill(-2.0, length(x))
    ub = fill(2.0, length(x))
    stop, nevals = Mmaccsa.make_stop(length(x), maxeval)
    dual_opt = Mmaccsa.nlopt_create(Mmaccsa.NLOPT_LD_LBFGS, 0)
    GC.@preserve nevals try
        if algorithm === :mma
            return Mmaccsa.mma_minimize(length(x), QUADRATIC_C, C_NULL, 0,
                                        Ptr{Mmaccsa.nlopt_constraint}(C_NULL),
                                        lb, ub, x, stop, dual_opt, state_ref)
        elseif algorithm === :ccsaq
            return Mmaccsa.ccsa_quadratic_minimize(length(x), QUADRATIC_C, C_NULL, 0,
                                                   Ptr{Mmaccsa.nlopt_constraint}(C_NULL),
                                                   lb, ub, x, stop, dual_opt, state_ref)
        else
            error("unknown algorithm: $algorithm")
        end
    finally
        Mmaccsa.nlopt_destroy(dual_opt)
    end
end

function write_vector(path::AbstractString, values)
    write(path, join(values, ","))
end

function read_vector(path::AbstractString)
    parse.(Float64, split(read(path, String), ","))
end

function write_result(path::AbstractString, minf::Float64, x::Vector{Float64})
    write_vector(path, vcat([minf], x))
end

function read_result(path::AbstractString)
    values = read_vector(path)
    return values[1], values[2:end]
end

function child_write(algorithm::Symbol, checkpoint_path::String, x_path::String)
    state = Ref{Ptr{Cvoid}}(C_NULL)
    try
        _, _, x = run_algorithm(algorithm, X0, 12; state_ref=state)
        Mmaccsa.save_state(checkpoint_path, state)
        write_vector(x_path, x)
    finally
        Mmaccsa.free_state!(state)
    end
end

function child_resume(algorithm::Symbol, checkpoint_path::String, x_path::String, result_path::String)
    state = Mmaccsa.load_state(checkpoint_path)
    try
        x0 = read_vector(x_path)
        _, minf, x = run_algorithm(algorithm, x0, 28; state_ref=state)
        write_result(result_path, minf, x)
    finally
        Mmaccsa.free_state!(state)
    end
end

function process_roundtrip(algorithm::Symbol)
    full_state = Ref{Ptr{Cvoid}}(C_NULL)
    _, full_minf, full_x = run_algorithm(algorithm, X0, 40; state_ref=full_state)
    Mmaccsa.free_state!(full_state)

    mktempdir() do dir
        checkpoint_path = joinpath(dir, "$(algorithm).checkpoint")
        x_path = joinpath(dir, "$(algorithm).x")
        result_path = joinpath(dir, "$(algorithm).result")

        run(`$(Base.julia_cmd()) --startup-file=no $(PROGRAM_FILE) --write $(String(algorithm)) $checkpoint_path $x_path`)
        run(`$(Base.julia_cmd()) --startup-file=no $(PROGRAM_FILE) --resume $(String(algorithm)) $checkpoint_path $x_path $result_path`)

        disk_minf, disk_x = read_result(result_path)
        @test full_minf ≈ disk_minf atol=1e-10 rtol=1e-10
        @test full_x ≈ disk_x atol=1e-10 rtol=1e-10
    end
end

if !isempty(ARGS) && ARGS[1] == "--write"
    child_write(Symbol(ARGS[2]), ARGS[3], ARGS[4])
elseif !isempty(ARGS) && ARGS[1] == "--resume"
    child_resume(Symbol(ARGS[2]), ARGS[3], ARGS[4], ARGS[5])
else
    @testset "process disk checkpoint resume" begin
        process_roundtrip(:mma)
        process_roundtrip(:ccsaq)
    end
end
