include("Mmaccsa.jl")
using .Mmaccsa
using Test

function rosenbrock(n::Cuint, x_ptr::Ptr{Cdouble}, grad_ptr::Ptr{Cdouble}, data::Ptr{Cvoid})::Cdouble
    x = unsafe_wrap(Array, x_ptr, n)
    a = x[2] - x[1]^2
    b = 1.0 - x[1]
    if grad_ptr != C_NULL
        grad = unsafe_wrap(Array, grad_ptr, n)
        grad[1] = -400.0 * a * x[1] - 2.0 * b
        grad[2] = 200.0 * a
    end
    return 100.0 * a^2 + b^2
end

function mccormic(n::Cuint, x_ptr::Ptr{Cdouble}, grad_ptr::Ptr{Cdouble}, data::Ptr{Cvoid})::Cdouble
    x = unsafe_wrap(Array, x_ptr, n)
    a = x[1] + x[2]
    b = x[1] - x[2]
    if grad_ptr != C_NULL
        grad = unsafe_wrap(Array, grad_ptr, n)
        grad[1] = cos(a) + 2*b - 1.5
        grad[2] = cos(a) - 2*b + 2.5
    end
    return sin(a) + b^2 - 1.5*x[1] + 2.5*x[2] + 1.0
end

function boxbetts(n::Cuint, x_ptr::Ptr{Cdouble}, grad_ptr::Ptr{Cdouble}, data::Ptr{Cvoid})::Cdouble
    x = unsafe_wrap(Array, x_ptr, n)
    f = 0.0
    if grad_ptr != C_NULL
        grad = unsafe_wrap(Array, grad_ptr, n)
        fill!(grad, 0.0)
    end
    for i in 1:10
        e0 = exp(-0.1 * i * x[1])
        e1 = exp(-0.1 * i * x[2])
        e2 = exp(-0.1 * i) - exp(-1.0 * i)
        g = e0 - e1 - e2 * x[3]
        f += g^2
        if grad_ptr != C_NULL
            grad = unsafe_wrap(Array, grad_ptr, n)
            grad[1] += 2.0 * g * (-0.1 * i * e0)
            grad[2] += 2.0 * g * (0.1 * i * e1)
            grad[3] -= 2.0 * g * e2
        end
    end
    return f
end

function paviani(n::Cuint, x_ptr::Ptr{Cdouble}, grad_ptr::Ptr{Cdouble}, data::Ptr{Cvoid})::Cdouble
    x = unsafe_wrap(Array, x_ptr, n)
    f = 0.0
    prod = 1.0
    if grad_ptr != C_NULL
        grad = unsafe_wrap(Array, grad_ptr, n)
        for i in 1:10
            grad[i] = 0.0
        end
    end
    for i in 1:10
        ln1 = log(x[i] - 2.0)
        ln2 = log(10.0 - x[i])
        f += ln1^2 + ln2^2
        if grad_ptr != C_NULL
            grad = unsafe_wrap(Array, grad_ptr, n)
            grad[i] += 2*ln1/(x[i]-2.0) - 2*ln2/(10.0-x[i])
        end
        prod *= x[i]
    end
    prod_pow = prod^0.2
    f -= prod_pow
    if grad_ptr != C_NULL
        grad = unsafe_wrap(Array, grad_ptr, n)
        for i in 1:10
            grad[i] -= 0.2*prod_pow/x[i]
        end
    end
    return f
end

function grosenbrock(n::Cuint, x_ptr::Ptr{Cdouble}, grad_ptr::Ptr{Cdouble}, data::Ptr{Cvoid})::Cdouble
    x = unsafe_wrap(Array, x_ptr, n)
    f = 0.0
    if grad_ptr != C_NULL
        grad = unsafe_wrap(Array, grad_ptr, n)
        fill!(grad, 0.0)
    end
    for i in 1:(Int(n)-1)
        a = x[i + 1] - x[i]^2
        b = 1.0 - x[i]
        if grad_ptr != C_NULL
            grad = unsafe_wrap(Array, grad_ptr, n)
            grad[i] += -400.0 * a * x[i] - 2.0 * b
            grad[i + 1] += 200.0 * a
        end
        f += 100.0 * a^2 + b^2
    end
    return f
end

function goldsteinprice(n::Cuint, x_ptr::Ptr{Cdouble}, grad_ptr::Ptr{Cdouble}, data::Ptr{Cvoid})::Cdouble
    x = unsafe_wrap(Array, x_ptr, n)
    x0, x1 = x[1], x[2]
    a1 = x0 + x1 + 1.0
    a12 = a1^2
    a2 = 19.0 - 14.0*x0 + 3.0*x0^2 - 14.0*x1 + 6.0*x0*x1 + 3.0*x1^2
    b1 = 2.0*x0 - 3.0*x1
    b12 = b1^2
    b2 = 18.0 - 32.0*x0 + 12.0*x0^2 + 48.0*x1 - 36.0*x0*x1 + 27.0*x1^2
    if grad_ptr != C_NULL
        grad = unsafe_wrap(Array, grad_ptr, n)
        grad[1] = (1 + a12*a2) * (2*b1*2*b2 + b12*(-32 + 24*x0 - 36*x1)) +
                  (2*a1*a2 + a12*(-14 + 6*x0 + 6*x1)) * (30 + b12*b2)
        grad[2] = (1 + a12*a2) * (2*b1*(-3)*b2 + b12*(48 - 36*x0 + 54*x1)) +
                  (2*a1*a2 + a12*(-14 + 6*x0 + 6*x1)) * (30 + b12*b2)
    end
    return (1 + a12*a2) * (30 + b12*b2)
end

function convexcosh(n::Cuint, x_ptr::Ptr{Cdouble}, grad_ptr::Ptr{Cdouble}, data::Ptr{Cvoid})::Cdouble
    x = unsafe_wrap(Array, x_ptr, n)
    f = 1.0
    for i in 1:Int(n)
        f *= cosh((x[i] - (i - 1)) * i)
    end
    if grad_ptr != C_NULL
        grad = unsafe_wrap(Array, grad_ptr, n)
        for i in 1:Int(n)
            grad[i] = f * tanh((x[i] - (i - 1)) * i) * i
        end
    end
    return f
end

const ROSENBROCK_C = @cfunction(rosenbrock, Cdouble, (Cuint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}))
const MCCORMIC_C = @cfunction(mccormic, Cdouble, (Cuint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}))
const BOXBETTS_C = @cfunction(boxbetts, Cdouble, (Cuint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}))
const PAVIANI_C = @cfunction(paviani, Cdouble, (Cuint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}))
const GROSENBROCK_C = @cfunction(grosenbrock, Cdouble, (Cuint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}))
const GOLDSTEINPRICE_C = @cfunction(goldsteinprice, Cdouble, (Cuint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}))
const CONVEXCOSH_C = @cfunction(convexcosh, Cdouble, (Cuint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}))

struct UpstreamCase
    name::String
    f::Ptr{Cvoid}
    lb::Vector{Float64}
    ub::Vector{Float64}
    x0::Vector{Float64}
    target::Float64
    required_improvement::Float64
    maxeval::Int
end

function eval_case(f::Ptr{Cvoid}, x::Vector{Float64})
    ccall(f, Cdouble, (Cuint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}),
          length(x), x, C_NULL, C_NULL)
end

function run_case(case::UpstreamCase, algorithm::Symbol)
    x = copy(case.x0)
    stop, nevals = Mmaccsa.make_stop(length(x), case.maxeval)
    dual_opt = Mmaccsa.nlopt_create(Mmaccsa.NLOPT_LD_LBFGS, 0)
    state = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve nevals try
        if algorithm === :mma
            return Mmaccsa.mma_minimize(length(x), case.f, C_NULL, 0,
                                        Ptr{Mmaccsa.nlopt_constraint}(C_NULL),
                                        copy(case.lb), copy(case.ub), x, stop, dual_opt, state)
        elseif algorithm === :ccsaq
            return Mmaccsa.ccsa_quadratic_minimize(length(x), case.f, C_NULL, 0,
                                                   Ptr{Mmaccsa.nlopt_constraint}(C_NULL),
                                                   copy(case.lb), copy(case.ub), x, stop, dual_opt, state)
        else
            error("unknown algorithm: $algorithm")
        end
    finally
        Mmaccsa.free_state!(state)
        Mmaccsa.nlopt_destroy(dual_opt)
    end
end

const CASES = UpstreamCase[
    UpstreamCase("Rosenbrock", ROSENBROCK_C, [-2.0, -2.0], [2.0, 2.0], [0.0, 0.0], 0.0, 0.05, 500),
    UpstreamCase("McCormick", MCCORMIC_C, [-1.5, -3.0], [4.0, 4.0], [-0.5, -1.5], -1.91322295, 0.001, 500),
    UpstreamCase("Box-Betts", BOXBETTS_C, [0.9, 9.0, 0.9], [1.2, 11.2, 1.2], [1.1, 10.7, 1.1], 0.0, 1e-6, 500),
    UpstreamCase("Paviani", PAVIANI_C, fill(2.001, 10), fill(9.999, 10), fill(9.0, 10), -45.7784697, 0.1, 500),
    UpstreamCase("Generalized Rosenbrock", GROSENBROCK_C, fill(-30.0, 30), fill(30.0, 30), fill(0.9, 30), 0.0, 0.1, 500),
    UpstreamCase("Goldstein-Price", GOLDSTEINPRICE_C, [-2.0, -2.0], [2.0, 2.0], [0.1, -0.9], 3.0, 0.1, 500),
    UpstreamCase("Convex cosh", CONVEXCOSH_C, [-1.0, 0.0, 0.0, 0.0, 0.0], [2.0, 3.0, 6.0, 7.0, 8.0], [0.2, 1.1, 2.1, 2.9, 4.1], 1.0, 0.01, 500),
]

@testset "NLopt inherited bounded gradient cases" begin
    for case in CASES, algorithm in (:mma, :ccsaq)
        initial = eval_case(case.f, copy(case.x0))
        ret, minf, x = run_case(case, algorithm)

        @test ret > 0
        @test isfinite(minf)
        @test all(case.lb .- 1e-10 .<= x .<= case.ub .+ 1e-10)
        @test minf <= initial - case.required_improvement ||
              minf <= case.target + max(1e-5, 0.05 * max(1.0, abs(case.target)))
    end
end

