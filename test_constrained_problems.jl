# Constrained test problems and C callbacks with an evaluation trace, shared by
# test_constrained_parity.jl and test_process_checkpoint_constrained.jl.
# Needs `using SHA` in the including file.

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

