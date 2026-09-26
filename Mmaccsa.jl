module Mmaccsa

using Libdl

export NLOPT_LD_LBFGS, NLOPT_LD_MMA, ccsa_quadratic_minimize, free_state!, make_stop,
       mma_minimize, nlopt_create, nlopt_destroy, nlopt_stopping,
       nlopt_constraint, load_state, save_state

struct nlopt_stopping
    n::Cuint
    minf_max::Cdouble
    ftol_rel::Cdouble
    ftol_abs::Cdouble
    xtol_rel::Cdouble
    xtol_abs::Ptr{Cdouble}
    x_weights::Ptr{Cdouble}
    nevals_p::Ptr{Cint}
    maxeval::Cint
    maxtime::Cdouble
    start::Cdouble
    force_stop::Ptr{Cint}
    stop_msg::Ptr{Ptr{Cchar}}
end

struct nlopt_constraint
    m::Cuint
    f::Ptr{Cvoid}
    mf::Ptr{Cvoid}
    pre::Ptr{Cvoid}
    f_data::Ptr{Cvoid}
    tol::Ptr{Cdouble}
end

const libmmaccsa = joinpath(@__DIR__, "build", "libmmaccsa." * Libdl.dlext)
const NLOPT_LD_LBFGS = 11
const NLOPT_LD_MMA = 24

function nlopt_create(algorithm::Integer, n::Integer)
    return ccall((:nlopt_create, libmmaccsa), Ptr{Cvoid}, (Cint, Cuint), algorithm, n)
end

function nlopt_destroy(opt::Ptr{Cvoid})
    opt == C_NULL && return nothing
    ccall((:nlopt_destroy, libmmaccsa), Cvoid, (Ptr{Cvoid},), opt)
    return nothing
end

function make_stop(n::Integer, maxeval::Integer; minf_max=-Inf,
                   ftol_rel=0.0, ftol_abs=0.0, xtol_rel=0.0)
    nevals = Ref{Cint}(0)
    stop = Ref(nlopt_stopping(
        n, minf_max, ftol_rel, ftol_abs, xtol_rel, C_NULL, C_NULL,
        Base.unsafe_convert(Ptr{Cint}, nevals), maxeval,
        0.0, 0.0, C_NULL, C_NULL
    ))
    return stop, nevals
end

function free_state!(checkpoint_state::Base.RefValue{Ptr{Cvoid}})
    checkpoint_state[] == C_NULL && return nothing
    ccall((:mma_state_free, libmmaccsa), Cvoid, (Ptr{Cvoid},), checkpoint_state[])
    checkpoint_state[] = C_NULL
    return nothing
end

function save_state(path::AbstractString, checkpoint_state::Base.RefValue{Ptr{Cvoid}})
    checkpoint_state[] == C_NULL && error("cannot save null checkpoint state")
    nbytes = Ref{Csize_t}(0)
    ret = ccall((:mma_state_serialized_size, libmmaccsa), Cint,
                (Ptr{Cvoid}, Ref{Csize_t}), checkpoint_state[], nbytes)
    ret < 0 && error("failed to size checkpoint state: $ret")

    bytes = Vector{UInt8}(undef, Int(nbytes[]))
    ret = ccall((:mma_state_serialize, libmmaccsa), Cint,
                (Ptr{Cvoid}, Ptr{UInt8}, Csize_t),
                checkpoint_state[], bytes, nbytes[])
    ret < 0 && error("failed to serialize checkpoint state: $ret")

    open(path, "w") do io
        write(io, bytes)
    end
    return path
end

function load_state(path::AbstractString)::Base.RefValue{Ptr{Cvoid}}
    bytes = read(path)
    checkpoint_state = Ref{Ptr{Cvoid}}(C_NULL)
    ret = ccall((:mma_state_deserialize, libmmaccsa), Cint,
                (Ptr{UInt8}, Csize_t, Ref{Ptr{Cvoid}}),
                bytes, length(bytes), checkpoint_state)
    ret < 0 && error("failed to deserialize checkpoint state: $ret")
    return checkpoint_state
end

function mma_minimize(
    n::Integer, f::Ptr{Cvoid}, f_data::Ptr{Cvoid},
    m::Integer, fc::Ptr{nlopt_constraint},
    lb::Vector{Float64}, ub::Vector{Float64},
    x::Vector{Float64},
    stop::Ref{nlopt_stopping},
    dual_opt::Ptr{Cvoid},
    checkpoint_state::Ref{Ptr{Cvoid}};
    inner_maxeval::Integer=0,
    verbose::Integer=0,
    rho_init::Float64=1.0,
    sigma_init::Ptr{Cdouble}=Ptr{Cdouble}(C_NULL),
    checkpoint_callback::Ptr{Cvoid}=Ptr{Cvoid}(C_NULL),
    checkpoint_data::Ptr{Cvoid}=Ptr{Cvoid}(C_NULL)
)
    minf = Ref{Float64}(0.0)
    
    ret = ccall(
        (:mma_minimize, libmmaccsa),
        Cint,
        (Cuint, Ptr{Cvoid}, Ptr{Cvoid},
         Cuint, Ptr{nlopt_constraint},
         Ptr{Cdouble}, Ptr{Cdouble},
         Ptr{Cdouble},
         Ptr{Cdouble},
         Ref{nlopt_stopping},
         Ptr{Cvoid}, Cint, Cuint, Cdouble, Ptr{Cdouble}, Ref{Ptr{Cvoid}},
         Ptr{Cvoid}, Ptr{Cvoid}),
        n, f, f_data,
        m, fc,
        lb, ub,
        x,
        minf,
        stop,
        dual_opt, inner_maxeval, verbose, rho_init, sigma_init, checkpoint_state,
        checkpoint_callback, checkpoint_data
    )
    
    return ret, minf[], x
end

function ccsa_quadratic_minimize(
    n::Integer, f::Ptr{Cvoid}, f_data::Ptr{Cvoid},
    m::Integer, fc::Ptr{nlopt_constraint},
    lb::Vector{Float64}, ub::Vector{Float64},
    x::Vector{Float64},
    stop::Ref{nlopt_stopping},
    dual_opt::Ptr{Cvoid},
    checkpoint_state::Ref{Ptr{Cvoid}};
    pre::Ptr{Cvoid}=C_NULL,
    inner_maxeval::Integer=0,
    verbose::Integer=0,
    rho_init::Float64=1.0,
    sigma_init::Ptr{Cdouble}=Ptr{Cdouble}(C_NULL),
    checkpoint_callback::Ptr{Cvoid}=Ptr{Cvoid}(C_NULL),
    checkpoint_data::Ptr{Cvoid}=Ptr{Cvoid}(C_NULL)
)
    minf = Ref{Float64}(0.0)
    
    ret = ccall(
        (:ccsa_quadratic_minimize, libmmaccsa),
        Cint,
        (Cuint, Ptr{Cvoid}, Ptr{Cvoid},
         Cuint, Ptr{nlopt_constraint},
         Ptr{Cvoid},
         Ptr{Cdouble}, Ptr{Cdouble},
         Ptr{Cdouble},
         Ptr{Cdouble},
         Ref{nlopt_stopping},
         Ptr{Cvoid}, Cint, Cuint, Cdouble, Ptr{Cdouble}, Ref{Ptr{Cvoid}},
         Ptr{Cvoid}, Ptr{Cvoid}),
        n, f, f_data,
        m, fc,
        pre,
        lb, ub,
        x,
        minf,
        stop,
        dual_opt, inner_maxeval, verbose, rho_init, sigma_init, checkpoint_state,
        checkpoint_callback, checkpoint_data
    )
    
    return ret, minf[], x
end

end # module
