# Save in one process, resume in another, WITH constraints, and require the
# resumed run to be bit-identical to an uninterrupted one.
#
# The checkpoint is taken the way a long-running caller takes it: inside the
# checkpoint callback, i.e. at a committed outer iteration, not at process exit.
#
#   full    one process, N evaluations, checkpointing on (nothing written)
#   phase1  one process, K < N evaluations; the callback writes the state, the
#           committed x and the evaluation count at every commit (last one wins)
#   phase2  a new process loads that state and x and runs the remaining
#           N - nevals_commit evaluations
#
# The phase-2 evaluation trace must equal the tail of the full trace, and the
# final return code, minf and x must be bit-identical.  Two negative controls
# run the same comparison on resumes that must NOT match: one resumes from a
# state file with mantissa bit 20 of sigma[n-1] flipped (a relative change of
# about 2e-10), the other resumes with the L-BFGS dual instead of the MMA dual.
# A flip of the LAST bit of sigma[n-1] is also run and reported, but not
# asserted: near convergence the step dx is far smaller than x, so a one-ulp
# change in sigma can round away in x + dx and leave the run unchanged.
#
#   julia --startup-file=no test_process_checkpoint_constrained.jl

using Test
using SHA

include(joinpath(@__DIR__, "test_constrained_problems.jl"))
include(joinpath(@__DIR__, "Mmaccsa.jl"))

# (problem, total evaluations N, phase-1 budget K)
const RESUME_CASES = [("epigraph_ub_inf", 150, 70), ("manycon_infeasible", 120, 50)]
const SIGMA_FLIP_OFFSET_HEADER = 80   # bytes; see mma_state_serial_header in src/mma_state.c

problem(name) = only(p for p in PROBLEMS if p.name == name)

const STATE = Ref{Ptr{Cvoid}}(C_NULL)
const CKPT_DIR = Ref("")

function checkpoint_cb(n::Cuint, x_ptr::Ptr{Cdouble}, minf::Cdouble, nevals::Cint, k::Cuint,
                       ::Ptr{Cvoid})::Cvoid
    dir = CKPT_DIR[]
    isempty(dir) && return nothing
    Mmaccsa.save_state(joinpath(dir, "state.bin"), STATE)
    write(joinpath(dir, "x.bin"), copy(unsafe_wrap(Array, x_ptr, n)))
    write(joinpath(dir, "meta.txt"), "$(Int(nevals)) $(Int(k))")
    return nothing
end

"Run one problem; returns (ret, minf, x, trace lines)."
function run_one(p::Problem, alg::Symbol, dual::Integer, x0::Vector{Float64}, maxeval::Integer)
    obj = @cfunction(c_obj, Cdouble, (Cuint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}))
    con = @cfunction(c_con, Cdouble, (Cuint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}))
    cb = @cfunction(checkpoint_cb, Cvoid, (Cuint, Ptr{Cdouble}, Cdouble, Cint, Cuint, Ptr{Cvoid}))
    CURRENT[] = p
    buf = IOBuffer()
    DUMP[] = buf
    TRACE[] = SHA2_256_CTX()
    m = length(p.cons)
    tols = copy(p.tols)
    constraints = [Mmaccsa.nlopt_constraint(1, con, C_NULL, C_NULL, Ptr{Cvoid}(UInt(i)), pointer(tols, i)) for i in 1:m]
    stop, nevals = Mmaccsa.make_stop(p.n, maxeval)
    dual_opt = Mmaccsa.nlopt_create(dual, m)
    x = copy(x0)
    ret, minf, xo = GC.@preserve tols constraints nevals try
        f = alg === :mma ? Mmaccsa.mma_minimize : Mmaccsa.ccsa_quadratic_minimize
        f(p.n, obj, C_NULL, m, pointer(constraints), copy(p.lb), copy(p.ub), x, stop, dual_opt, STATE;
          checkpoint_callback=cb)
    finally
        Mmaccsa.nlopt_destroy(dual_opt)
    end
    DUMP[] = nothing
    return Int(ret), minf, copy(xo), split(String(take!(buf)), '\n'; keepempty=false)
end

function write_result(path, ret, minf, x, trace)
    open(path, "w") do io
        println(io, ret, " ", hexbits(minf), " ", join(hexbits.(x), " "))
        foreach(l -> println(io, l), trace)
    end
end

function read_result(path)
    lines = readlines(path)
    h = split(lines[1])
    bits(s) = reinterpret(Float64, parse(UInt64, s; base=16))
    return (ret=parse(Int, h[1]), minf=bits(h[2]), x=bits.(h[3:end]), trace=lines[2:end])
end

dualcode(s) = s == "mma" ? Mmaccsa.NLOPT_LD_MMA : Mmaccsa.NLOPT_LD_LBFGS

function child(args)
    mode, name, alg, dual = args[1], args[2], Symbol(args[3]), dualcode(args[4])
    p = problem(name)
    if mode == "--full"
        N, out = parse(Int, args[5]), args[6]
        r = run_one(p, alg, dual, p.x0, N)
        write_result(out, r...)
    elseif mode == "--phase1"
        K, dir, out = parse(Int, args[5]), args[6], args[7]
        CKPT_DIR[] = dir
        r = run_one(p, alg, dual, p.x0, K)
        CKPT_DIR[] = ""
        write_result(out, r...)
    elseif mode == "--phase2"
        N, statefile, dir, out = parse(Int, args[5]), args[6], args[7], args[8]
        nevals_c = parse(Int, split(read(joinpath(dir, "meta.txt"), String))[1])
        x = collect(reinterpret(Float64, read(joinpath(dir, "x.bin"))))
        loaded = Mmaccsa.load_state(statefile)
        STATE[] = loaded[]
        r = run_one(p, alg, dual, x, N - nevals_c)
        write_result(out, r...)
    end
    Mmaccsa.free_state!(STATE)
end

"Index in `trace` just after the evaluations belonging to the first `ne` objective calls."
function cut_after(trace, ne)
    seen = 0
    for (i, l) in enumerate(trace)
        if startswith(l, "0 ")
            seen == ne && return i - 1
            seen += 1
        end
    end
    return length(trace)
end

function main()
    jl = `$(Base.julia_cmd()) --startup-file=no $(PROGRAM_FILE)`
    outroot = get(ENV, "RESUME_OUTDIR", mktempdir())
    rows = []
    @testset "constrained two-process resume is bit-identical (MMA dual)" begin
        for (name, N, K) in RESUME_CASES, alg in ("mma", "ccsaq")
            dir = mkpath(joinpath(outroot, "$(name)_$(alg)"))
            run(`$jl --full $name $alg mma $N $(joinpath(dir, "full.txt"))`)
            run(`$jl --phase1 $name $alg mma $K $dir $(joinpath(dir, "phase1.txt"))`)
            nevals_c, k_c = parse.(Int, split(read(joinpath(dir, "meta.txt"), String)))
            run(`$jl --phase2 $name $alg mma $N $(joinpath(dir, "state.bin")) $dir $(joinpath(dir, "phase2.txt"))`)

            # negative control 1: mantissa bit 20 of sigma[n-1] flipped in the saved state
            p = problem(name)
            off = SIGMA_FLIP_OFFSET_HEADER + 8 * (p.n - 1)   # little endian: byte off+1 holds bits 0-7
            for (tag, byte, mask) in (("flip", 2, 0x10), ("flip_ulp", 0, 0x01))
                bytes = read(joinpath(dir, "state.bin"))
                bytes[off+1+byte] ⊻= mask
                write(joinpath(dir, "state_$tag.bin"), bytes)
                run(`$jl --phase2 $name $alg mma $N $(joinpath(dir, "state_$tag.bin")) $dir $(joinpath(dir, "ctl_$tag.txt"))`)
            end
            # negative control 2: same state, L-BFGS dual
            run(`$jl --phase2 $name $alg lbfgs $N $(joinpath(dir, "state.bin")) $dir $(joinpath(dir, "ctl_lbfgs.txt"))`)

            F = read_result(joinpath(dir, "full.txt"))
            P1 = read_result(joinpath(dir, "phase1.txt"))
            P2 = read_result(joinpath(dir, "phase2.txt"))
            C1 = read_result(joinpath(dir, "ctl_flip.txt"))
            C2 = read_result(joinpath(dir, "ctl_lbfgs.txt"))
            C0 = read_result(joinpath(dir, "ctl_flip_ulp.txt"))
            c = cut_after(F.trace, nevals_c)
            same(R) = R.ret == F.ret && R.trace == F.trace[c+1:end] &&
                      reinterpret(UInt64, R.minf) == reinterpret(UInt64, F.minf) &&
                      reinterpret.(UInt64, R.x) == reinterpret.(UInt64, F.x)

            @test F.ret > 0
            @test 0 < nevals_c < K                   # a real mid-run commit, not the start
            @test P1.trace[1:c] == F.trace[1:c]      # phase 1 agrees up to the commit
            @test same(P2)                           # resume == uninterrupted, bit for bit
            @test !same(C1)                          # negative control: flipped state bit
            @test !same(C2)                          # negative control: other dual solver
            push!(rows, (name, alg, N, K, nevals_c, k_c, F.ret, same(P2), same(C1), same(C2), C2.ret,
                         length(P2.trace), same(C0)))
        end
    end
    println("case                 alg    N    K  commit@eval  k  full.ret  resume==full  bit20flip==full  lbfgs==full(ret)  phase2 trace lines  ulpflip==full (info)")
    for r in rows
        println(rpad(r[1], 21), rpad(r[2], 6), lpad(r[3], 4), lpad(r[4], 5), lpad(r[5], 12), lpad(r[6], 4),
                lpad(r[7], 9), lpad(r[8], 14), lpad(r[9], 17), lpad("$(r[10]) ($(r[11]))", 18), lpad(r[12], 20), lpad(r[13], 21))
    end
end

if !isempty(ARGS) && startswith(ARGS[1], "--")
    child(ARGS)
else
    main()
end
