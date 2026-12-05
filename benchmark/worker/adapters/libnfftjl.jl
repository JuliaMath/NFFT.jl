# libnfftjl (NFFT.jl compiled with juliac --trim, ../../../libnfftjl) called from C: the program
# libnfftjl/bench/bench (built by libnfftjl/build.sh) runs each task in a fresh process, on the
# problem of a case file (see the worker's write_case), and reports the first call into the
# library (its Julia runtime starts), the first plan and transforms, and the timings as the worker
# takes them, and the parameters of the plan (nfftjl_plan_info). LIBNFFTJL_BENCH overrides the
# program. Threads: the runtime starts with the task's (JULIA_NUM_THREADS), the plan uses as many.
const PROG = get(ENV, "LIBNFFTJL_BENCH", normpath(joinpath(@__DIR__, "..", "..", "..", "libnfftjl", "bench", "bench")))
const LIB = normpath(joinpath(dirname(PROG), "..", "build", "lib", Sys.isapple() ? "libnfftjl.dylib" : "libnfftjl.so"))

supports(task) = !isfile(LIB) ? "no $LIB: build libnfftjl with libnfftjl/build.sh" : !isfile(PROG) ? "no $PROG: build libnfftjl with libnfftjl/build.sh" :
                 get(task, "transform", "nfft") in keys(KINDS) ? nothing : "no $(task["transform"]) in libnfftjl"

function external_measure(prob, task)
  dir = mktempdir()
  try
    case = write_case(joinpath(dir, "case.bin"), prob, task, task["tol"])
    out = joinpath(dir, "out.bin")
    r = run_external(`$PROG $case $out $(get(task, "budget", 0.1))`)
    r["plan_threads"] = pop!(r, "nthreads"); r["runtime_threads"] = pop!(r, "julia_threads")
    r["fft_backend"] = "FFTL (compiled into libnfftjl)"
    merge!(r, external_errors(prob, read_outputs(out, prob)))
  finally
    rm(dir; recursive=true)
  end
end

function libinfo()
  _, build = build_of(LIB)
  Dict{String,Any}("version" => "libnfftjl", "wrapper" => "C (libnfftjl/bench/bench.c)", "library" => LIB,
                   "build" => build)
end
