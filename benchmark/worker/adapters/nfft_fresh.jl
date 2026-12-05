# NFFT.jl in a fresh Julia process per task (suite clib, the counterpart of libnfftjl): the program
# ../fresh_nfft.jl loads NFFT.jl, plans and transforms the problem of a case file (see the worker's
# write_case) and reports the package load, the first plan and transforms (compilation included)
# and the timings as the worker takes them. The environment is the worker's.
const PROG = joinpath(@__DIR__, "..", "fresh_nfft.jl")

supports(task) = get(task, "transform", "nfft") in keys(KINDS) ? nothing : "no $(task["transform"])"

function external_measure(prob, task)
  dir = mktempdir()
  try
    case = write_case(joinpath(dir, "case.bin"), prob, task, task["tol"])
    out = joinpath(dir, "out.bin")
    julia = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) --threads=$(Threads.nthreads())`
    r = parse_kv(readchomp(`$julia $PROG $case $out $(get(task, "budget", 0.1))`))
    r["fft_backend"] = "FFTL (default)"
    merge!(r, external_errors(prob, read_outputs(out, prob)))
  finally
    rm(dir; recursive=true)
  end
end

libinfo() = Dict{String,Any}("version" => "NFFT.jl (fresh process)", "wrapper" => "",
                             "library" => normpath(joinpath(@__DIR__, "..", "..", "..")), "build" => "Julia $(VERSION)")
