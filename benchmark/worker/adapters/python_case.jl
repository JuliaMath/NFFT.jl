# The NFFT from Python (suite clib): the package nfftjl (libnfftjl with a ctypes wrapper,
# bindings/python) or FINUFFT's Python interface, each task in a fresh Python process running
# bindings/python/bench/bench_case.py on the problem of a case file (see the worker's write_case).
# The interpreter: NFFTJL_PYTHON (a Python with the nfftjl wheel and finufft from PyPI) for the
# libraries "nfftjl Python" and "FINUFFT Python wheel", FINUFFT_NATIVE_PYTHON (finufft built from
# source with native CPU flags) for "FINUFFT Python native". A `buildinfo.txt` in the root of a
# virtual environment describes its build (see build_of).
const SCRIPT = normpath(joinpath(@__DIR__, "..", "..", "..", "bindings", "python", "bench", "bench_case.py"))
const LIBNAME = isdefined(Main, :CFG) ? Main.CFG["task"][1]["lib"] : "nfftjl Python"
const PYVAR = LIBNAME == "FINUFFT Python native" ? "FINUFFT_NATIVE_PYTHON" : "NFFTJL_PYTHON"
const PY = get(ENV, PYVAR, "")
const PYLIB = startswith(LIBNAME, "nfftjl") ? "nfftjl" : "finufft"

supports(task) = isempty(PY) ? "set $PYVAR to a Python with $PYLIB" :
                 task["transform"] != "nfft" ? "only the NFFT from Python" : nothing

function external_measure(prob, task)
  dir = mktempdir()
  try
    case = write_case(joinpath(dir, "case.bin"), prob, task, task["tol"])
    out = joinpath(dir, "out.bin")
    r = parse_kv(readchomp(setenv(`$PY $SCRIPT $PYLIB $case $out $(get(task, "budget", 0.1))`,
                                  merge(ENV, Dict("OPENBLAS_NUM_THREADS" => "1")))))
    r["fft_backend"] = PYLIB == "nfftjl" ? "FFTL (compiled into libnfftjl)" : "FFTW (in the finufft package)"
    merge!(r, external_errors(prob, read_outputs(out, prob)))
  finally
    rm(dir; recursive=true)
  end
end

function libinfo()
  isempty(PY) && return Dict{String,Any}()
  v = readchomp(`$PY -c "import importlib.metadata as m, sys; print(m.version('$PYLIB'), sys.version.split()[0])"`)
  lib, pyv = split(v)
  _, build = build_of(PY)
  Dict{String,Any}("version" => "$PYLIB $lib", "wrapper" => "Python $pyv", "library" => PY, "build" => build)
end
