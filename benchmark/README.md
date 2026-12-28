# Benchmarks of NFFT.jl

Compares NFFT.jl with FINUFFT, ducc, NonuniformFFTs.jl and NFFT.jl 0.14, and NFFT.jl with any of
its own git revisions. The results in `results/` are the data of the
[performance page](https://JuliaMath.github.io/NFFT.jl/dev/performance/) of the documentation.

```
julia benchmark/bench.jl list                       # suites and libraries
julia benchmark/bench.jl run fast                   # NFFT.jl alone, ≈ 15 s
julia benchmark/bench.jl run quick                  # NFFT vs FINUFFT vs ducc, ≈ 1 min
julia benchmark/bench.jl run quick --libs NFFT --dims 2 --tols 1e-8
julia benchmark/bench.jl ab HEAD~1                  # working tree against a revision (suite fast), ≈ 1 min
julia benchmark/bench.jl compare out/a.csv out/b.csv
julia benchmark/bench.jl run all --save             # all suites of the documentation, ≈ 15 min
julia benchmark/bench.jl run lite --save            # the figures with every other point, 2 rounds, ≈ 10 min
julia benchmark/bench.jl report                     # figures and explorer data for the docs
julia benchmark/bench.jl check                      # worker's FFTW threads against a fresh process
```

Run from the repository root with any Julia (the orchestrator uses the standard library only).
Options: `--libs`, `--dims`, `--tols`, `--T Float32`, `--threads 1,8`, `--budget` (seconds of
repeated calls per measurement, default 0.1), `--rounds` (`ab`; `run`: repeat all tasks, each round
in a new random order of cases and of the tasks within a case, with the round and its load average
in the CSV), `--densities` (`sigma`: node densities J/N, default 0.01…100), `--save`,
`--final` (for measurements that go into a publication: refuse to run on a tree with changes to
tracked files or with untracked files in the code, or with a libnfftjl or nfftjl wheel built from
another commit), `--stages` (stage times of the NFFT.jl CPU rows), `--calls-per-sync n` (GPU timing, see
below), `--fft FFTL,FFTW` or `--fft FFTL,vendor` (`sigma`, `fftshare`, `gpufft`: every task with each
FFT backend).

## Metadata

The CSV header records machine, Julia version, the NFFT.jl commit, the command, the load average at
start and end, whether the run was `--final`, the thread counts, every library with its version and
the FFTs that the NFFT.jl rows ran on. The commit is taken once when the run starts and is the same
in every row; `+` marks changes to tracked files. Each row also records:

- `lib_version`: the library itself (FINUFFT and cuFINUFFT: the version of the release binary or of
  the source a local build was made from; ducc0 likewise; NonuniformFFTs.jl, mlx-nufft with its
  commit if installed from git), `lib_wrapper` the package through which it is called (FINUFFT.jl,
  Ducc0.jl, PythonCall), `lib_build` how it was built (a release binary, or the source commit and
  the flags of a local build, from the CMake cache of its build directory or from a `buildinfo.txt`
  next to the library or in a directory above it, with lines `source = …`, `flags = …` and
  optionally `commit = …`), `lib_library` its path;
- `fft_backend`: the FFT of the row (NFFT.jl: FFTL or FFTW with their versions, on a GPU FFTL or the
  vendor's FFT; the others: the FFT they link);
- `strategy`: NFFT.jl's batch strategy (`single`, `slices`, `loop`, `lead`, `trail`), `t_model`:
  the cost model's prediction of trafo + adjoint (s) for the row's W, grid and nodes (the built-in
  model of the plan's storage, fitted at 8 threads on the M1 Max; it does not depend on the thread
  count, so at other thread counts it is only a relative measure);
- `variant`: the variant of a library's plan (FFT backend, ablation switches `ablate`, `measure`,
  cuFINUFFT's options `lib_opts`), part of the key that matches measurements across runs;
- `calls_per_sync`: the GPU timing (below); CPU libraries always time single calls;
- `st_trafo_*`, `st_adj_*` (with `--stages` and in the suites that need them): the stage times of
  NFFT.jl's CPU core (zero fill, resampling correction, FFT, halo, resampling), timed in the same
  calls as `t_trafo` and `t_adj`: those of the fastest call. A batch plan records its last slice,
  an NNFFT plan the stages of its inner NFFT only (not the outer spreading);
- `t_process`, `t_init`, `t_first_*`, `plan_threads`, `runtime_threads` (suite `clib`): see there.

## How it works

Each library runs in a worker process with its own environment (`envs/<lib>/Project.toml`,
instantiated on first use): competitors never become dependencies of NFFT.jl, libraries with
conflicting dependencies (NonuniformFFTs.jl needs AbstractNFFTs 0.9, NFFT.jl 0.14) can be compared,
and each library gets exactly the requested number of threads. `NFFT@<rev>` is NFFT.jl at a git
revision, checked out as a worktree in `.cache/`. `NFFT FFTL` is NFFT.jl with the FFTL backend made
explicit (the default; the adapters `nfft.jl`/`nfft_fftl.jl` differ in the backend alone), for
ad-hoc backend comparisons; the standard suites run `NFFT` with the default backend alone, and in
the suites that interpolate NFFT.jl at the others' errors it is interpolated like `NFFT` itself.

- `src/suites.jl`: the suites, each a list of tasks (library, transform, size, nodes, batch,
  precision, threads, tolerance).
- `worker/problems.jl`: nodes, data and an exact reference (NDFT on 64 sampled outputs), generated
  deterministically from the task, so every process sees the same problem.
- `worker/worker.jl`: plan (3 times, minimum), direct and adjoint transform (minimum and median of
  repeated calls within the budget), relative error against the reference, allocations, the
  parameters the library chose.
- `worker/fftw.jl`: forgets FFTW's wisdom before every plan, in every loaded FFTW, after
  initialising FFTW's threads (a planner created before `fftw_init_threads` lacks the threaded
  Cooley-Tukey solvers). `bench.jl check` times threaded FFTW and FINUFFT plans after this call
  against a fresh process; run it after changing the worker.
- `worker/adapters/<lib>.jl`: maps the convention of NFFT.jl (nodes in [-1/2, 1/2), modes in
  increasing order, e^{-2πi l·k} for the direct transform) onto each library. A wrong mapping shows
  up as an error of order one.
- `src/Benchmarks.jl`: orchestration, CSV files, `compare` and `ab`.
- `src/report.jl`: figures (`docs/src/assets/benchmarks/*.svg`) and `data.js` for the explorer on
  the performance page; the CPU figures for the reference machine (`report [machine]`, default the
  current one) and with the machine as suffix for the others. `src/report_platforms.jl`: the
  figures across platforms (overview of the ratios, CUDA and Metal, NFFT.jl on four devices,
  delivered error).

Results go to `out/<time>-<suite>.csv` (not versioned); `--save` also writes
`results/<machine>/<suite>.csv`, the data of the documentation. The CSV header records machine,
Julia version, NFFT.jl commit and command; each row the version and library file of the library.

Results that were not written by `--save` on their machine, with their origin:

| File | Origin |
|---|---|
| `apple-m1-max/metal.csv` | `out/2026-10-29_081023-metal.csv` (`run metal`, NFFT.jl 676d13e with changes committed as 7105dea) |
| `apple-m1-max/contract.csv` | `out/2026-10-31_023233-contract.csv` (`run contract`, NFFT.jl 00b3c45) |
| `amd-epyc-7763/*.csv` | `run lite` (2 rounds) on a shared AMD EPYC 7763 server, 8 threads, 2026-10-31, NFFT.jl 4e0df8a; FINUFFT 2.5.1 from its JLL, ducc0 0.42 built with `-march=native`. The run overlapped with GPU runs in the same clone; its rows were sorted back by suite and library. Header lines added by hand. Provisional. |
| `rtx-a6000/cuda.csv` | `run cuda` and `run cuda --sizes big` on GPU 5 of the same server, 2026-10-31: the rows of NFFT CUDA from a run with the unrolled interpolation kernel and inlined window weights (on top of 4e0df8a, before 3588e7a), the rows of NonuniformFFTs CUDA from the first runs (two rounds at the default sizes, one at the big sizes). Header lines added by hand. Provisional. |
| `rtx-a6000/cufinufft*.csv` | `python benchmark/cufinufft_bench.py [big]` on the same GPU, cuFINUFFT 2.5.1 with CuPy 14.2; header lines added by hand. |

Every library uses its defaults apart from the tolerance and the number of threads; FFTW plans use
`ESTIMATE`. The libraries interpret the tolerance differently, so compare time against the
measured error (`pareto`), not against the tolerance. In `pareto` NFFT.jl also runs half a decade
below each tolerance, in `sizes` and `density` the others run at the tolerance and NFFT.jl on half
decades around it; the report compares at equal error by
interpolating NFFT.jl's time at the error each library delivers. NonuniformFFTs.jl has no tolerance
parameter; its half support comes from the tolerance as in NFFT.jl 0.14. ducc has no batched
transform; batches loop over the slices.

## Apple GPUs

`run metal` compares NFFT.jl on Metal (`storage = MtlArray`) with
[mlx-nufft](https://github.com/martinlachaine/mlx-nufft) (Python, MLX), both in Float32 with the
data on the GPU. mlx-nufft runs through PythonCall in a Python of your choice:

```
python3 -m venv .venv-mlx && .venv-mlx/bin/pip install mlx-nufft
MLX_NUFFT_PYTHON=$PWD/.venv-mlx/bin/python julia benchmark/bench.jl run metal
```

Without `MLX_NUFFT_PYTHON` its tasks are skipped.

GPU timing is throughput for every library: each sample times `calls_per_sync` calls back to back
and one synchronisation, divided by their number (default 10 in the GPU suites, `--calls-per-sync`
or `BENCH_CALLS_PER_SYNC` otherwise; recorded per row). A synchronisation per call has a floor of
≈ 0.4 ms on an M1 Max and would hide the grid and FFT costs of small transforms.

## Nvidia GPUs

`run cuda` compares NFFT.jl on CUDA (`storage = CuArray`) with NonuniformFFTs.jl and cuFINUFFT on
CUDA, data on the GPU, Float64 and Float32, tolerance sweep, J = |N|; `--sizes big` for 2^22, 2048²,
160³ instead of 2^18, 512², 64³. cuFINUFFT runs through FINUFFT.jl (`envs/cufinufft`, the release
binary of cufinufft_jll, or a local build through the preference `libcufinufft_path` of
cufinufft_jll in `envs/cufinufft/LocalPreferences.toml`) with every combination of its GPU method
(1, 2, 3) and upsampling factor (2 and 1.25) as `lib_opts`; a direction for which the library
rejects the method runs its default method (`lib_opts_used`), and only a tolerance below its floor
is raised (`tol_used`). Its `sync` waits for the whole device: cuFINUFFT runs on CUDA's legacy
default stream. The evaluation takes the best combination per case.

```
CUDA_VISIBLE_DEVICES=5 julia benchmark/bench.jl run cuda --sizes big
CUDA_VISIBLE_DEVICES=5 julia benchmark/bench.jl run batch --libs "NFFT CUDA,cuFINUFFT" --T Float64,Float32
```

`cufinufft_bench.py` is the earlier Python driver of cuFINUFFT (CSV of 2026-10-31 in `results/`).

## Native builds of the competitors

By default FINUFFT and ducc come from their release binaries (JLL packages). To benchmark builds
with native CPU flags, point the JLL packages to them in `envs/finufft/LocalPreferences.toml` and
`envs/ducc/LocalPreferences.toml` (not versioned):

```toml
[finufft_jll]
libfinufft_path = "/path/to/finufft/build/src/libfinufft.dylib"
```

```toml
[ducc0_jll]
libducc_julia_path = "/path/to/libducc_julia.dylib"
```

The library that was loaded is recorded in each row (`lib_library`).

"FINUFFT 2.5" (`envs/finufft25`) is a second FINUFFT for the suite `decomposition`: a build of
v2.5.1 next to the current one, with its path in `envs/finufft25/LocalPreferences.toml`. Its
CMake links the shared library with the OpenMP flags as one argument, which clang rejects; link
the objects by hand:

```
cmake -S finufft-2.5.1 -B build -DCMAKE_BUILD_TYPE=Release -DFINUFFT_ARCH_FLAGS=-mcpu=native -DFINUFFT_STATIC_LINKING=OFF
cmake --build build                    # fails at the last link step
cd build/src && c++ -dynamiclib -o libfinufft.dylib -install_name @rpath/libfinufft.dylib \
  CMakeFiles/finufft.dir/*.o common/CMakeFiles/finufft_common.dir/*.o \
  -L/opt/homebrew/opt/fftw/lib -lfftw3 -lfftw3f -lfftw3_omp -lfftw3f_omp -L/opt/homebrew/opt/libomp/lib -lomp
```

## Suite `decomposition`

Splits a speed ratio NFFT.jl : X into a parameter factor T_jl(rule X)/T_jl(own) and an
implementation factor T_X/T_jl(rule X). `src/rules.jl` gives, for FINUFFT 2.5.1 and 2.6-dev,
cuFINUFFT 2.5.1, ducc 0.42, NonuniformFFTs.jl 0.9.8, NFFT3 and mlx-nufft 0.3.3, the window, W and
grid the library would choose (each rule cites its source); NFFT.jl runs with them through a
`CustomWindow` and the option `gridsize` (the grid exactly, also with factors 7 and 11 as ducc's). A
task with `rule` records the rule's parameters (`rule_*`), what the library reports (`rep_*`: the
debug output of FINUFFT, ducc's verbose report, the parameters of NonuniformFFTs.jl, or the grid
NFFT.jl built) and their differences (`rule_dev`). A revision of NFFT.jl without `gridsize` rounds
such a grid up to the next one from {2, 3, 5} (`grid_rounded`). `tol_used` is the tolerance a library
got after its adapter raised or clamped it. NFFT.jl with its own choice runs on half decades of
tolerance, so that its time can be interpolated at the error each original delivers. FFT planning
counts as implementation: every library plans with its own default flag and threading (FINUFFT
ESTIMATE, NonuniformFFTs.jl MEASURE, NFFT.jl ESTIMATE with its own threaded passes, also under a
rule). Suite `fftflags` runs the originals on FFTW with both flags on 8 of the cases (`fft_flag`);
every plan starts without FFTW wisdom, so that a measured plan does not speed up later ones in the
same worker.

Every row of every suite has `grid` and `grid_adj`, the oversampled grid Ñ per dimension of the trafo
and the adjoint: from the plan (NFFT.jl, NonuniformFFTs.jl) or from what the library reports (FINUFFT,
ducc; one more plan outside the timing).

```
julia benchmark/bench.jl run decomposition --rounds 5     # 711 tasks per round
julia benchmark/bench.jl run fftflags                      # 96 tasks
```

## Suite `contract`

Delivered error against the requested tolerance (`err_trafo`, `err_adj` against `tol`) for every CPU
library: uniform random nodes and nodes on a regular lattice (`cartesian`, the first J points of an
n^D lattice from −1/2 with spacing 1/n), the tolerance sweep of `pareto`, Float64 and Float32.
Column `data`: `random` is noise in both directions; `edge` tests the band edge, where the aliasing
error of a mode is largest. There the direct transform gets the single mode −N/2 (`err_trafo` over
4096 nodes), and the adjoint of random values is compared at 64 modes next to the band edge only
(`err_adj`), so its error is not relative to the whole output. `err_trafo_max` is the largest error
of a sampled node relative to the root mean square of the exact values.

## Suites of the paper campaign

```
julia benchmark/bench.jl run measure --final                   # planner, measure = true, every σ (#3), one round
julia benchmark/bench.jl run ablation --final --rounds 3       # switches and paths, stage times (#8); each round in a new order
julia benchmark/bench.jl run fftshare --final                  # stage times on the standard sizes (#9)
julia benchmark/bench.jl run gpufft --final                    # FFT alone, Metal (#12a)
julia benchmark/bench.jl run sigma --final --libs "NFFT Metal" --T Float32 --fft FFTL,vendor   # (#12b)
julia benchmark/bench.jl run small --final --rounds 3          # small transforms (#16)
julia benchmark/bench.jl run clib --final                      # C library and Python (#21)
```

- `measure`: the cases of `sigma` with every σ of the kernel table at its smallest W, the
  planner's choice, and the plan option `measure = true`, at 1 and 8 threads. `t_model` against
  `t_trafo + t_adj` is the cost model's accuracy; the fastest admissible σ is the reference.
- `ablation`: on the 8 cases of the decomposition (Float64, 1e-8, 1 and 8 threads) NFFT.jl with each
  ablation switch of `src/ablation.jl` alone (`variant` "single:…", own parameters), and the
  cumulative paths to NFFT.jl 0.14 and to FINUFFT 2.6-dev ("0.14:…", "finufft:…": the rule's
  parameters on FFTL as the base, then the steps forward 1, 1+2, … and backward from the last step,
  and the original library). The FFT is the first step of both paths (FFTL → FFTW's per-dimension
  passes), then FFTW's whole-grid plan. Every NFFT.jl row has its stage times. "single:ablated=true"
  runs the copies of the loops of `src/ablation.jl` with every switch at its default: the control,
  which must time like "single:default".
- `fftshare`: NFFT.jl with its stage times on the sizes and tolerances of `pareto`, the densities of
  `density` and the sizes of `sizes`; `--fft FFTL,FFTW` for both CPU backends.
- `gpufft` (transform `fft`): the FFT alone on a GPU, FFTL out of place against the vendor's FFT in
  place, forward and backward, on powers of two and on grids with factors 3 and 5 (Float32;
  `--libs "NFFT CUDA" --T Float32,Float64` on CUDA). Time per point: `t_trafo / prod(N)`. The
  in-place plan is timed on an array of zeros (repeated transforms of data would overflow; the time
  does not depend on the values) and checked on the data.
- `small`: 1D and 2D sizes around 10³ modes, J = |N|, NFFT.jl with its limit on the tasks per stage
  and without it (`ablate` "stagetasks=all"), and ducc; 8 threads.
- `clib`: (a) `libnfftjl` called from C (`libnfftjl/bench/bench.c`, one process per task) against
  NFFT.jl in Julia on the same problems, NFFT and adjoint at 1e-4 and 1e-8, one case each of RNFFT,
  NFCT, NFST, NNFFT and a batch, 1 and 8 threads; (b) the Python package `nfftjl` against FINUFFT's
  Python interface (`bindings/python/bench/bench_case.py`) at the tolerances of `pareto`; (c) NFFT.jl
  in a fresh Julia process. Every row of a fresh process has `t_process` (wall time of the whole
  process, as the worker sees it), `t_init` (loading the library or package; libnfftjl and nfftjl
  start their Julia runtime there), `t_first_plan`, `t_first_trafo`, `t_first_adj`,
  `plan_threads` and `runtime_threads` (the threads of the Julia runtime: the task's for a fresh
  Julia, `JULIA_NUM_THREADS`; for libnfftjl fixed when it is built, `LIBNFFTJL_THREADS=8
  libnfftjl/build.sh` for 8). libnfftjl rows record W, σ, grid and strategy of the plan
  (`nfftjl_plan_info`), so that they can be checked against the NFFT.jl rows. Needs `libnfftjl/build.sh` (also builds the driver and writes
  `build/buildinfo.txt`) and for (b) the interpreters in `NFFTJL_PYTHON` (with the nfftjl wheel of
  this commit, `bindings/python/build_wheel.sh`, and finufft from PyPI) and `FINUFFT_NATIVE_PYTHON`
  (finufft built from source with native flags, e.g.
  `CMAKE_ARGS="-DFINUFFT_ARCH_FLAGS=-mcpu=native" pip install --no-binary finufft finufft`; put a
  `buildinfo.txt` into the root of the virtual environment). Libraries without them are skipped.
