"""nfftjl or FINUFFT from Python on the problem of a case file of the NFFT.jl benchmark (suite clib;
format in benchmark/worker/worker.jl, write_case): NFFT and adjoint, also batched. Reports the
import of the library (t_init; nfftjl starts its Julia runtime there), the first plan and
transforms, then the plan time (minimum of 3 more plans; FINUFFT: both plans with their points) and
transform and adjoint (minimum and median within the budget, at least 3, at most 1000 calls) as
key=value pairs, and writes the outputs of transform and adjoint to the output file.

    python bench_case.py nfftjl|finufft <case file> <output file> <budget>

The case file holds column-major (Julia) arrays: read in C order they have the reversed shape, so
the node coordinates are reversed as well. FINUFFT: x = 2πk, type 2 with isign -1 the NFFT, type 1
with isign +1 its adjoint, modes in increasing order; a tolerance below its floor is doubled until
accepted (tol_used)."""
import sys
import time

t = time.perf_counter()
lib = sys.argv[1]
if lib == "nfftjl":
    import nfftjl
else:
    import finufft
t_init = time.perf_counter() - t
import numpy as np


def main(case, outfile, budget):
    with open(case, "rb") as io:
        kind, prec, D, J, L, nt, M = np.fromfile(io, np.int64, 7)
        if kind != 0:
            raise SystemExit(f"only the NFFT from Python, got kind {kind}")
        N = tuple(int(n) for n in np.fromfile(io, np.int64, D))
        tol = float(np.fromfile(io, np.float64, 1)[0])
        k = np.fromfile(io, np.float64, D * J).reshape(J, D)[:, ::-1]      # column d: dimension D-1-d
        np.fromfile(io, np.float64, D * M)
        rt, ct = (np.float32, np.complex64) if prec == 1 else (np.float64, np.complex128)
        shape = tuple(reversed(N))
        x = np.fromfile(io, ct, int(np.prod(N)) * L).reshape((L,) + shape if L > 1 else shape)
        v = np.fromfile(io, ct, J * L).reshape((L, J) if L > 1 else (J,))
    nt, L = int(nt), int(L)
    k = np.ascontiguousarray(k)
    tol_used = tol

    if lib == "nfftjl":
        axes = tuple(range(1, D + 1)) if L > 1 else None
        def mk():
            return nfftjl.Plan(k, x.shape, reltol=tol, nthreads=nt, dtype=ct, axes=axes)
        def trafo(p, out):
            return p.trafo(x, out=out)
        def adjoint(p, out):
            return p.adjoint(v, out=out)
    else:
        xs = [np.ascontiguousarray(2 * np.pi * k[:, d], dtype=rt) for d in range(D)]
        def mk():
            nonlocal tol_used
            e = tol
            while True:
                try:
                    p2 = finufft.Plan(2, shape, n_trans=L, eps=e, isign=-1, nthreads=nt, dtype=ct, modeord=0)
                    p2.setpts(*xs)
                    p1 = finufft.Plan(1, shape, n_trans=L, eps=e, isign=1, nthreads=nt, dtype=ct, modeord=0)
                    p1.setpts(*xs)
                    tol_used = e
                    return (p2, p1)
                except Exception:
                    if e >= 0.25:
                        raise
                    e *= 2
        def trafo(p, out):
            return p[0].execute(x, out=out)
        def adjoint(p, out):
            return p[1].execute(v, out=out)

    outT = np.empty(v.shape, ct)
    outA = np.empty(x.shape, ct)
    t0 = time.perf_counter(); p = mk(); t_first_plan = time.perf_counter() - t0
    t0 = time.perf_counter(); trafo(p, outT); t_first_trafo = time.perf_counter() - t0
    t0 = time.perf_counter(); adjoint(p, outA); t_first_adj = time.perf_counter() - t0
    t_plan = np.inf
    for _ in range(3):
        t0 = time.perf_counter(); q = mk(); t_plan = min(t_plan, time.perf_counter() - t0)
        del q

    def timeit(g):
        g()
        ts = []
        s = time.perf_counter()
        while len(ts) < 3 or (time.perf_counter() - s < budget and len(ts) < 1000):
            t0 = time.perf_counter(); g(); ts.append(time.perf_counter() - t0)
        return min(ts), float(np.median(ts))

    tt, ttm = timeit(lambda: trafo(p, outT))
    ta, tam = timeit(lambda: adjoint(p, outA))
    trafo(p, outT); adjoint(p, outA)
    with open(outfile, "wb") as io:
        outT.tofile(io)
        outA.tofile(io)
    print(f"plan_threads={nt} t_init={t_init} t_first_plan={t_first_plan} t_first_trafo={t_first_trafo} "
          f"t_first_adj={t_first_adj} t_plan={t_plan} t_trafo={tt} t_trafo_med={ttm} t_adj={ta} "
          f"t_adj_med={tam} tol_used={tol_used}")


main(sys.argv[2], sys.argv[3], float(sys.argv[4]))
