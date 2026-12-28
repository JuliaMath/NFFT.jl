/* Benchmark driver of libnfftjl for the suite `clib` of benchmark/bench.jl: one transform called
   from C, on the problem of a case file written by the benchmark (benchmark/worker/adapters/libnfftjl.jl).

     bench <case file> <output file> <budget in s>

   Case file (native byte order): int64 kind (0 nfft, 1 rnfft, 2 nfct, 3 nfst, 4 nnfft), precision
   (0 double, 1 single), D, J, L, nthreads, number of NNFFT sources M, N[D]; double reltol; the nodes
   k (D x J doubles); the NNFFT sources (D x M doubles); the input of the transform and of the adjoint
   in the precision of the plan, complex or real as the transform takes them, L transforms each
   (input sizes N[0]/2+1 x N[1] ... for the RNFFT, M for the NNFFT).

   Measures, in this order and in a fresh process: the first call into the library, which starts
   its Julia runtime (t_init), the first plan (t_first_plan), the first transform and adjoint
   (t_first_trafo, t_first_adj); then the plan time (minimum of 3 more plans) and the transform and
   adjoint (minimum and median of repeated calls within the budget, at least 3, at most 1000).
   Prints the times and the parameters of the plan (nfftjl_plan_info; for the NNFFT those of the
   spreading) as key=value pairs on one line and writes the outputs of the transform and the
   adjoint to the output file. */
#include <complex.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "nfftjl.h"

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + 1e-9 * t.tv_nsec;
}

typedef struct {
  int64_t kind, prec, D, J, L, nthreads, M, N[3];
  double reltol, *k, *y;
  void *in_trafo, *in_adj, *out_trafo, *out_adj;
  size_t n_in, n_out, s_in, s_out;  /* element counts and sizes of the trafo's input and output */
} Case;

static void fail(const char *what) {
  char buf[512];
  nfftjl_last_error(buf, sizeof buf);
  fprintf(stderr, "%s: %s\n", what, buf);
  exit(1);
}

static void readall(FILE *f, void *p, size_t size, size_t n) {
  if (fread(p, size, n, f) != n) { fprintf(stderr, "short case file\n"); exit(1); }
}

static int64_t plan(const Case *c) {
  int64_t L1 = 1, L3 = c->L;
  int d = (int)c->D, t = (int)c->nthreads;
  if (c->prec == 0) {
    switch (c->kind) {
      case 0: return nfftjl_plan_create_many(d, c->N, c->J, c->k, L1, L3, c->reltol, t);
      case 1: return nfftjl_rnfft_plan_create_many(d, c->N, c->J, c->k, L1, L3, c->reltol, t);
      case 2: return nfftjl_nfct_plan_create_many(d, c->N, c->J, c->k, L1, L3, c->reltol, t);
      case 3: return nfftjl_nfst_plan_create_many(d, c->N, c->J, c->k, L1, L3, c->reltol, t);
      default: return nfftjl_nnfft_plan_create_many(d, c->J, c->k, c->M, c->y, L1, L3, c->reltol, t);
    }
  }
  switch (c->kind) {
    case 0: return nfftjlf_plan_create_many(d, c->N, c->J, c->k, L1, L3, c->reltol, t);
    case 1: return nfftjlf_rnfft_plan_create_many(d, c->N, c->J, c->k, L1, L3, c->reltol, t);
    case 2: return nfftjlf_nfct_plan_create_many(d, c->N, c->J, c->k, L1, L3, c->reltol, t);
    case 3: return nfftjlf_nfst_plan_create_many(d, c->N, c->J, c->k, L1, L3, c->reltol, t);
    default: return nfftjlf_nnfft_plan_create_many(d, c->J, c->k, c->M, c->y, L1, L3, c->reltol, t);
  }
}

static void destroy(const Case *c, int64_t p) {
  if ((c->prec == 0 ? nfftjl_plan_destroy(p) : nfftjlf_plan_destroy(p)) != 0) fail("destroy");
}

static int trafo(const Case *c, int64_t p) {
  void *x = c->in_trafo, *y = c->out_trafo;
  if (c->prec == 0) {
    switch (c->kind) {
      case 0: return nfftjl_trafo(p, x, y);
      case 1: return nfftjl_rnfft_trafo(p, x, y);
      case 2: return nfftjl_nfct_trafo(p, x, y);
      case 3: return nfftjl_nfst_trafo(p, x, y);
      default: return nfftjl_nnfft_trafo(p, x, y);
    }
  }
  switch (c->kind) {
    case 0: return nfftjlf_trafo(p, x, y);
    case 1: return nfftjlf_rnfft_trafo(p, x, y);
    case 2: return nfftjlf_nfct_trafo(p, x, y);
    case 3: return nfftjlf_nfst_trafo(p, x, y);
    default: return nfftjlf_nnfft_trafo(p, x, y);
  }
}

static int adjoint(const Case *c, int64_t p) {
  void *x = c->in_adj, *y = c->out_adj;
  if (c->prec == 0) {
    switch (c->kind) {
      case 0: return nfftjl_adjoint(p, x, y);
      case 1: return nfftjl_rnfft_adjoint(p, x, y);
      case 2: return nfftjl_nfct_adjoint(p, x, y);
      case 3: return nfftjl_nfst_adjoint(p, x, y);
      default: return nfftjl_nnfft_adjoint(p, x, y);
    }
  }
  switch (c->kind) {
    case 0: return nfftjlf_adjoint(p, x, y);
    case 1: return nfftjlf_rnfft_adjoint(p, x, y);
    case 2: return nfftjlf_nfct_adjoint(p, x, y);
    case 3: return nfftjlf_nfst_adjoint(p, x, y);
    default: return nfftjlf_nnfft_adjoint(p, x, y);
  }
}

static int cmp(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

/* minimum and median wall time of f within the budget, after one call */
static void timeit(int (*f)(const Case *, int64_t), const Case *c, int64_t p, double budget, double *tmin,
                   double *tmed) {
  static double ts[1000];
  int n = 0;
  if (f(c, p) != 0) fail("transform");
  double t0 = now();
  while (n < 3 || (now() - t0 < budget && n < 1000)) {
    double s = now();
    f(c, p);
    ts[n++] = now() - s;
  }
  qsort(ts, n, sizeof(double), cmp);
  *tmin = ts[0];
  *tmed = n % 2 ? ts[n / 2] : 0.5 * (ts[n / 2 - 1] + ts[n / 2]);
}

int main(int argc, char **argv) {
  if (argc < 4) { fprintf(stderr, "usage: bench <case file> <output file> <budget>\n"); return 2; }
  double budget = atof(argv[3]);
  Case c;
  FILE *f = fopen(argv[1], "rb");
  if (!f) { perror(argv[1]); return 1; }
  int64_t h[7];
  readall(f, h, sizeof(int64_t), 7);
  c.kind = h[0]; c.prec = h[1]; c.D = h[2]; c.J = h[3]; c.L = h[4]; c.nthreads = h[5]; c.M = h[6];
  readall(f, c.N, sizeof(int64_t), c.D);
  readall(f, &c.reltol, sizeof(double), 1);
  c.k = malloc(sizeof(double) * c.D * c.J);
  readall(f, c.k, sizeof(double), c.D * c.J);
  c.y = malloc(sizeof(double) * c.D * (c.M > 0 ? c.M : 1));
  if (c.M > 0) readall(f, c.y, sizeof(double), c.D * c.M);
  size_t nin = 1;
  if (c.kind == 4) nin = c.M;
  else for (int d = 0; d < c.D; d++) nin *= (c.kind == 1 && d == 0) ? c.N[0] / 2 + 1 : c.N[d];
  size_t real = c.prec == 0 ? sizeof(double) : sizeof(float);
  int realin = c.kind == 2 || c.kind == 3, realout = c.kind >= 1 && c.kind <= 3;
  c.n_in = nin * c.L; c.n_out = c.J * c.L;
  c.s_in = realin ? real : 2 * real; c.s_out = realout ? real : 2 * real;
  c.in_trafo = malloc(c.s_in * c.n_in); c.out_adj = malloc(c.s_in * c.n_in);
  c.in_adj = malloc(c.s_out * c.n_out); c.out_trafo = malloc(c.s_out * c.n_out);
  readall(f, c.in_trafo, c.s_in, c.n_in);
  readall(f, c.in_adj, c.s_out, c.n_out);
  fclose(f);

  double t = now();
  int nt = nfftjl_num_threads();
  double t_init = now() - t;
  t = now();
  int64_t p = plan(&c);
  double t_first_plan = now() - t;
  if (p < 0) fail("plan");
  char info[512];
  nfftjl_plan_info(p, info, sizeof info);
  char *inner = strstr(info, " inner:");
  if (inner) *inner = 0;
  t = now();
  if (trafo(&c, p) != 0) fail("trafo");
  double t_first_trafo = now() - t;
  t = now();
  if (adjoint(&c, p) != 0) fail("adjoint");
  double t_first_adj = now() - t;
  double t_plan = 1e300;
  for (int i = 0; i < 3; i++) {
    t = now();
    int64_t q = plan(&c);
    double s = now() - t;
    if (q < 0) fail("plan");
    destroy(&c, q);
    if (s < t_plan) t_plan = s;
  }
  double tt, ttm, ta, tam;
  timeit(trafo, &c, p, budget, &tt, &ttm);
  timeit(adjoint, &c, p, budget, &ta, &tam);
  trafo(&c, p);
  adjoint(&c, p);
  FILE *o = fopen(argv[2], "wb");
  if (!o) { perror(argv[2]); return 1; }
  fwrite(c.out_trafo, c.s_out, c.n_out, o);
  fwrite(c.out_adj, c.s_in, c.n_in, o);
  fclose(o);
  destroy(&c, p);
  printf("default_threads=%d t_init=%.9g t_first_plan=%.9g t_first_trafo=%.9g t_first_adj=%.9g t_plan=%.9g "
         "t_trafo=%.9g t_trafo_med=%.9g t_adj=%.9g t_adj_med=%.9g %s\n",
         nt, t_init, t_first_plan, t_first_trafo, t_first_adj, t_plan, tt, ttm, ta, tam, info);
  return 0;
}
