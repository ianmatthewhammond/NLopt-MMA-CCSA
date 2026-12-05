#include "nlopt.h"
#include "nlopt-util.h"
#include "luksan.h"
#include "mma.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdarg.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/time.h>
#endif

double nlopt_seconds(void) {
#ifdef _WIN32
    static double f = 0.0;
    LARGE_INTEGER t;
    if (f == 0.0) {
        LARGE_INTEGER freq;
        QueryPerformanceFrequency(&freq);
        f = 1.0 / (double)freq.QuadPart;
    }
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * f;
#else
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
#endif
}

int nlopt_isnan(double x) {
#if defined(isnan)
    return isnan(x);
#else
    return x != x;
#endif
}

int nlopt_isinf(double x) {
#if defined(isinf)
    return isinf(x);
#else
    return !nlopt_isnan(x) && nlopt_isnan(x - x);
#endif
}

int nlopt_stop_forced(const nlopt_stopping *stop) {
    if (stop->force_stop && *(stop->force_stop)) return 1;
    return 0;
}

int nlopt_stop_evals(const nlopt_stopping *stop) {
    if (stop->maxeval > 0 && *(stop->nevals_p) >= stop->maxeval) return 1;
    return 0;
}

int nlopt_stop_time(const nlopt_stopping *stop) {
    if (stop->maxtime > 0 && nlopt_seconds() - stop->start >= stop->maxtime) return 1;
    return 0;
}

/* The stop tests from here to the end of nlopt_stop_dx (sc, vector_norm,
 * diff_norm, relstop, nlopt_stop_ftol, nlopt_stop_x and nlopt_stop_dx) are
 * copied unchanged from NLopt 2.10.1, src/util/stop.c
 * (https://github.com/stevengj/nlopt), so that MMA, CCSAQ and both dual
 * solvers stop exactly where upstream NLopt stops: the x tests compare L1
 * norms weighted by x_weights, and the f test is relative to the mean of
 * |f| and |oldf|.  NLopt's nlopt_stop_f and nlopt_stop_xs are not used by
 * this library and are not copied.  The copied code is under NLopt's MIT
 * license:
 *
 * Copyright (c) 2007-2014 Massachusetts Institute of Technology
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to
 * the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
 * NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
 * LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
 * OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
 * WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

static double sc(double x, double smin, double smax)
{
    return smin + x * (smax - smin);
}

static double vector_norm(unsigned n, const double *vec, const double *w, const double *scale_min, const double *scale_max)
{
    unsigned i;
    double ret = 0;
    if (scale_min && scale_max) {
        if (w)
            for (i = 0; i < n; i++)
                ret += w[i] * fabs(sc(vec[i], scale_min[i], scale_max[i]));
        else
            for (i = 0; i < n; i++)
                ret += fabs(sc(vec[i], scale_min[i], scale_max[i]));
    } else {
        if (w)
            for (i = 0; i < n; i++)
                ret += w[i] * fabs(vec[i]);
        else
            for (i = 0; i < n; i++)
                ret += fabs(vec[i]);
    }
    return ret;
}

static double diff_norm(unsigned n, const double *x, const double *oldx, const double *w, const double *scale_min, const double *scale_max)
{
    unsigned i;
    double ret = 0;
    if (scale_min && scale_max) {
        if (w)
            for (i = 0; i < n; i++)
                ret += w[i] * fabs(sc(x[i], scale_min[i], scale_max[i]) - sc(oldx[i], scale_min[i], scale_max[i]));
        else
            for (i = 0; i < n; i++)
                ret += fabs(sc(x[i], scale_min[i], scale_max[i]) - sc(oldx[i], scale_min[i], scale_max[i]));
    } else {
        if (w)
            for (i = 0; i < n; i++)
                ret += w[i] * fabs(x[i] - oldx[i]);
        else
            for (i = 0; i < n; i++)
                ret += fabs(x[i] - oldx[i]);
    }
    return ret;
}

static int relstop(double vold, double vnew, double reltol, double abstol)
{
    if (nlopt_isinf(vold))
        return 0;
    return (fabs(vnew - vold) < abstol || fabs(vnew - vold) < reltol * (fabs(vnew) + fabs(vold)) * 0.5 || (reltol > 0 && vnew == vold));        /* catch vnew == vold == 0 */
}

int nlopt_stop_ftol(const nlopt_stopping * s, double f, double oldf)
{
    return (relstop(oldf, f, s->ftol_rel, s->ftol_abs));
}

int nlopt_stop_x(const nlopt_stopping * s, const double *x, const double *oldx)
{
    unsigned i;
    if (diff_norm(s->n, x, oldx, s->x_weights, NULL, NULL) < s->xtol_rel * vector_norm(s->n, x, s->x_weights, NULL, NULL))
        return 1;
    if (!s->xtol_abs) return 0;
    for (i = 0; i < s->n; ++i)
        if (fabs(x[i] - oldx[i]) >= s->xtol_abs[i])
            return 0;
    return 1;
}

int nlopt_stop_dx(const nlopt_stopping * s, const double *x, const double *dx)
{
    unsigned i;
    if (vector_norm(s->n, dx, s->x_weights, NULL, NULL) < s->xtol_rel * vector_norm(s->n, x, s->x_weights, NULL, NULL))
        return 1;
    if (!s->xtol_abs) return 0;
    for (i = 0; i < s->n; ++i)
        if (fabs(dx[i]) >= s->xtol_abs[i])
            return 0;
    return 1;
}

void nlopt_stop_msg(const nlopt_stopping *s, const char *format, ...) {
    /* stub */
}

unsigned nlopt_count_constraints(unsigned p, const nlopt_constraint *c) {
    unsigned i, count = 0;
    for (i = 0; i < p; ++i) count += c[i].m;
    return count;
}

void nlopt_eval_constraint(double *result, double *grad, const nlopt_constraint *c, unsigned n, const double *x) {
    if (c->f) {
        result[0] = c->f(n, x, grad, c->f_data);
    } else if (c->mf) {
        c->mf(c->m, result, n, x, grad, c->f_data); /* Simplified */
    }
}

/* Dual Optimizer Dummy implementation */

struct nlopt_opt_s {
    unsigned n;
    nlopt_algorithm algorithm;
    nlopt_func f;
    void *f_data;
    double *lb;
    double *ub;
    double stopval;
    double ftol_rel;
    double ftol_abs;
    double xtol_rel;
    double *xtol_abs;
    double maxtime;
    int vector_storage;
    double tolg;
    int maxeval;
};

unsigned nlopt_get_dimension(nlopt_opt opt) {
    return opt ? opt->n : 0;
}

nlopt_result nlopt_set_min_objective(nlopt_opt opt, nlopt_func f, void *f_data) {
    if (opt) { opt->f = f; opt->f_data = f_data; }
    return NLOPT_SUCCESS;
}

nlopt_result nlopt_set_lower_bounds(nlopt_opt opt, const double *lb) {
    if (opt && opt->lb) {
        unsigned i;
        for (i = 0; i < opt->n; ++i) opt->lb[i] = lb[i];
    }
    return NLOPT_SUCCESS;
}

nlopt_result nlopt_set_upper_bounds(nlopt_opt opt, const double *ub) {
    if (opt && opt->ub) {
        unsigned i;
        for (i = 0; i < opt->n; ++i) opt->ub[i] = ub[i];
    }
    return NLOPT_SUCCESS;
}

nlopt_result nlopt_set_stopval(nlopt_opt opt, double stopval) {
    if (opt) opt->stopval = stopval;
    return NLOPT_SUCCESS;
}

nlopt_result nlopt_remove_inequality_constraints(nlopt_opt opt) { return NLOPT_SUCCESS; }
nlopt_result nlopt_remove_equality_constraints(nlopt_opt opt) { return NLOPT_SUCCESS; }

nlopt_opt nlopt_create(nlopt_algorithm algorithm, unsigned n) {
    unsigned i;
    nlopt_opt opt = (nlopt_opt)malloc(sizeof(struct nlopt_opt_s));
    if (opt) {
        opt->n = n; opt->algorithm = algorithm; opt->f = NULL; opt->f_data = NULL;
        opt->stopval = -HUGE_VAL; opt->ftol_rel = 1e-14; opt->ftol_abs = 0.0;
        opt->xtol_rel = 0.0; opt->maxtime = 0.0; opt->maxeval = 100000;
        opt->vector_storage = 0; opt->tolg = 0.0;
        opt->lb = n ? (double *)malloc(n * sizeof(double)) : NULL;
        opt->ub = n ? (double *)malloc(n * sizeof(double)) : NULL;
        opt->xtol_abs = n ? (double *)calloc(n, sizeof(double)) : NULL;
        if (n && (!opt->lb || !opt->ub || !opt->xtol_abs)) {
            free(opt->lb);
            free(opt->ub);
            free(opt->xtol_abs);
            free(opt);
            return NULL;
        }
        for (i = 0; i < n; ++i) {
            opt->lb[i] = -HUGE_VAL;
            opt->ub[i] = HUGE_VAL;
        }
    }
    return opt;
}
nlopt_algorithm nlopt_get_algorithm(nlopt_opt opt) { return opt ? opt->algorithm : NLOPT_LD_LBFGS; }
nlopt_result nlopt_add_inequality_mconstraint(nlopt_opt opt, unsigned m, nlopt_mfunc fc, void *fc_data, const double *tol) { return NLOPT_SUCCESS; }
nlopt_result nlopt_set_ftol_rel(nlopt_opt opt, double tol) { if (opt) opt->ftol_rel = tol; return NLOPT_SUCCESS; }
double nlopt_get_ftol_rel(nlopt_opt opt) { return opt ? opt->ftol_rel : 0.0; }
nlopt_result nlopt_set_ftol_abs(nlopt_opt opt, double tol) { if (opt) opt->ftol_abs = tol; return NLOPT_SUCCESS; }
double nlopt_get_ftol_abs(nlopt_opt opt) { return opt ? opt->ftol_abs : 0.0; }
nlopt_result nlopt_set_xtol_rel(nlopt_opt opt, double tol) { if (opt) opt->xtol_rel = tol; return NLOPT_SUCCESS; }
double nlopt_get_xtol_rel(nlopt_opt opt) { return opt ? opt->xtol_rel : 0.0; }
nlopt_result nlopt_set_xtol_abs1(nlopt_opt opt, double tol) {
    if (opt && opt->xtol_abs) {
        unsigned i;
        for (i = 0; i < opt->n; ++i) opt->xtol_abs[i] = tol;
    }
    return NLOPT_SUCCESS;
}
nlopt_result nlopt_set_maxeval(nlopt_opt opt, int maxeval) { if (opt) opt->maxeval = maxeval; return NLOPT_SUCCESS; }
int nlopt_get_maxeval(nlopt_opt opt) { return opt ? opt->maxeval : 0; }
nlopt_result nlopt_set_maxtime(nlopt_opt opt, double maxtime) { if (opt) opt->maxtime = maxtime; return NLOPT_SUCCESS; }
double nlopt_get_maxtime(nlopt_opt opt) { return opt ? opt->maxtime : 0.0; }
void nlopt_destroy(nlopt_opt opt) { if (opt) { free(opt->lb); free(opt->ub); free(opt->xtol_abs); free(opt); } }

/* Solve the MMA/CCSAQ dual subproblem.  Two algorithms are supported:

   NLOPT_LD_MMA   -- the vendored MMA, which is what upstream NLopt uses by
                     default (nlopt_local_search_alg_deriv = NLOPT_LD_MMA in
                     api/deprecated.c, used as "dual_algorithm" in
                     api/optimize.c).  The dual is bound constrained with no
                     other constraints, so MMA's own dual is zero-dimensional.
   NLOPT_LD_LBFGS -- Luksan PLIS, kept as an explicit alternative.

   Any other algorithm returns NLOPT_INVALID_ARGS. */
nlopt_result nlopt_optimize_limited(nlopt_opt opt, double *x, double *minf, int maxevals, double maxtime) {
    if (!opt || !opt->f) return NLOPT_INVALID_ARGS;
    if (opt->algorithm != NLOPT_LD_LBFGS && opt->algorithm != NLOPT_LD_MMA)
        return NLOPT_INVALID_ARGS;

    /* Zero-dimensional dual problem: trivially "solved".
       Dispatching to luksan_plis with n=0 is unsafe — plis.c's auto-sized
       memory path does `MEMAVAIL/n` (integer division), which traps as
       SIGFPE on x86_64 and silently returns 0 on aarch64. In MMA the
       dual-solve result `*minf` is not consumed after this call
       (mma.c re-evaluates via dual_func), so returning 0 is correct. */
    if (opt->n == 0) {
        if (minf) *minf = 0.0;
        return NLOPT_SUCCESS;
    }

    int nevals = 0;
    int force_stop = 0;
    int effective_maxeval = opt->maxeval;
    double effective_maxtime = opt->maxtime;
    nlopt_stopping stop;

    if (effective_maxeval <= 0 || (maxevals > 0 && maxevals < effective_maxeval))
        effective_maxeval = maxevals;
    if (effective_maxtime <= 0 || (maxtime > 0 && maxtime < effective_maxtime))
        effective_maxtime = maxtime;

    stop.n = opt->n;
    stop.minf_max = opt->stopval;
    stop.ftol_rel = opt->ftol_rel;
    stop.ftol_abs = opt->ftol_abs;
    stop.xtol_rel = opt->xtol_rel;
    stop.xtol_abs = opt->xtol_abs;
    stop.x_weights = NULL;
    stop.nevals_p = &nevals;
    stop.maxeval = effective_maxeval;
    stop.maxtime = effective_maxtime;
    stop.start = nlopt_seconds();
    stop.force_stop = &force_stop;
    stop.stop_msg = NULL;

    if (opt->algorithm == NLOPT_LD_MMA) {
        /* Mirrors upstream nlopt_optimize_() for NLOPT_LD_MMA with the
           parameters upstream gives a freshly created dual optimizer:
           no constraints, inner_maxeval 0, verbosity 0, rho_init 1.0,
           no initial step (dx == NULL), no x_weights. */
        unsigned i;
        nlopt_result ret;
        nlopt_opt inner_dual;

        for (i = 0; i < opt->n; ++i)
            if (opt->lb[i] > opt->ub[i] || x[i] < opt->lb[i] || x[i] > opt->ub[i])
                return NLOPT_INVALID_ARGS;
        *minf = HUGE_VAL;

        /* MMA's own dual has one variable per constraint: none here. */
        inner_dual = nlopt_create(NLOPT_LD_MMA, 0);
        if (!inner_dual) return NLOPT_OUT_OF_MEMORY;
        ret = mma_minimize(opt->n, opt->f, opt->f_data, 0, NULL,
                           opt->lb, opt->ub, x, minf, &stop, inner_dual,
                           0, 0, 1.0, NULL, NULL, NULL, NULL);
        nlopt_destroy(inner_dual);
        return ret;
    }

    return luksan_plis((int) opt->n, opt->f, opt->f_data, opt->lb, opt->ub,
                       x, minf, &stop, opt->vector_storage, opt->tolg);
}
