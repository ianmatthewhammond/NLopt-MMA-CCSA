/* Declarations excerpted from NLopt (https://github.com/stevengj/nlopt),
 * reduced to the subset this library needs.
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

#ifndef NLOPT_UTIL_H
#define NLOPT_UTIL_H

#include "nlopt.h"
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif /* __cplusplus */

int nlopt_isnan(double x);
int nlopt_isinf(double x);

typedef struct {
    unsigned n;
    double minf_max;
    double ftol_rel;
    double ftol_abs;
    double xtol_rel;
    const double *xtol_abs;
    const double *x_weights;
    int *nevals_p, maxeval;
    double maxtime, start;
    int *force_stop;
    char **stop_msg;
} nlopt_stopping;

int nlopt_stop_forced(const nlopt_stopping *stop);
int nlopt_stop_evals(const nlopt_stopping *stop);
int nlopt_stop_time(const nlopt_stopping *stop);
int nlopt_stop_ftol(const nlopt_stopping *stop, double f, double oldf);
int nlopt_stop_x(const nlopt_stopping *stop, const double *x, const double *oldx);
int nlopt_stop_dx(const nlopt_stopping *stop, const double *x, const double *dx);
void nlopt_stop_msg(const nlopt_stopping *s, const char *format, ...);

unsigned nlopt_count_constraints(unsigned p, const nlopt_constraint *c);
void nlopt_eval_constraint(double *result, double *grad, const nlopt_constraint *c, unsigned n, const double *x);

unsigned nlopt_get_dimension(nlopt_opt opt);
nlopt_result nlopt_set_min_objective(nlopt_opt opt, nlopt_func f, void *f_data);
nlopt_result nlopt_set_lower_bounds(nlopt_opt opt, const double *lb);
nlopt_result nlopt_set_upper_bounds(nlopt_opt opt, const double *ub);
nlopt_result nlopt_set_stopval(nlopt_opt opt, double stopval);
nlopt_result nlopt_remove_inequality_constraints(nlopt_opt opt);
nlopt_result nlopt_remove_equality_constraints(nlopt_opt opt);
nlopt_result nlopt_optimize_limited(nlopt_opt opt, double *x, double *minf, int maxevals, double maxtime);
double nlopt_seconds(void);

typedef enum { NLOPT_LD_LBFGS=11, NLOPT_LD_MMA=24, NLOPT_LD_CCSAQ=41 } nlopt_algorithm;
nlopt_opt nlopt_create(nlopt_algorithm algorithm, unsigned n);
nlopt_algorithm nlopt_get_algorithm(nlopt_opt opt);
nlopt_result nlopt_add_inequality_mconstraint(nlopt_opt opt, unsigned m, nlopt_mfunc fc, void *fc_data, const double *tol);
nlopt_result nlopt_set_ftol_rel(nlopt_opt opt, double tol);
double nlopt_get_ftol_rel(nlopt_opt opt);
nlopt_result nlopt_set_ftol_abs(nlopt_opt opt, double tol);
double nlopt_get_ftol_abs(nlopt_opt opt);
nlopt_result nlopt_set_xtol_rel(nlopt_opt opt, double tol);
double nlopt_get_xtol_rel(nlopt_opt opt);
nlopt_result nlopt_set_xtol_abs1(nlopt_opt opt, double tol);
nlopt_result nlopt_set_maxeval(nlopt_opt opt, int maxeval);
int nlopt_get_maxeval(nlopt_opt opt);
nlopt_result nlopt_set_maxtime(nlopt_opt opt, double maxtime);
double nlopt_get_maxtime(nlopt_opt opt);
void nlopt_destroy(nlopt_opt opt);

#ifdef __cplusplus
}  /* extern "C" */
#endif /* __cplusplus */

#endif /* NLOPT_UTIL_H */
