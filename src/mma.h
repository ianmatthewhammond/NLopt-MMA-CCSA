/* Copyright (c) 2007-2014 Massachusetts Institute of Technology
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

#ifndef MMA_H
#define MMA_H

#include <stddef.h>

#include "nlopt.h"
#include "nlopt-util.h"

typedef struct {
    unsigned magic;
    unsigned algorithm;
    unsigned n;
    unsigned m;
    size_t workspace_len;
    double rho;
    unsigned k;
    double infeasibility;
    int feasible;
    double fcur;
    double minf;
    double *workspace;
} mma_state;

typedef enum {
    MMA_STATE_ALGORITHM_MMA = 1,
    MMA_STATE_ALGORITHM_CCSAQ = 2
} mma_state_algorithm;

typedef void (*mma_checkpoint_func)(unsigned n, const double *x, double minf,
                                    int nevals, unsigned k, void *data);

size_t mma_state_workspace_len(unsigned n, unsigned m);
nlopt_result mma_state_restore(void *checkpoint_state, mma_state_algorithm algorithm,
                               unsigned n, unsigned m, double **workspace,
                               mma_state **state);
nlopt_result mma_state_prepare(void **checkpoint_state, mma_state_algorithm algorithm,
                               unsigned n, unsigned m, double **workspace,
                               mma_state **state);
void mma_state_save(mma_state *state, double rho, unsigned k,
                    double infeasibility, int feasible, double fcur,
                    double minf);
void mma_state_free(void *checkpoint_state);
void *mma_state_clone(const void *checkpoint_state);
nlopt_result mma_state_serialized_size(const void *checkpoint_state, size_t *nbytes);
nlopt_result mma_state_serialize(const void *checkpoint_state, void *buffer, size_t nbytes);
nlopt_result mma_state_deserialize(const void *buffer, size_t nbytes, void **checkpoint_state);


#ifdef __cplusplus
extern "C"
{
#endif /* __cplusplus */

extern unsigned mma_verbose;
extern unsigned ccsa_verbose;

nlopt_result mma_minimize(unsigned n, nlopt_func f, void *f_data,
			  unsigned m, nlopt_constraint *fc,
			  const double *lb, const double *ub, /* bounds */
			  double *x, /* in: initial guess, out: minimizer */
			  double *minf,
			  nlopt_stopping *stop,
			  nlopt_opt dual_opt, int inner_maxeval, unsigned verbose, double rho_init,
                 const double *sigma_init, void **checkpoint_state,
                 mma_checkpoint_func checkpoint_func, void *checkpoint_data);

nlopt_result ccsa_quadratic_minimize(
     unsigned n, nlopt_func f, void *f_data,
     unsigned m, nlopt_constraint *fc,

     nlopt_precond pre,

     const double *lb, const double *ub, /* bounds */
     double *x, /* in: initial guess, out: minimizer */
     double *minf,
     nlopt_stopping *stop,
     nlopt_opt dual_opt, int inner_maxeval, unsigned verbose, double rho_init,
     const double *sigma_init, void **checkpoint_state,
     mma_checkpoint_func checkpoint_func, void *checkpoint_data);

#ifdef __cplusplus
}  /* extern "C" */
#endif /* __cplusplus */

#endif
