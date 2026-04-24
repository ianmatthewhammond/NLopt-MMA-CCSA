#ifndef NLOPT_H
#define NLOPT_H

#ifdef __cplusplus
extern "C" {
#endif /* __cplusplus */

typedef enum {
    NLOPT_FAILURE = -1,
    NLOPT_INVALID_ARGS = -2,
    NLOPT_OUT_OF_MEMORY = -3,
    NLOPT_ROUNDOFF_LIMITED = -4,
    NLOPT_FORCED_STOP = -5,
    NLOPT_SUCCESS = 1,
    NLOPT_STOPVAL_REACHED = 2,
    NLOPT_FTOL_REACHED = 3,
    NLOPT_XTOL_REACHED = 4,
    NLOPT_MAXEVAL_REACHED = 5,
    NLOPT_MAXTIME_REACHED = 6,
    NLOPT_MINF_MAX_REACHED = 7
} nlopt_result;

typedef double (*nlopt_func)(unsigned n, const double *x, double *gradient, void *func_data);
typedef void (*nlopt_mfunc)(unsigned m, double *result, unsigned n, const double *x, double *gradient, void *func_data);
typedef void (*nlopt_precond)(unsigned n, const double *x, const double *v, double *vpre, void *data);

typedef struct {
    unsigned m;
    nlopt_func f;
    nlopt_mfunc mf;
    nlopt_precond pre;
    void *f_data;
    double *tol;
} nlopt_constraint;

/* A dummy definition for dual_opt */
typedef struct nlopt_opt_s* nlopt_opt;

#ifdef __cplusplus
}  /* extern "C" */
#endif /* __cplusplus */

#endif /* NLOPT_H */
