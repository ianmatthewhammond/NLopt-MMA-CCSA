#include "mma.h"

#include <stdlib.h>
#include <string.h>

#define MMA_STATE_MAGIC 0x4d4d4143u
#define MMA_STATE_SERIAL_MAGIC 0x4d4d4153u
#define MMA_STATE_SERIAL_VERSION 1u

typedef struct {
    unsigned magic;
    unsigned version;
    unsigned state_magic;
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
} mma_state_serial_header;

size_t mma_state_workspace_len(unsigned n, unsigned m)
{
    return (size_t) 6 * n + (size_t) 2 * m * n + (size_t) 7 * m;
}

static void mma_state_clear(mma_state *state)
{
    if (!state) return;
    free(state->workspace);
    state->workspace = NULL;
    free(state);
}

nlopt_result mma_state_restore(void *checkpoint_state, mma_state_algorithm algorithm,
                               unsigned n, unsigned m, double **workspace,
                               mma_state **state)
{
    mma_state *s = (mma_state *) checkpoint_state;
    size_t workspace_len = mma_state_workspace_len(n, m);

    if (!s || !workspace || !state) return NLOPT_INVALID_ARGS;
    if (s->magic != MMA_STATE_MAGIC || s->algorithm != (unsigned) algorithm ||
        s->n != n || s->m != m || s->workspace_len != workspace_len ||
        !s->workspace)
        return NLOPT_INVALID_ARGS;

    *workspace = s->workspace;
    *state = s;
    return NLOPT_SUCCESS;
}

nlopt_result mma_state_prepare(void **checkpoint_state, mma_state_algorithm algorithm,
                               unsigned n, unsigned m, double **workspace,
                               mma_state **state)
{
    mma_state *s;
    size_t workspace_len = mma_state_workspace_len(n, m);

    if (!checkpoint_state || !workspace || !state) return NLOPT_INVALID_ARGS;
    if (*checkpoint_state)
        return mma_state_restore(*checkpoint_state, algorithm, n, m, workspace, state);

    s = (mma_state *) calloc(1, sizeof(mma_state));
    if (!s) return NLOPT_OUT_OF_MEMORY;

    s->workspace = (double *) malloc(sizeof(double) * workspace_len);
    if (!s->workspace) {
        free(s);
        return NLOPT_OUT_OF_MEMORY;
    }

    s->magic = MMA_STATE_MAGIC;
    s->algorithm = (unsigned) algorithm;
    s->n = n;
    s->m = m;
    s->workspace_len = workspace_len;
    *checkpoint_state = s;
    *workspace = s->workspace;
    *state = s;
    return NLOPT_SUCCESS;
}

void mma_state_save(mma_state *state, double rho, unsigned k,
                    double infeasibility, int feasible, double fcur,
                    double minf)
{
    if (!state) return;
    state->rho = rho;
    state->k = k;
    state->infeasibility = infeasibility;
    state->feasible = feasible;
    state->fcur = fcur;
    state->minf = minf;
}

void mma_state_free(void *checkpoint_state)
{
    mma_state_clear((mma_state *) checkpoint_state);
}

void *mma_state_clone(const void *checkpoint_state)
{
    const mma_state *src = (const mma_state *) checkpoint_state;
    mma_state *dst;

    if (!src || src->magic != MMA_STATE_MAGIC || !src->workspace) return NULL;

    dst = (mma_state *) malloc(sizeof(mma_state));
    if (!dst) return NULL;
    *dst = *src;

    dst->workspace = (double *) malloc(sizeof(double) * src->workspace_len);
    if (!dst->workspace) {
        free(dst);
        return NULL;
    }
    memcpy(dst->workspace, src->workspace, sizeof(double) * src->workspace_len);
    return dst;
}

nlopt_result mma_state_serialized_size(const void *checkpoint_state, size_t *nbytes)
{
    const mma_state *state = (const mma_state *) checkpoint_state;

    if (!state || !nbytes || state->magic != MMA_STATE_MAGIC || !state->workspace)
        return NLOPT_INVALID_ARGS;

    *nbytes = sizeof(mma_state_serial_header) + sizeof(double) * state->workspace_len;
    return NLOPT_SUCCESS;
}

nlopt_result mma_state_serialize(const void *checkpoint_state, void *buffer, size_t nbytes)
{
    const mma_state *state = (const mma_state *) checkpoint_state;
    mma_state_serial_header header;
    size_t required;

    if (mma_state_serialized_size(checkpoint_state, &required) < 0)
        return NLOPT_INVALID_ARGS;
    if (!buffer || nbytes < required) return NLOPT_INVALID_ARGS;

    header.magic = MMA_STATE_SERIAL_MAGIC;
    header.version = MMA_STATE_SERIAL_VERSION;
    header.state_magic = state->magic;
    header.algorithm = state->algorithm;
    header.n = state->n;
    header.m = state->m;
    header.workspace_len = state->workspace_len;
    header.rho = state->rho;
    header.k = state->k;
    header.infeasibility = state->infeasibility;
    header.feasible = state->feasible;
    header.fcur = state->fcur;
    header.minf = state->minf;

    memcpy(buffer, &header, sizeof(header));
    memcpy((char *) buffer + sizeof(header), state->workspace,
           sizeof(double) * state->workspace_len);
    return NLOPT_SUCCESS;
}

nlopt_result mma_state_deserialize(const void *buffer, size_t nbytes, void **checkpoint_state)
{
    const mma_state_serial_header *header = (const mma_state_serial_header *) buffer;
    mma_state *state;
    size_t required;

    if (!buffer || !checkpoint_state || nbytes < sizeof(mma_state_serial_header))
        return NLOPT_INVALID_ARGS;
    if (header->magic != MMA_STATE_SERIAL_MAGIC ||
        header->version != MMA_STATE_SERIAL_VERSION ||
        header->state_magic != MMA_STATE_MAGIC ||
        (header->algorithm != (unsigned) MMA_STATE_ALGORITHM_MMA &&
         header->algorithm != (unsigned) MMA_STATE_ALGORITHM_CCSAQ))
        return NLOPT_INVALID_ARGS;

    if (header->workspace_len != mma_state_workspace_len(header->n, header->m))
        return NLOPT_INVALID_ARGS;

    required = sizeof(mma_state_serial_header) + sizeof(double) * header->workspace_len;
    if (nbytes != required) return NLOPT_INVALID_ARGS;

    state = (mma_state *) calloc(1, sizeof(mma_state));
    if (!state) return NLOPT_OUT_OF_MEMORY;
    state->workspace = (double *) malloc(sizeof(double) * header->workspace_len);
    if (!state->workspace) {
        free(state);
        return NLOPT_OUT_OF_MEMORY;
    }

    state->magic = header->state_magic;
    state->algorithm = header->algorithm;
    state->n = header->n;
    state->m = header->m;
    state->workspace_len = header->workspace_len;
    state->rho = header->rho;
    state->k = header->k;
    state->infeasibility = header->infeasibility;
    state->feasible = header->feasible;
    state->fcur = header->fcur;
    state->minf = header->minf;
    memcpy(state->workspace, (const char *) buffer + sizeof(*header),
           sizeof(double) * state->workspace_len);

    if (*checkpoint_state)
        mma_state_free(*checkpoint_state);
    *checkpoint_state = state;
    return NLOPT_SUCCESS;
}
