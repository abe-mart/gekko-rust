/* Linear model predictive controller for very small microcontrollers (Arduino Uno R3: 2 KB RAM).
 *
 * Include it through a file written by build_linear.py, which defines the sizes (LMPC_*) and the
 * constant tables. Plain C, single precision, no heap; tables stay in flash on AVR.
 *
 * The linearized problem has been reduced to the free input moves z on the PC, as
 *
 *     minimize 1/2 z'Hz - (K theta)'Hz   subject to  lo <= A z <= hi,
 *
 * with theta = (state, previous input, set point minus bias, 1), all relative to the operating
 * point. A holds input limits, move limits and output limits. The device solves the dual by
 * coordinate ascent (Hildreth 1957; Luenberger & Ye, Linear and Nonlinear Programming, ch. 14):
 * for one limit at a time, change its multiplier so that the limit holds exactly. Limits that do
 * not bind cost a comparison. H itself is not needed, only its inverse.
 */
#ifndef LINEAR_MPC_H
#define LINEAR_MPC_H

#include <math.h>
#include <stdint.h>
#include <string.h>

#ifdef __AVR__
#include <avr/pgmspace.h>
#define LMPC_F(a) pgm_read_float(&(a))
#define LMPC_B(a) pgm_read_byte(&(a))
#else
#define LMPC_F(a) (a)
#define LMPC_B(a) (a)
#endif

enum {
    LMPC_CONVERGED = 0,       /* optimal for the linearized model, all limits held */
    LMPC_ITERATION_LIMIT = 1, /* inputs within their limits, but not optimal to the tolerance */
    LMPC_LIMIT_VIOLATED = 3,  /* as above, and an output or later-move limit is not held */
    LMPC_INVALID_INPUT = 5    /* a measurement or set point is not finite; inputs repeated */
};

typedef struct {
    float x[LMPC_NX];   /* model state */
    float w[LMPC_NU];   /* inputs applied last */
    float bias[LMPC_NY];
    float z[LMPC_NZ];   /* planned free moves */
    float box[LMPC_NZ]; /* multipliers, positive at an upper limit */
#if LMPC_MOVES
    float move[LMPC_NZ];
#endif
#if LMPC_NS
    float out[LMPC_N * LMPC_NS];
#endif
    uint16_t sweeps;
    float violation; /* largest one, in units of the tolerance */
} lmpc_t;

static void lmpc_reset(lmpc_t *c, const float *x, const float *u) {
    memset(c, 0, sizeof *c);
    for (uint8_t i = 0; i < LMPC_NX; i++) c->x[i] = x[i] - LMPC_F(LMPC_XOP[i]);
    for (uint8_t j = 0; j < LMPC_NU; j++) c->w[j] = u[j] - LMPC_F(LMPC_UOP[j]);
}

static void lmpc_init(lmpc_t *c) {
    float x[LMPC_NX], u[LMPC_NU];
    for (uint8_t i = 0; i < LMPC_NX; i++) x[i] = LMPC_F(LMPC_X0[i]);
    for (uint8_t j = 0; j < LMPC_NU; j++) u[j] = LMPC_F(LMPC_U0[j]);
    lmpc_reset(c, x, u);
}

/* z -= d * (column i of the inverse Hessian), stored as a packed lower triangle. */
static void lmpc_column(float *z, uint8_t i, float d) {
    uint16_t at = (uint16_t)i * (i + 1) / 2;
    for (uint8_t j = 0; j < LMPC_NZ; j++) {
        z[j] -= d * LMPC_F(LMPC_HINV[at]);
        at += j < i ? 1 : j + 1;
    }
}

/* New multiplier of lo <= v <= hi, where v falls by `gain` per unit of multiplier. */
static float lmpc_multiplier(float lam, float v, float lo, float hi, float gain) {
    float up = lam + (v - hi) / gain;
    if (up > 0) return up;
    float down = lam + (v - lo) / gain;
    return down < 0 ? down : 0;
}

#if LMPC_NS
static float lmpc_output(const lmpc_t *c, uint16_t r, const float *z) {
    float v = LMPC_F(LMPC_S0[r]);
    for (uint8_t i = 0; i < LMPC_NX; i++) v += LMPC_F(LMPC_SX[r][i]) * c->x[i];
    for (uint8_t i = 0; i < LMPC_NZ; i++) v += LMPC_F(LMPC_SZ[r][i]) * z[i];
    return v;
}
#endif

/* Limits of the free move i; the first move of an input also respects its move limits. */
static void lmpc_box(const lmpc_t *c, uint8_t i, float *lo, float *hi) {
    uint8_t j = LMPC_B(LMPC_INPUT[i]);
    *lo = LMPC_F(LMPC_UMIN[j]);
    *hi = LMPC_F(LMPC_UMAX[j]);
#if LMPC_MOVES
    if (i < LMPC_NU) { /* the first moves come first */
        float down = c->w[j] - LMPC_F(LMPC_DOWN[i]), up = c->w[j] + LMPC_F(LMPC_UP[i]);
        if (up < *hi) *hi = up < down ? down : up;
        if (*hi < down) *hi = down;
        if (down > *lo) *lo = down;
        if (*lo > *hi) *lo = *hi;
    }
#else
    (void)c;
#endif
}

/* One pass over all limits. Returns whether a limited value moved by more than its tolerance. */
static uint8_t lmpc_sweep(lmpc_t *c) {
    uint8_t busy = 0;
    float *z = c->z;
#if LMPC_NS
    for (uint16_t r = 0; r < LMPC_N * LMPC_NS; r++) {
        uint8_t s = r % LMPC_NS;
        float gain = LMPC_F(LMPC_SGAIN[r]);
        if (gain <= 0) continue; /* the inputs have no effect on it */
        float v = lmpc_output(c, r, z);
        float l =
            lmpc_multiplier(c->out[r], v, LMPC_F(LMPC_SMIN[s]), LMPC_F(LMPC_SMAX[s]), gain);
        float d = l - c->out[r];
        if (d != 0) {
            c->out[r] = l;
            for (uint8_t i = 0; i < LMPC_NZ; i++) z[i] -= d * LMPC_F(LMPC_SK[r][i]);
            busy |= fabsf(d * gain) > LMPC_F(LMPC_STOL[s]);
        }
    }
#endif
#if LMPC_MOVES
    for (uint8_t i = LMPC_NU; i < LMPC_NZ; i++) {
        uint8_t p = LMPC_B(LMPC_BEFORE[i]);
        float gain = LMPC_F(LMPC_MGAIN[i]);
        float l = lmpc_multiplier(c->move[i], z[i] - z[p], -LMPC_F(LMPC_DOWN[i]),
                                  LMPC_F(LMPC_UP[i]), gain);
        float d = l - c->move[i];
        if (d != 0) {
            c->move[i] = l;
            lmpc_column(z, i, d);
            lmpc_column(z, p, -d);
            busy |= fabsf(d * gain) > LMPC_F(LMPC_UTOL[LMPC_B(LMPC_INPUT[i])]);
        }
    }
#endif
    for (uint8_t i = 0; i < LMPC_NZ; i++) {
        float lo, hi, gain = LMPC_F(LMPC_HINV[(uint16_t)i * (i + 3) / 2]);
        lmpc_box(c, i, &lo, &hi);
        float l = lmpc_multiplier(c->box[i], z[i], lo, hi, gain);
        float d = l - c->box[i];
        if (d != 0) {
            c->box[i] = l;
            lmpc_column(z, i, d);
            busy |= fabsf(d * gain) > LMPC_F(LMPC_UTOL[LMPC_B(LMPC_INPUT[i])]);
        }
    }
    return busy;
}

/* The minimizer of the Lagrangian for the current multipliers and data. */
static void lmpc_start(lmpc_t *c, const float *sp) {
    for (uint8_t i = 0; i < LMPC_NZ; i++) {
        const float *k = LMPC_K[i];
        float v = LMPC_F(k[LMPC_NX + LMPC_NU + LMPC_NY]);
        for (uint8_t j = 0; j < LMPC_NX; j++) v += LMPC_F(k[j]) * c->x[j];
        for (uint8_t j = 0; j < LMPC_NU; j++) v += LMPC_F(k[LMPC_NX + j]) * c->w[j];
        for (uint8_t j = 0; j < LMPC_NY; j++)
            v += LMPC_F(k[LMPC_NX + LMPC_NU + j]) * (sp[j] - c->bias[j] - LMPC_F(LMPC_YOP[j]));
        c->z[i] = v;
    }
    for (uint8_t i = 0; i < LMPC_NZ; i++) {
        if (c->box[i] != 0) lmpc_column(c->z, i, c->box[i]);
#if LMPC_MOVES
        if (c->move[i] != 0) {
            lmpc_column(c->z, i, c->move[i]);
            lmpc_column(c->z, LMPC_B(LMPC_BEFORE[i]), -c->move[i]);
        }
#endif
    }
#if LMPC_NS
    for (uint16_t r = 0; r < LMPC_N * LMPC_NS; r++)
        if (c->out[r] != 0)
            for (uint8_t i = 0; i < LMPC_NZ; i++) c->z[i] -= c->out[r] * LMPC_F(LMPC_SK[r][i]);
#endif
}

static uint8_t lmpc_finite(const float *v, uint8_t n) {
    while (n--)
        if (!isfinite(v[n])) return 0;
    return 1;
}

/* Solve from the current state; u gets the inputs to apply now. The model does not advance. */
static uint8_t lmpc_solve(lmpc_t *c, const float *sp, float *u) {
    uint8_t busy = 1;
    if (!lmpc_finite(sp, LMPC_NY)) {
        for (uint8_t j = 0; j < LMPC_NU; j++) u[j] = c->w[j] + LMPC_F(LMPC_UOP[j]);
        return LMPC_INVALID_INPUT;
    }
    lmpc_start(c, sp);
    for (c->sweeps = 0; busy && c->sweeps < LMPC_MAX_SWEEPS; c->sweeps++) busy = lmpc_sweep(c);

    /* Largest violation, before the inputs are put exactly within their limits. */
    c->violation = 0;
#if LMPC_NS
    for (uint16_t r = 0; r < LMPC_N * LMPC_NS; r++) {
        uint8_t s = r % LMPC_NS;
        float v = lmpc_output(c, r, c->z), tol = LMPC_F(LMPC_STOL[s]);
        c->violation = fmaxf(c->violation, (v - LMPC_F(LMPC_SMAX[s])) / tol);
        c->violation = fmaxf(c->violation, (LMPC_F(LMPC_SMIN[s]) - v) / tol);
    }
#endif
#if LMPC_MOVES
    for (uint8_t i = LMPC_NU; i < LMPC_NZ; i++) {
        float d = c->z[i] - c->z[LMPC_B(LMPC_BEFORE[i])];
        float tol = LMPC_F(LMPC_UTOL[LMPC_B(LMPC_INPUT[i])]);
        c->violation = fmaxf(c->violation, (d - LMPC_F(LMPC_UP[i])) / tol);
        c->violation = fmaxf(c->violation, (-LMPC_F(LMPC_DOWN[i]) - d) / tol);
    }
#endif
    for (uint8_t i = 0; i < LMPC_NZ; i++) {
        float lo, hi;
        lmpc_box(c, i, &lo, &hi);
        c->z[i] = fminf(fmaxf(c->z[i], lo), hi);
    }
    for (uint8_t j = 0; j < LMPC_NU; j++) u[j] = c->z[j] + LMPC_F(LMPC_UOP[j]);
    if (c->violation > 2) return LMPC_LIMIT_VIOLATED;
    return busy ? LMPC_ITERATION_LIMIT : LMPC_CONVERGED;
}

/* The next cycle starts from this one's multipliers, moved up by one step. */
static void lmpc_shift(float *v, uint16_t n, uint16_t by) {
#if LMPC_SHIFT
    memmove(v, v + by, (n - by) * sizeof *v);
#else
    (void)v, (void)n, (void)by;
#endif
}

/* One control cycle: correct the model with the measurements y (GEKKO's output bias), solve, and
 * advance the model by one step under the returned inputs. */
static uint8_t lmpc_step(lmpc_t *c, const float *sp, const float *y, float *u) {
    float next[LMPC_NX];
    uint8_t status = LMPC_INVALID_INPUT;
    if (lmpc_finite(y, LMPC_NY)) {
        for (uint8_t i = 0; i < LMPC_NY; i++) {
            float v = y[i] - LMPC_F(LMPC_YOP[i]);
            for (uint8_t j = 0; j < LMPC_NX; j++) v -= LMPC_F(LMPC_C[i][j]) * c->x[j];
            for (uint8_t j = 0; j < LMPC_NU; j++) v -= LMPC_F(LMPC_D[i][j]) * c->w[j];
            if (LMPC_B(LMPC_FEEDBACK[i])) c->bias[i] = v;
        }
        status = lmpc_solve(c, sp, u);
    } else {
        for (uint8_t j = 0; j < LMPC_NU; j++) u[j] = c->w[j] + LMPC_F(LMPC_UOP[j]);
    }
    for (uint8_t j = 0; j < LMPC_NU; j++) c->w[j] = u[j] - LMPC_F(LMPC_UOP[j]);
    for (uint8_t i = 0; i < LMPC_NX; i++) {
        next[i] = LMPC_F(LMPC_F0[i]);
        for (uint8_t j = 0; j < LMPC_NX; j++) next[i] += LMPC_F(LMPC_A[i][j]) * c->x[j];
        for (uint8_t j = 0; j < LMPC_NU; j++) next[i] += LMPC_F(LMPC_BU[i][j]) * c->w[j];
    }
    memcpy(c->x, next, sizeof next);
    if (status == LMPC_LIMIT_VIOLATED) {
        /* Multipliers of limits that cannot be met grow without end: do not carry them over. */
        memset(c->box, 0, sizeof c->box);
#if LMPC_MOVES
        memset(c->move, 0, sizeof c->move);
#endif
#if LMPC_NS
        memset(c->out, 0, sizeof c->out);
#endif
        return status;
    }
    lmpc_shift(c->box, LMPC_NZ, LMPC_NU);
#if LMPC_MOVES
    lmpc_shift(c->move, LMPC_NZ, LMPC_NU);
    for (uint8_t j = 0; j < LMPC_NU; j++) c->move[j] = 0; /* the first move is a box limit */
#endif
#if LMPC_NS
    lmpc_shift(c->out, LMPC_N * LMPC_NS, LMPC_NS);
#endif
    return status;
}

#endif
