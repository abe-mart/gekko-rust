/* Model predictive control on very small microcontrollers (Arduino Uno R3: 8 bits, 2 KB RAM).
 *
 * Include it through a file written by build_small.py, which defines the sizes (LMPC_*) and the
 * constant tables. Plain C, no heap; tables stay in flash on AVR. Two controllers share the
 * integer solver for the limits:
 *
 * - LMPC_NONLINEAR 0: linear models at LMPC_POINTS operating points; each cycle uses the nearest.
 * - LMPC_NONLINEAR 1: "pseudo-NMPC". Each cycle simulates the nonlinear model along the last plan,
 *   computes the exact gradient of the nonlinear problem backwards along it (adjoint), and corrects
 *   the plan with a stored inverse Hessian. This is sequential quadratic programming with a fixed
 *   Hessian, one or a few iterations per cycle (Diehl et al., J. Process Control 12:577, 2002;
 *   Bock et al., "Constrained optimal feedback control of systems governed by large differential
 *   algebraic equations", 2007). Where it converges, it converges to the nonlinear solution.
 *
 * The limits. Every limited quantity (input, input move, output) is a row v_r, scaled so that one
 * unit of its multiplier moves it by one unit. The matrix G of what multiplier s does to row r then
 * has a unit diagonal and entries within [-1, 1]: 16-bit fractions. The quadratic program is solved
 * by coordinate ascent on its dual (Hildreth 1957; Luenberger & Ye, Linear and Nonlinear
 * Programming, ch. 14): for one row at a time, change its multiplier so that its limit holds. A
 * row that does not bind costs one comparison.
 *
 * Fixed point: rows are int32 in units of 1/LMPC_SCALE; multipliers are int32 in units 128 times
 * larger, so that a change times an entry of G is a 16 x 16 bit product.
 */
#ifndef SMALL_MPC_H
#define SMALL_MPC_H

#include <math.h>
#include <stdint.h>
#include <string.h>

#ifdef __AVR__
#include <avr/pgmspace.h>
#define LMPC_F(a) pgm_read_float(&(a))
#define LMPC_B(a) pgm_read_byte(&(a))
#define LMPC_W(a) ((int16_t)pgm_read_word(&(a)))
#define LMPC_L(a) ((int32_t)pgm_read_dword(&(a)))
#else
#define LMPC_F(a) (a)
#define LMPC_B(a) (a)
#define LMPC_W(a) (a)
#define LMPC_L(a) (a)
#endif

#define LMPC_NONE INT32_MAX /* no limit */
/* Largest change of a row by one of the states, inputs or set points: their sum must fit. */
#define LMPC_BIG (0x40000000L / (LMPC_NX + LMPC_NU + LMPC_NY))

enum {
    LMPC_CONVERGED = 0,       /* optimal for the model in use, all limits held */
    LMPC_ITERATION_LIMIT = 1, /* inputs within their limits, but not optimal to the tolerance */
    LMPC_LIMIT_VIOLATED = 3,  /* as above, and an output or later-move limit is not held */
    LMPC_MODEL_FAILURE = 4,   /* the nonlinear model could not be simulated; inputs repeated */
    LMPC_INVALID_INPUT = 5    /* a measurement or set point is not finite; inputs repeated */
};

typedef struct {
    float x[LMPC_NX]; /* model state */
    float w[LMPC_NU]; /* inputs applied last */
    float bias[LMPC_NY + 1];
#if LMPC_NP
    float p[LMPC_NP]; /* parameters of the nonlinear model; the linear models have them built in */
#endif
    int32_t v[LMPC_M];   /* limited quantities */
    int32_t lam[LMPC_M]; /* their multipliers, positive at an upper limit */
    int32_t lo[LMPC_NU], hi[LMPC_NU]; /* limits of the first inputs, with their move limits */
#if LMPC_NONLINEAR
    float z[LMPC_NZ];             /* planned inputs */
    float path[LMPC_N][LMPC_NX]; /* the simulated states */
    uint8_t planned; /* whether z holds a plan */
    uint8_t iterations;
#endif
    uint8_t point;
    uint16_t sweeps;
    float violation; /* largest one, in units of the tolerance */
    float change;    /* largest change of the plan by the last iteration, likewise */
} lmpc_t;

/* Forget the last plan. */
static void lmpc_restart(lmpc_t *c) {
    memset(c->lam, 0, sizeof c->lam);
#if LMPC_NONLINEAR
    c->planned = 0;
#endif
}

static void lmpc_reset(lmpc_t *c, const float *x, const float *u) {
    memset(c->bias, 0, sizeof c->bias);
    memcpy(c->x, x, sizeof c->x);
    memcpy(c->w, u, sizeof c->w);
    lmpc_restart(c);
}

static void lmpc_init(lmpc_t *c) {
    float x[LMPC_NX], u[LMPC_NU];
    for (uint8_t i = 0; i < LMPC_NX; i++) x[i] = LMPC_F(LMPC_X0[i]);
    for (uint8_t j = 0; j < LMPC_NU; j++) u[j] = LMPC_F(LMPC_U0[j]);
#if LMPC_NP
    for (uint8_t i = 0; i < LMPC_NP; i++) c->p[i] = LMPC_F(LMPC_P[i]);
#endif
    lmpc_reset(c, x, u);
}

/* ---- The limits: integer arithmetic only ---- */

/* v -= d G_r, for a change d of multiplier r. G is stored as a packed lower triangle. */
static void lmpc_column(const lmpc_t *c, int32_t *v, uint8_t r, int32_t d) {
    uint16_t at = (uint16_t)r * (r + 1) / 2;
    const int16_t *g = &LMPC_G[c->point][at];
    uint8_t fine = d < 32768 && d >= -32768;
    /* Beyond 16 bits, use the upper ones and leave the rest to the next visit of the row. */
    int16_t m = fine ? (int16_t)d : (int16_t)(d >> 8);
    uint16_t next = 1;
    for (uint8_t s = 0; s < LMPC_M; s++) {
        int32_t change = (int32_t)m * LMPC_W(*g);
        v[s] -= fine ? change >> 8 : change;
        if (s >= r) next = s + 1;
        g += next;
    }
}

/* The largest change `lmpc_column` can represent, and what it makes of d. */
static int32_t lmpc_rounded(int32_t d) {
    if (d < 32768 && d >= -32768) return d;
    if (d > 0x7fff00L) return 0x7fff00L;
    if (d < -0x7fff00L) return -0x7fff00L;
    return d & ~0xffL;
}

/* One pass over all limits. Returns whether a row moved by more than its tolerance. */
static uint8_t lmpc_sweep(lmpc_t *c) {
    uint8_t busy = 0;
    for (uint8_t r = 0; r < LMPC_M; r++) {
        int32_t v = c->v[r], lam = c->lam[r], l = 0, lo, hi;
        if (r < LMPC_NU) {
            lo = c->lo[r];
            hi = c->hi[r];
        } else {
            lo = LMPC_L(LMPC_LO[c->point][r]);
            hi = LMPC_L(LMPC_HI[c->point][r]);
        }
        if (lam == 0 && v <= hi && v >= lo) continue;
        if (hi != LMPC_NONE) {
            l = lam + ((v - hi) >> 7);
            if (l < 0) l = 0;
        }
        if (l == 0 && lo != -LMPC_NONE) {
            l = lam + ((v - lo) >> 7);
            if (l > 0) l = 0;
        }
        int32_t d = lmpc_rounded(l - lam);
        if (d == 0) continue;
        c->lam[r] = lam + d;
        lmpc_column(c, c->v, r, d);
        uint16_t tol = (uint16_t)LMPC_W(LMPC_TOL[c->point][r]);
        if (d > (int32_t)tol || d < -(int32_t)tol) busy = 1;
    }
    return busy;
}

/* A row value in fixed point. */
static int32_t lmpc_fixed(float v) {
    v *= LMPC_SCALE;
    if (v >= 0x1p30f) return 0x40000000L;
    if (v <= -0x1p30f) return -0x40000000L;
    return (int32_t)v;
}

static uint8_t lmpc_quadratic(lmpc_t *c) {
    uint8_t busy = 1;
    uint16_t n = 0;
    for (; busy && n < LMPC_MAX_SWEEPS; n++) busy = lmpc_sweep(c);
    c->sweeps += n;
    return busy;
}

/* ---- Common to both controllers ---- */

static uint8_t lmpc_finite(const float *v, uint8_t n) {
    while (n--)
        if (!isfinite(v[n])) return 0;
    return 1;
}

/* The stored point nearest to the state, the last inputs and the set points. */
static uint8_t lmpc_nearest(const lmpc_t *c, const float *sp) {
    uint8_t best = 0;
#if LMPC_POINTS > 1
    float least = INFINITY;
    for (uint8_t p = 0; p < LMPC_POINTS; p++) {
        float sum = 0;
        for (uint8_t i = 0; i < LMPC_NX + LMPC_NU + LMPC_NY; i++) {
            float v = i < LMPC_NX             ? c->x[i]
                      : i < LMPC_NX + LMPC_NU ? c->w[i - LMPC_NX]
                                              : sp[i - LMPC_NX - LMPC_NU] - c->bias[i - LMPC_NX - LMPC_NU];
            v = (v - LMPC_F(LMPC_AT[p][i])) * LMPC_F(LMPC_NEAR[i]);
            sum += v * v;
        }
        if (sum < least) least = sum, best = p;
    }
#else
    (void)c, (void)sp;
#endif
    return best;
}

/* Limits of the first inputs, which also respect their move limits. */
static void lmpc_first_limits(lmpc_t *c) {
    for (uint8_t j = 0; j < LMPC_NU; j++) {
        float lo = LMPC_F(LMPC_UMIN[j]), hi = LMPC_F(LMPC_UMAX[j]);
        float down = c->w[j] - LMPC_F(LMPC_DOWN[j]), up = c->w[j] + LMPC_F(LMPC_UP[j]);
        hi = fmaxf(fminf(hi, up), down);
        lo = fminf(fmaxf(lo, down), hi);
        float offset = LMPC_F(LMPC_OFFSET[c->point][j]), gain = LMPC_F(LMPC_GAIN[c->point][j]);
        c->lo[j] = isfinite(lo) ? lmpc_fixed((lo - offset) / gain) : -LMPC_NONE;
        c->hi[j] = isfinite(hi) ? lmpc_fixed((hi - offset) / gain) : LMPC_NONE;
    }
}

/* Largest violation of a limit, in tolerances. */
static float lmpc_violation(const lmpc_t *c) {
    float worst = 0;
    for (uint8_t r = LMPC_NU; r < LMPC_M; r++) {
        int32_t lo = LMPC_L(LMPC_LO[c->point][r]), hi = LMPC_L(LMPC_HI[c->point][r]), over = 0;
        if (c->v[r] > hi) over = c->v[r] - hi;
        if (c->v[r] < lo) over = lo - c->v[r];
        if (over) {
            float tol = (uint16_t)LMPC_W(LMPC_TOL[c->point][r]) * 128.0f;
            worst = fmaxf(worst, over / tol);
        }
    }
    return worst;
}

/* The value of input row r in the units of the model, within the limits of the input. */
static float lmpc_input(const lmpc_t *c, uint8_t r) {
    int32_t v = c->v[r];
    if (r < LMPC_NU) {
        if (v > c->hi[r]) v = c->hi[r];
        if (v < c->lo[r]) v = c->lo[r];
    }
    float u = v * (1.0f / LMPC_SCALE) * LMPC_F(LMPC_GAIN[c->point][r]) +
              LMPC_F(LMPC_OFFSET[c->point][r]);
    uint8_t j = LMPC_B(LMPC_INPUT[r]);
    return fmaxf(fminf(u, LMPC_F(LMPC_UMAX[j])), LMPC_F(LMPC_UMIN[j]));
}

#if LMPC_NONLINEAR
/* ---- The nonlinear model ---- */

/* Solve a x = b in place, with partial pivoting. */
static uint8_t lmpc_gauss(float a[LMPC_NX][LMPC_NX], float *b) {
    for (uint8_t k = 0; k < LMPC_NX; k++) {
        uint8_t p = k;
        for (uint8_t i = k + 1; i < LMPC_NX; i++)
            if (fabsf(a[i][k]) > fabsf(a[p][k])) p = i;
        if (!(fabsf(a[p][k]) > 0)) return 0;
        if (p != k) {
            float t = b[k];
            b[k] = b[p];
            b[p] = t;
            for (uint8_t j = k; j < LMPC_NX; j++) {
                t = a[k][j];
                a[k][j] = a[p][j];
                a[p][j] = t;
            }
        }
        for (uint8_t i = k + 1; i < LMPC_NX; i++) {
            if (a[i][k] == 0) continue;
            float f = a[i][k] / a[k][k];
            for (uint8_t j = k + 1; j < LMPC_NX; j++) a[i][j] -= f * a[k][j];
            b[i] -= f * b[k];
        }
    }
    for (uint8_t k = LMPC_NX; k-- > 0;) {
        for (uint8_t j = k + 1; j < LMPC_NX; j++) b[k] -= a[k][j] * b[j];
        b[k] /= a[k][k];
    }
    return 1;
}

/* One implicit Euler step by Newton's method from the guess in x. A Newton step that makes the
 * residual larger, or leaves the domain of the model, is halved: next to a singular step matrix (an
 * unstable model with long steps) a full one may end at another root of the equations. */
static uint8_t lmpc_integrate(const lmpc_t *c, const float *before, const float *u, float h,
                              float *x) {
    float f[LMPC_NX], a[LMPC_NX][LMPC_NX], step[LMPC_NX], last = INFINITY, residual = INFINITY;
    (void)c;
    for (uint8_t n = 0; n < 25; n++) {
        lmpc_dynamics(x, u, LMPC_PARAMETERS(c), f, a);
        float size = 0;
        for (uint8_t i = 0; i < LMPC_NX; i++) {
            f[i] = (before[i] - x[i]) + h * f[i];
            /* fmaxf ignores NaN, so add instead. */
            size += fabsf(f[i]) / fmaxf(fabsf(x[i]), 1);
        }
        if (n > 0 && !(size <= residual + 1e-5f)) {
            for (uint8_t i = 0; i < LMPC_NX; i++) x[i] -= step[i] *= 0.5f;
            continue;
        }
        if (!isfinite(size)) return 0;
        residual = size;
        size = 0;
        for (uint8_t i = 0; i < LMPC_NX; i++) {
            step[i] = f[i];
            for (uint8_t j = 0; j < LMPC_NX; j++) a[i][j] = (i == j) - h * a[i][j];
        }
        if (!lmpc_gauss(a, step) || !lmpc_finite(step, LMPC_NX)) return 0;
        for (uint8_t i = 0; i < LMPC_NX; i++) {
            x[i] += step[i];
            size = fmaxf(size, fabsf(step[i]) / fmaxf(fabsf(x[i]), 1));
        }
        /* Rounding may hold the step above the first tolerance next to a singular matrix. */
        if (size <= 2e-6f || (size <= 1e-4f && size > 0.5f * last)) return 1;
        last = size;
    }
    return 0;
}

static float lmpc_step_length(uint8_t k) { return LMPC_F(LMPC_H[k]); }

/* Put the inputs of step k into u, going forwards. *i counts the free moves passed. */
static void lmpc_inputs(const lmpc_t *c, uint8_t k, uint8_t *i, float *u) {
    for (uint8_t j = 0; j < LMPC_NU; j++)
        if (LMPC_B(LMPC_ALLOWED[k][j])) u[j] = c->z[(*i)++];
}

/* Start from the stored plan of the nearest point (hold = 0), or hold the last inputs. */
static void lmpc_first_plan(lmpc_t *c, uint8_t hold) {
    lmpc_restart(c);
    for (uint8_t i = 0; i < LMPC_NZ; i++)
        c->z[i] = hold ? c->w[LMPC_B(LMPC_INPUT[i])] : LMPC_F(LMPC_PLAN[c->point][i]);
}

/* Simulate the plan: fills the path and the current value of every row. */
static uint8_t __attribute__((noinline)) lmpc_simulate(lmpc_t *c) {
    float x[LMPC_NX], u[LMPC_NU];
    uint8_t i = 0;
    const float *before = c->x;
    for (uint8_t k = 0; k < LMPC_N; k++) {
        lmpc_inputs(c, k, &i, u);
        memcpy(x, c->planned ? c->path[k] : before, sizeof x); /* Newton's first guess */
        if (!lmpc_integrate(c, before, u, lmpc_step_length(k), x)) return 0;
        memcpy(c->path[k], x, sizeof x);
        before = c->path[k];
#if LMPC_NS
        float y[LMPC_NC];
        lmpc_outputs(x, u, LMPC_PARAMETERS(c), y);
        for (uint8_t s = 0; s < LMPC_NS; s++) {
            uint8_t r = LMPC_M - (LMPC_N - k) * LMPC_NS + s;
            c->v[r] = lmpc_fixed((y[LMPC_B(LMPC_LIMITED[s])] - LMPC_F(LMPC_OFFSET[c->point][r])) /
                                 LMPC_F(LMPC_GAIN[c->point][r]));
        }
#endif
    }
    for (uint8_t r = 0; r < LMPC_M - LMPC_N * LMPC_NS; r++) {
        float v;
        if (r < LMPC_NZ) {
            v = c->z[r];
        } else {
            uint8_t b = r - LMPC_NZ + LMPC_NU;
            v = c->z[b] - c->z[LMPC_B(LMPC_BEFORE[b])];
        }
        c->v[r] = lmpc_fixed((v - LMPC_F(LMPC_OFFSET[c->point][r])) / LMPC_F(LMPC_GAIN[c->point][r]));
    }
    return 1;
}

static float lmpc_price(const lmpc_t *c, uint8_t r) {
    return c->lam[r] == 0 ? 0 : c->lam[r] * (128.0f / LMPC_SCALE) / LMPC_F(LMPC_GAIN[c->point][r]);
}

/* Gradient of the Lagrangian of the nonlinear problem along the path, by the adjoint equations,
 * and the Newton step for the current multipliers: v -= G (gradient). */
static uint8_t __attribute__((noinline)) lmpc_correct(lmpc_t *c, const float *sp) {
    float p[LMPC_NX] = {0}, gu[LMPC_NU] = {0}, u[LMPC_NU], start[LMPC_NC + 1];
    uint8_t at[LMPC_NU]; /* the free move in effect for each input */
    lmpc_outputs(c->x, c->w, LMPC_PARAMETERS(c), start);
    for (uint8_t i = 0; i < LMPC_NZ; i++) at[LMPC_B(LMPC_INPUT[i])] = i;
    for (uint8_t k = LMPC_N; k-- > 0;) {
        const float *x = c->path[k];
        float h = lmpc_step_length(k);
        for (uint8_t j = 0; j < LMPC_NU; j++) u[j] = c->z[at[j]];
        {
            float y[LMPC_NC + 1], cx[LMPC_NC + 1][LMPC_NX], cu[LMPC_NC + 1][LMPC_NU], g[LMPC_NX];
            float gv[LMPC_NU];
            lmpc_cost_gradient(x, u, LMPC_PARAMETERS(c), g, gv);
            for (uint8_t i = 0; i < LMPC_NX; i++) p[i] += g[i];
            for (uint8_t j = 0; j < LMPC_NU; j++) gu[j] += gv[j] + LMPC_F(LMPC_UCOST[j]);
            lmpc_outputs(x, u, LMPC_PARAMETERS(c), y);
            lmpc_output_jacobians(x, u, LMPC_PARAMETERS(c), cx, cu);
            for (uint8_t i = 0; i < LMPC_NC; i++) {
                float s = 0;
                if (i < LMPC_NY) {
                    float r = sp[i] - c->bias[i];
                    if (LMPC_B(LMPC_RECENTER[i])) r += (start[i] - r) * LMPC_F(LMPC_DECAY[k][i]);
                    s = 2 * LMPC_F(LMPC_WEIGHT[k][i]) * (y[i] - r) + LMPC_F(LMPC_CCOST[k][i]);
                }
#if LMPC_NS
                for (uint8_t l = 0; l < LMPC_NS; l++)
                    if (LMPC_B(LMPC_LIMITED[l]) == i)
                        s += lmpc_price(c, LMPC_M - (LMPC_N - k) * LMPC_NS + l);
#endif
                if (s == 0) continue;
                for (uint8_t j = 0; j < LMPC_NX; j++) p[j] += s * cx[i][j];
                for (uint8_t j = 0; j < LMPC_NU; j++) gu[j] += s * cu[i][j];
            }
        }
        {
            float f[LMPC_NX], a[LMPC_NX][LMPC_NX], t[LMPC_NX][LMPC_NX], b[LMPC_NX][LMPC_NU];
            lmpc_dynamics(x, u, LMPC_PARAMETERS(c), f, a);
            lmpc_input_jacobian(x, u, LMPC_PARAMETERS(c), b);
            for (uint8_t i = 0; i < LMPC_NX; i++)
                for (uint8_t j = 0; j < LMPC_NX; j++) t[j][i] = (i == j) - h * a[i][j];
            if (!lmpc_gauss(t, p) || !lmpc_finite(p, LMPC_NX)) return 0;
            for (uint8_t j = 0; j < LMPC_NU; j++)
                for (uint8_t i = 0; i < LMPC_NX; i++) gu[j] += h * b[i][j] * p[i];
        }
        for (uint8_t j = LMPC_NU; j-- > 0;) {
            if (!LMPC_B(LMPC_ALLOWED[k][j])) continue;
            uint8_t b = at[j], first = b < LMPC_NU;
            if (!first) at[j] = LMPC_B(LMPC_BEFORE[b]);
            float move = 2 * LMPC_F(LMPC_MWEIGHT[k][j]) * (c->z[b] - (first ? c->w[j] : c->z[at[j]]));
#if LMPC_MOVES
            if (!first) move += lmpc_price(c, b - LMPC_NU + LMPC_NZ);
#endif
            float g = gu[j] + move + lmpc_price(c, b);
            gu[j] = -move; /* the move is also a function of the input before it */
            int32_t d = lmpc_fixed(g * LMPC_F(LMPC_GAIN[c->point][b])) >> 7;
            do {
                int32_t part = lmpc_rounded(d);
                lmpc_column(c, c->v, b, part);
                d -= part;
            } while (d != 0);
        }
    }
    return 1;
}

/* Solve from the current state; u gets the inputs to apply now. The model does not advance. */
static uint8_t lmpc_solve(lmpc_t *c, const float *sp, float *u, uint8_t iterations) {
    uint8_t busy = 1, ok = 0;
    c->sweeps = 0;
    c->iterations = 0;
    memcpy(u, c->w, sizeof c->w);
    if (!lmpc_finite(sp, LMPC_NY)) return LMPC_INVALID_INPUT;
    c->point = lmpc_nearest(c, sp);
    lmpc_first_limits(c);
    while (c->iterations < iterations) {
        /* If the model cannot follow the plan, try the stored one, then hold the inputs. */
        ok = c->planned && lmpc_simulate(c);
        for (uint8_t hold = 0; !ok && hold < 2; hold++) {
            lmpc_first_plan(c, hold);
            ok = lmpc_simulate(c);
        }
        if (!ok || !lmpc_correct(c, sp)) {
            lmpc_restart(c);
            return LMPC_MODEL_FAILURE;
        }
        busy = lmpc_quadratic(c);
        c->violation = lmpc_violation(c);
        c->change = 0;
        for (uint8_t i = 0; i < LMPC_NZ; i++) {
            float z = lmpc_input(c, i), tol = LMPC_F(LMPC_UTOL[LMPC_B(LMPC_INPUT[i])]);
            c->change = fmaxf(c->change, fabsf(z - c->z[i]) / tol);
            c->z[i] = z;
        }
        c->planned = 1;
        c->iterations++;
        if (c->change <= 1) break;
    }
    memcpy(u, c->z, sizeof c->w);
    if (c->violation > 2) return LMPC_LIMIT_VIOLATED;
    return busy || c->change > 1 ? LMPC_ITERATION_LIMIT : LMPC_CONVERGED;
}

#else
/* ---- Linear models ---- */

/* a b / 2^15 for a 32-bit and a 16-bit number. */
static int32_t lmpc_product(int32_t a, int16_t b) {
    int16_t high = a >> 16;
    uint16_t low = a;
    return (int32_t)high * b * 2 + (((int32_t)b * low) >> 15);
}

/* Solve from the current state; u gets the inputs to apply now. The model does not advance. */
static uint8_t lmpc_solve(lmpc_t *c, const float *sp, float *u, uint8_t iterations) {
    int32_t t[LMPC_NX + LMPC_NU + LMPC_NY];
    uint8_t far = 0; /* further from the stored point than the numbers can represent */
    (void)iterations;
    c->sweeps = 0;
    memcpy(u, c->w, sizeof c->w);
    if (!lmpc_finite(sp, LMPC_NY)) return LMPC_INVALID_INPUT;
    c->point = lmpc_nearest(c, sp);
    lmpc_first_limits(c);
    /* The rows without limits, as a linear function of state, last inputs and set points. */
    for (uint8_t i = 0; i < LMPC_NX + LMPC_NU + LMPC_NY; i++) {
        float v = i < LMPC_NX             ? c->x[i]
                  : i < LMPC_NX + LMPC_NU ? c->w[i - LMPC_NX]
                                          : sp[i - LMPC_NX - LMPC_NU] - c->bias[i - LMPC_NX - LMPC_NU];
        t[i] = lmpc_fixed((v - LMPC_F(LMPC_AT[c->point][i])) * LMPC_F(LMPC_KSIZE[c->point][i]));
        if (t[i] > LMPC_BIG) t[i] = LMPC_BIG, far = 1;
        if (t[i] < -LMPC_BIG) t[i] = -LMPC_BIG, far = 1;
    }
    for (uint8_t r = 0; r < LMPC_M; r++) {
        int32_t v = LMPC_L(LMPC_V0[c->point][r]);
        for (uint8_t i = 0; i < LMPC_NX + LMPC_NU + LMPC_NY; i++)
            v += lmpc_product(t[i], LMPC_W(LMPC_K[c->point][r][i]));
        c->v[r] = v;
    }
    for (uint8_t r = 0; r < LMPC_M; r++) {
        /* Only what the products can represent stays in the multiplier. */
        c->lam[r] = lmpc_rounded(c->lam[r]);
        if (c->lam[r] != 0) lmpc_column(c, c->v, r, c->lam[r]);
    }
    uint8_t busy = lmpc_quadratic(c);
    c->violation = lmpc_violation(c);
    for (uint8_t j = 0; j < LMPC_NU; j++) u[j] = lmpc_input(c, j);
    if (c->violation > 2) return LMPC_LIMIT_VIOLATED;
    return busy || far ? LMPC_ITERATION_LIMIT : LMPC_CONVERGED;
}
#endif

/* Advance the model by one step under the inputs w. Returns 0, and keeps the state, if it cannot. */
static uint8_t lmpc_advance(lmpc_t *c) {
    float next[LMPC_NX];
#if LMPC_NONLINEAR
    memcpy(next, c->path[0], sizeof next);
    if (!lmpc_integrate(c, c->x, c->w, lmpc_step_length(0), next)) return 0;
#else
    for (uint8_t i = 0; i < LMPC_NX; i++) {
        next[i] = LMPC_F(LMPC_X1[c->point][i]);
        for (uint8_t j = 0; j < LMPC_NX; j++)
            next[i] += LMPC_F(LMPC_A[c->point][i][j]) * (c->x[j] - LMPC_F(LMPC_AT[c->point][j]));
        for (uint8_t j = 0; j < LMPC_NU; j++)
            next[i] += LMPC_F(LMPC_BU[c->point][i][j]) * (c->w[j] - LMPC_F(LMPC_U1[c->point][j]));
    }
#endif
    memcpy(c->x, next, sizeof next);
    return 1;
}

/* The next cycle starts from this one's plan and multipliers, moved up by one step. */
static void lmpc_shift(lmpc_t *c) {
#if LMPC_SHIFT
#define LMPC_UP_BY(a, n, by) memmove(a, (a) + (by), ((n) - (by)) * sizeof *(a))
    LMPC_UP_BY(c->lam, LMPC_NZ, LMPC_NU);
#if LMPC_MOVES
    LMPC_UP_BY(c->lam + LMPC_NZ, LMPC_NZ - LMPC_NU, LMPC_NU);
#endif
#if LMPC_NS
    LMPC_UP_BY(c->lam + LMPC_M - LMPC_N * LMPC_NS, LMPC_N * LMPC_NS, LMPC_NS);
#endif
#if LMPC_NONLINEAR
    LMPC_UP_BY(c->z, LMPC_NZ, LMPC_NU);
    LMPC_UP_BY(c->path, LMPC_N, 1);
#endif
#else
    (void)c;
#endif
}

/* One control cycle: correct the model with the measurements y (GEKKO's output bias), solve, and
 * advance the model by one step under the returned inputs. */
static uint8_t lmpc_step(lmpc_t *c, const float *sp, const float *y, float *u) {
    uint8_t status = LMPC_INVALID_INPUT;
    memcpy(u, c->w, sizeof c->w);
    if (lmpc_finite(y, LMPC_NY)) {
#if LMPC_NY
        float now[LMPC_NC];
#if LMPC_NONLINEAR
        lmpc_outputs(c->x, c->w, LMPC_PARAMETERS(c), now);
#else
        c->point = lmpc_nearest(c, sp);
        for (uint8_t i = 0; i < LMPC_NY; i++) {
            now[i] = LMPC_F(LMPC_Y0[c->point][i]);
            for (uint8_t j = 0; j < LMPC_NX; j++)
                now[i] += LMPC_F(LMPC_C[c->point][i][j]) * (c->x[j] - LMPC_F(LMPC_AT[c->point][j]));
            for (uint8_t j = 0; j < LMPC_NU; j++)
                now[i] += LMPC_F(LMPC_D[c->point][i][j]) *
                          (c->w[j] - LMPC_F(LMPC_AT[c->point][LMPC_NX + j]));
        }
#endif
        for (uint8_t i = 0; i < LMPC_NY; i++)
            if (LMPC_B(LMPC_FEEDBACK[i])) c->bias[i] = y[i] - now[i];
#endif
        status = lmpc_solve(c, sp, u, LMPC_ITERATIONS);
    }
    memcpy(c->w, u, sizeof c->w);
    if (!lmpc_advance(c)) status = LMPC_MODEL_FAILURE;
    /* Multipliers of limits that cannot be met grow without end: do not carry them over. */
    if (status == LMPC_LIMIT_VIOLATED && c->violation > 100) memset(c->lam, 0, sizeof c->lam);
    lmpc_shift(c);
    return status;
}

#endif
