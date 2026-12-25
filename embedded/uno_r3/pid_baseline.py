"""Well-tuned PID on the plants of robustness.py, to compare with predictive control.

    python embedded/uno_r3/pid_baseline.py [example ...]            # evaluate the stored tuning
    python embedded/uno_r3/pid_baseline.py --tune [example ...]     # tune again (minutes per example)

With ``--reverse`` all controllers run through the set points backwards, which none was tuned on.

Both kinds run at the predictive controller's cycle, see the same noisy measurements and obey the same
limits on the inputs and their moves:

- ``plain``: one PID loop per controlled variable, with set point weight, filtered derivative on the
  measurement and anti-windup by back calculation. (The pendulum gets two loops on its one input, because
  no single loop can hold it.)
- ``enhanced``: what an engineer with the model adds. Static feedforward through a lead-lag, set point
  filter, gains scheduled over three points, decoupling for two inputs; for the pH tank the error is taken
  through the inverse of the steady-state titration curve; crane and pendulum get both loops, a rate limit
  on the set point and its rate as feedforward.

Tuning is by differential evolution on whole runs through the same set points, in random orders and for
random times, with the predictive
controller's own objective (weighted squared error plus move cost) and a penalty for broken limits. As
for the predictive controller, the tuner does not know the errors of the test: it sees the model with the
inputs 0.9, 1 and 1.1 times as strong and shifted by 1, 0 and -1 % of their range (half of that for
``maglev``, where the tuner found no PID that held with more). ``hindsight`` is the enhanced PID tuned on the very
plant of the test (with other noise), which no real tuning can do. ``fast``
is the enhanced PID with five cycles in each of the predictive controller's, for ``pendulum`` and ``maglev``: a
PID takes so little time that a small board can do that.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import gekko_rust
import numpy as np
from robustness import HERE, SCENARIOS, Plant, Small, Source, load, loop, score
from scipy.optimize import differential_evolution, least_squares
from small_board import generate

STORED = HERE / "pid_tuning.json"
FALL = 1e3  # cost of a run that is lost


# --- The examples' models again, for many runs at once: states and inputs on the first axis. Checked
# against the generated model in `check_models`.


def tclab(x, u):
    es, k, a = 0.9 * 5.67e-8, x[:2] + 273.15, 23 + 273.15
    q12 = 2e-3 * (k[1] - k[0]) + es * 2e-4 * (k[1] ** 4 - k[0] ** 4)
    q = 1e-2 * (a - k) + es * 1e-3 * (a**4 - k**4)
    return [
        (q[0] + q12 + 0.01 * u[0]) / 2,
        (q[1] - q12 + 0.0075 * u[1]) / 2,
        (x[0] - x[2]) / 15,
        (x[1] - x[3]) / 15,
    ]


def quad_tank(x, u):
    q = np.sqrt(2 * 981 * np.maximum(x, 0)) * np.array([0.071, 0.057, 0.071, 0.057])[:, None]
    f1, f2 = 3.33 * u[0], 3.35 * u[1]
    return [
        (q[2] - q[0] + 0.7 * f1) / 28,
        (q[3] - q[1] + 0.6 * f2) / 32,
        (0.4 * f2 - q[2]) / 28,
        (0.3 * f1 - q[3]) / 32,
    ]


def cstr(x, u):
    r = 7.2e10 * np.exp(-8750 / np.maximum(x[1], 1)) * x[0]
    return [1 - x[0] - r, 350 - x[1] + 5e4 / 239 * r + 5e4 / 23900 * (u[0] - x[1])]


def van_de_vusse(x, u):
    ca, cb, t, tk = x
    k = np.maximum(t + 273.15, 1)
    k1, k3 = 1.287e12 * np.exp(-9758.3 / k), 9.043e9 * np.exp(-8560 / k)
    heat = k1 * ca * 4.2 - k1 * cb * 11 - k3 * ca**2 * 41.85
    return [
        u[0] * (5.1 - ca) - k1 * ca - k3 * ca**2,
        -u[0] * cb + k1 * (ca - cb),
        u[0] * (104.9 - t) + 30.828 * (tk - t) - heat / (0.9342 * 3.01),
        (u[1] + 4032 * 0.215 * (t - tk)) / 10,
    ]


def ions(ph):
    """Protons less hydroxide, and the part of the acetate that is charged."""
    ph = np.clip(ph, -1, 15)
    e = np.log(10)
    return np.exp(e * (3 - ph)) - np.exp(e * (ph - 11)), 1 / (1 + np.exp(e * (4.75 - ph)))


def ph_tank(x, u):
    free, part = ions(x[2])
    return [
        (10 - x[0] - u[0] * x[0]) / 2,
        (u[0] * (20 - x[1]) - x[1]) / 2,
        1.5 * (x[1] + free - x[0] * part),
    ]


def titration(ph):
    """Base flow that holds a pH."""
    free, part = ions(np.clip(ph, 2, 11.5))
    return (10 * part - free) / (20 + free)


def crane(x, u):
    acc = (u[0] - x[2]) / 0.2
    return [x[2], x[3], acc, (-acc * np.cos(x[1]) - 9.81 * np.sin(x[1]) - 0.1 * x[3]) / 0.7]


def pendulum(x, u):
    s, c = np.sin(x[1]), np.cos(x[1])
    acc = (u[0] + 0.1 * s * (0.5 * x[3] ** 2 - 9.81 * c)) / (1 + 0.1 * s**2)
    return [x[2], x[3], acc, (9.81 * s - acc * c) / 0.5]


def maglev(x, u):
    gap = np.maximum(x[0], 0.5)
    return [1000 * x[1], 9.81 - 1000 * (x[2] / gap) ** 2, (u[0] / 10 - x[2]) / 0.02]


# Per example: model, states in its order, the outputs' places, signs of the loops' gains, integration
# steps per cycle when tuning, limits on states (place, low, high), move cost, span of the outputs.
PLANTS = {
    "tclab": dict(f=tclab, states="th1 th2 tc1 tc2", y=[2, 3], signs=[[1, 1]], steps=2, limits=[]),
    "quad_tank": dict(
        f=quad_tank, states="h1 h2 h3 h4", y=[0, 1], signs=[[1, 1]], steps=2,
        limits=[(2, 0.1, 2.5), (3, 0.1, 2.5)],
    ),
    "cstr": dict(f=cstr, states="ca t", y=[1], signs=[[1]], steps=6, limits=[(1, 0, 352)]),
    "van_de_vusse": dict(
        f=van_de_vusse, states="ca cb t tk", y=[1, 2], signs=[[-1, 1]], steps=4,
        limits=[(2, 0, 140)],
    ),
    "ph_tank": dict(f=ph_tank, states="xa xb ph", y=[2], signs=[[1]], steps=12, limits=[]),
    "crane": dict(
        f=crane, states="x a v w", y=[0, 1], signs=[[1, -1]], steps=4,
        limits=[(0, -0.1, 1.6), (1, -0.35, 0.35)],
    ),
    "pendulum": dict(
        f=pendulum, states="x a v w", y=[0, 1], signs=[[-1, -1]], steps=4, limits=[(2, -1.2, 1.2)]
    ),
    "maglev": dict(f=maglev, states="gap speed amp", y=[0], signs=[[-1]], steps=3,
                   limits=[(0, 4, 16)]),
}  # fmt: skip
TWO_LOOPS_ONE_INPUT = ("crane", "pendulum")
FAST = ("pendulum", "maglev")
KINDS = {
    "plain": None,
    "enhanced": "plain",
    "hindsight": "enhanced",
    "fast": "enhanced",
}  # and its start


class Setting:
    """What the tuning needs to know of an example, from the generated model."""

    def __init__(self, name, s, split=1, reverse=False):
        self.name, self.plant = name, PLANTS[name]
        self.spec = dict(SCENARIOS[name], cycles=SCENARIOS[name]["cycles"] * split, split=split)
        if reverse:
            self.spec["set_points"] = self.spec["set_points"][::-1]
        self.split, self.h = split, s.h[0] / split
        self.x0, self.u0 = s.table("X0"), s.table("U0")
        self.lo, self.hi, self.weight = s.table("U_MIN"), s.table("U_MAX"), s.table("CV_WEIGHT")[-1]
        self.names = s.names("STATES")
        self.order = [self.names.index(n) for n in self.plant["states"].split()]
        m = load(name)
        mvs = [v for v in m._parameters if hasattr(v, "DCOST")]
        self.move_cost = np.array([v.DCOST for v in mvs], float)
        self.dmax = np.array([v.DMAX or np.inf for v in mvs], float)
        sp = np.array(self.spec["set_points"], float)
        self.points = np.stack([sp.min(0), (sp.min(0) + sp.max(0)) / 2, sp.max(0)])
        self.span = np.ptp(sp, axis=0)
        self.span[self.span == 0] = 0.2  # rad, of the swing angles
        self.feedforward = {v[0]: [self.steady(p, v[0]) for p in sp] for v in self.plant["signs"]}

    def steady(self, sp, sign):
        """Inputs that hold the set points in the model. Where the gain can have either sign, there are
        two such inputs."""
        if self.name in TWO_LOOPS_ONE_INPUT:
            return self.u0
        start = np.concatenate([self.x0[self.order], self.u0])
        size = np.maximum(np.abs(start), 1e-2)
        nx = len(self.order)
        if self.name == "van_de_vusse":
            start[nx] = 5 if sign > 0 else 60

        def off(v):
            v = (v * size)[:, None]
            f = np.array(self.plant["f"](v[:nx], v[nx:]))[:, 0]
            return np.concatenate([f * self.h, v[self.plant["y"], 0] - sp])

        r = least_squares(off, start / size, xtol=1e-14, ftol=1e-14, gtol=1e-14)
        if np.abs(r.fun).max() > 1e-6:
            raise ValueError(f"{self.name}: no steady state at {sp}")
        return r.x[nx:] * size[nx:]


class Pid:
    """PID loops for a column of parameters per run: everything has the runs on its last axis."""

    def __init__(self, setting, kind, signs, theta):
        g = self.g = setting
        self.kind, self.enhanced = kind, kind != "plain"
        ny, nu = len(g.span), len(g.u0)
        self.steady = np.transpose(g.feedforward[signs[0]])
        self.shared = ny > nu  # the loops add up on one input
        theta = np.asarray(theta, float).reshape(len(theta), -1)
        self.p = {}
        for (name, _, _), row in zip(self.parameters(g, kind), theta):
            self.p[name] = row
        p, runs = self.p, theta.shape[1]
        self.loops = range(1 if g.name == "crane" and not self.enhanced else ny)
        unit = np.max(g.hi - g.lo) / g.span if self.shared else (g.hi - g.lo) / g.span
        self.kp = [signs[i] * unit[i] * 10 ** p[f"kp{i}"] for i in self.loops]
        self.i = np.zeros((ny, runs))
        self.u = np.repeat(g.u0[:, None], runs, 1)
        self.slow = self.r = self.ff = None

    @staticmethod
    def parameters(g, kind):
        """Names and bounds; times and gains as decimal logarithms, times in cycles."""
        out, enhanced = [], kind != "plain"
        ny, nu = len(g.span), len(g.u0)
        for i in range(1 if g.name == "crane" and not enhanced else ny):
            out += [(f"kp{i}", -2.5, 2), (f"td{i}", -2, 1.5), (f"tf{i}", -1.5, 1)]
            if ny > nu and i == 1:
                continue  # the angle: no integral, set point 0
            out += [(f"ti{i}", 0, 3), (f"b{i}", 0, 1), (f"tt{i}", 0, 2)]
            if enhanced:
                out += [(f"tr{i}", -1.5, 1.5)]
                if ny > nu:
                    out += [("rate", -2.5, 0), ("ahead", -1, 2)]
                else:
                    out += [(f"tl{i}", -1.5, 2), (f"lead{i}", 0, 3), (f"ff{i}", 0, 1)]
                    out += [(f"low{i}", -1, 1), (f"high{i}", -1, 1)]
                    if ny == 2:
                        out += [(f"cross{i}", -1, 1)]
        return out

    def step(self, sp, y, which):
        """Inputs from the set points (the ``which``-th of the scenario) and measurements."""
        g, p, h = self.g, self.p, self.g.h
        y = np.asarray(y, float).reshape(len(g.span), -1)
        sp = np.asarray(sp, float).reshape(len(g.span), -1)
        if self.slow is None:
            self.slow, self.r = y.copy(), y.copy()
            self.ff = np.repeat(g.u0[:, None], self.u.shape[1], 1)
        base, ahead = np.repeat(g.u0[:, None], self.u.shape[1], 1), 0
        r = np.repeat(sp, self.u.shape[1] // sp.shape[1], 1)
        if self.enhanced:
            before = self.r.copy()
            for i in self.loops:
                if f"tr{i}" in p:
                    d = (sp[i] - before[i]) * (1 - np.exp(-(10 ** -p[f"tr{i}"])))
                    if self.shared:
                        limit = 10 ** p["rate"] * g.span[i]
                        d = np.clip(d, -limit, limit)
                    self.r[i] = before[i] + d
                else:
                    self.r[i] = sp[i]
            r = self.r
            if self.shared:
                ahead = p["ahead"] * (r[0] - before[0]) / h
            else:
                target = self.steady[:, which].reshape(len(g.u0), -1)
                part = np.array([p[f"ff{i}"] for i in self.loops])
                target = part * target + (1 - part) * g.u0[:, None]
                lag = [1 - np.exp(-(10 ** -p[f"tl{i}"])) for i in self.loops]
                self.ff += lag * (target - self.ff)
                base = self.ff + np.array([p[f"lead{i}"] for i in self.loops]) * (target - self.ff)
        through = titration if g.name == "ph_tank" and self.enhanced else lambda v: v
        stretch = 1.0
        if through is titration:  # keep the gains' units: pH over the range
            ends = titration(g.points[[0, 2], 0])
            stretch = g.span[0] / (ends[1] - ends[0])
        v, more = np.zeros((2, *y.shape))
        for i in self.loops:
            old = self.slow[i].copy()
            self.slow[i] = old + (y[i] - old) * (1 - np.exp(-(10 ** -p[f"tf{i}"])))
            slope = through(self.slow[i]) - through(old)
            k = self.kp[i] * stretch
            if f"low{i}" in p:
                at = np.clip((y[i] - g.points[0, i]) / g.span[i], 0, 1) * 2 - 1
                k = k * 10 ** np.where(at < 0, -at * p[f"low{i}"], at * p[f"high{i}"])
            weight = p.get(f"b{i}", 1.0)
            ri, yi = through(r[i]), through(y[i])
            v[i] = k * (weight * ri - yi - 10 ** p[f"td{i}"] * slope)
            if f"b{i}" in p:
                # The part of the set point that `b` leaves out is measured from the middle.
                v[i] -= k * (weight - 1) * through(g.points[1, i])
                more[i] = k * 10 ** -p[f"ti{i}"] * (ri - yi)
        v += self.i
        cross = None
        if self.shared:
            want = base + v.sum(axis=0) + ahead
        elif "cross0" in p:
            unit = (g.hi - g.lo)[::-1] / (g.hi - g.lo)
            cross = [p["cross0"] / unit[0], p["cross1"] / unit[1]]
            # input 0 gets loop 1's action times cross0, and the other way round
            want = base + np.stack([v[0] + cross[0] * v[1], v[1] + cross[1] * v[0]])
        else:
            want = base + v
        dmax = g.dmax[:, None]
        u = np.clip(want, self.u - dmax, self.u + dmax)
        u = np.clip(u, g.lo[:, None], g.hi[:, None])
        cut = u - want
        if cross:
            det = 1 - cross[0] * cross[1]
            det = np.where(np.abs(det) < 0.1, 0.1, det)
            cut = np.stack([cut[0] - cross[0] * cut[1], cut[1] - cross[1] * cut[0]]) / det
        for i in self.loops:
            if f"tt{i}" in p:
                self.i[i] += more[i] + cut[i] * 10 ** -p[f"tt{i}"]
        self.u = u
        return u


def schedules(g, n, rng):
    """For ``n`` runs, which set point is asked for in each cycle: random orders and durations. With the
    test's own schedule a tuner learns when the set point changes, and drifts there early."""
    many, cycles = len(g.spec["set_points"]), g.spec["cycles"]
    out = []
    for _ in range(n):
        times = rng.uniform(0.6, 1.4, many)
        ends = np.round(np.cumsum(times / times.sum()) * many * cycles).astype(int)
        out.append(np.repeat(rng.permutation(many), np.diff(ends, prepend=0)))
    return np.transpose(out)


def cost(theta, g, kind, signs, runs, seed):
    """Mean cost of the runs for every column of ``theta``. ``runs`` holds (gain, offset, rate)."""
    theta = np.asarray(theta).reshape(len(theta), -1)
    many, n = theta.shape[1], len(runs)
    c = Pid(g, kind, signs, np.repeat(theta, n, axis=1))
    gain, offset, rate = (np.tile(np.array([r[k] for r in runs]).T, many) for k in range(3))
    x = np.repeat(g.x0[g.order][:, None], many * n, 1)
    f, places = g.plant["f"], g.plant["y"]
    steps = -(-g.plant["steps"] // g.split)
    h, noise = g.h / steps, np.array(g.spec["noise"])[:, None]
    rng = np.random.default_rng(seed)
    total, alive = np.zeros(many * n), np.ones(many * n, bool)
    plan = np.tile(schedules(g, n, rng), many)
    points = np.transpose(g.spec["set_points"])
    last = c.u
    with np.errstate(all="ignore"):
        for which in plan:
            sp = points[:, which]
            draws = np.tile(rng.standard_normal((len(places), n)), many)
            u = c.step(sp, x[places] + noise * draws, which)
            real = gain * u + offset

            def rhs(x, real=real):
                return np.array(f(x, real)) + rate

            for _ in range(steps):
                a = rhs(x)
                b = rhs(x + h / 2 * a)
                d = rhs(x + h / 2 * b)
                x = x + h / 6 * (a + 2 * b + 2 * d + rhs(x + h * d))
            e = x[places] - sp
            now = g.weight @ e**2 + g.split * g.move_cost @ np.abs(u - last)
            scale = g.weight @ g.span**2
            for i, low, high in g.plant["limits"]:
                over = np.maximum(np.maximum(low - x[i], x[i] - high), 0) / (high - low)
                now = now + 100 * scale * over**2
            if g.name == "pendulum":
                now = now + 0.1 * (x[2] ** 2 + x[3] ** 2)
            last = u
            alive &= np.isfinite(now) & (now < 100 * scale)
            x = np.where(alive, x, g.x0[g.order][:, None])
            total += np.where(alive, np.nan_to_num(now), FALL * scale)
    return (total / len(plan)).reshape(many, n).mean(axis=1)


def runs_for(g, kind):
    """(gain, offset, rate) of the runs to tune on."""
    nx, nu = len(g.order), len(g.u0)
    if kind == "hindsight":
        spec = g.spec
        rate = [spec.get("rate", {}).get(g.names[k], 0) for k in g.order]
        return [(spec.get("gain", [1] * nu), spec.get("offset", [0] * nu), rate)] * 3
    size = 0.5 if g.name == "maglev" else 1
    return [
        (np.full(nu, 1 + 0.1 * a), -0.01 * a * (g.hi - g.lo), np.zeros(nx))
        for a in (-size, 0, size)
    ]


def settings_for(name):
    """At the predictive controller's cycle, and five times as fast."""
    with Source(gekko_rust.generate_controller(load(name))) as s:
        g = Setting(name, s)
        check_models(g, s)
        return g, Setting(name, s, 5)


def tune(g, kind, signs, start=None, seed=1, iterations=250):
    bounds = [(a, b) for _, a, b in Pid.parameters(g, kind)]
    runs = runs_for(g, kind)
    if start:  # from a simpler one: what it lacks starts at no effect
        blank = {
            "tr": -1.5,
            "rate": 0,
            "low": 0,
            "high": 0,
            "cross": 0,
            "lead": 0,
            "tl": 0,
            "ff": 0,
        }
        x0 = [start.get(n, blank.get(n.rstrip("01"), 0.0)) for n, _, _ in Pid.parameters(g, kind)]
        if kind == "fast":  # the same times are more cycles
            more = np.log10(g.split)
            times = {
                n: more
                for n, _, _ in Pid.parameters(g, kind)
                if n[:2] in ("td", "tf", "ti", "tt", "tr", "tl")
            }
            x0 = [v + times.get(n, 0) for v, (n, _, _) in zip(x0, Pid.parameters(g, kind))]
            if "rate" in start:
                x0[[n for n, _, _ in Pid.parameters(g, kind)].index("rate")] -= more
        x0 = np.clip(x0, *np.array(bounds).T)
    else:
        x0 = None
    size = max(4, 100 // len(bounds))
    r = differential_evolution(
        cost, bounds, (g, kind, signs, runs, 1000), popsize=size, maxiter=iterations, x0=x0,
        seed=seed, vectorized=True, updating="deferred", polish=False, tol=1e-4,
        mutation=(0.4, 0.9), recombination=0.8,
    )  # fmt: skip
    names = [n for n, _, _ in Pid.parameters(g, kind)]
    values = {n: round(float(v), 4) for n, v in zip(names, r.x)}
    return dict(cost=float(r.fun), signs=signs, parameters=values)


class Runner:
    """A tuned PID as a controller for robustness.loop."""

    def __init__(self, g, kind, stored):
        names = [n for n, _, _ in Pid.parameters(g, kind)]
        self.pid = Pid(g, kind, stored["signs"], [[stored["parameters"][n]] for n in names])
        self.cycles = 0

    def step(self, sp, y):
        which = self.cycles // self.pid.g.spec["cycles"]
        self.cycles += 1
        return self.pid.step(sp, y, which)[:, 0], "pid"


def check_models(g, s):
    """The models above are those of the generated controllers."""
    rng = np.random.default_rng(0)
    for _ in range(20):
        x = g.x0 * rng.uniform(0.9, 1.1, len(g.x0)) + rng.uniform(0, 0.05, len(g.x0))
        u = rng.uniform(g.lo, g.hi)
        mine = np.array(g.plant["f"](x[g.order][:, None], u[:, None]))[:, 0]
        np.testing.assert_allclose(mine, s.linearize(x, u)["f"][g.order], rtol=2e-4, atol=1e-4)


def measures(g, s, result):
    """RMS distance to the set points; mean move in % of the inputs' range, per cycle of the predictive
    controller; and by how much the limits on states were broken at worst, in % of what they allow."""
    rms, offsets, _ = score(s, g.spec, result)
    us = np.vstack([g.u0, result[1]])
    moves = float((np.abs(np.diff(us, axis=0)) / (g.hi - g.lo)).mean() * 100 * g.split)
    plant, worst = Plant(s, g.spec, False), 0.0  # once more, for the states
    for u in result[1]:
        plant.advance(u)
        x = plant.x[g.order]
        for i, low, high in g.plant["limits"]:
            worst = max(
                worst, 100 * (low - x[i]) / (high - low), 100 * (x[i] - high) / (high - low)
            )
    return rms, moves, worst, *offsets


def evaluate(name, stored, reverse=False, seeds=range(6)):
    out = {}
    header = generate(load(name), "rti_nmpc", SCENARIOS[name]["set_points"])
    with Source(gekko_rust.generate_controller(load(name))) as s:
        normal, fast = (Setting(name, s, split, reverse) for split in (1, 5))
        for kind in [*stored, "RTI-NMPC"]:
            rows, g = [], fast if kind == "fast" else normal
            for seed in seeds:
                if kind == "RTI-NMPC":
                    with Small(header) as b:
                        r = loop(s, b, g.spec, False, seed)
                else:
                    r = loop(s, Runner(g, kind, stored[kind]), g.spec, False, seed)
                rows.append(measures(g, s, r))
            out[kind] = np.array(rows)
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("example", nargs="*")
    a.add_argument("--tune", action="store_true")
    a.add_argument("--reverse", action="store_true", help="set points not tuned on: backwards")
    a.add_argument("--kind", action="append", choices=KINDS, help="tune only this one again")
    a.add_argument("--iterations", type=int, default=250)
    args = a.parse_args()
    names = args.example or list(SCENARIOS)
    stored = json.loads(STORED.read_text()) if STORED.exists() else {}
    with ProcessPoolExecutor(4) as pool:
        if args.tune:
            found = {n: {} for n in names}
            settings = dict(zip(names, pool.map(settings_for, names)))
            for kind, before in KINDS.items():
                if args.kind and kind not in args.kind:
                    found = {
                        n: {**found[n], kind: stored[n][kind]} for n in names if kind in stored[n]
                    }
                    continue
                jobs = {}
                for n in names:
                    if kind == "fast" and n not in FAST:
                        continue
                    old = found[n].get(before)
                    signs = [old["signs"]] if kind in ("hindsight", "fast") else PLANTS[n]["signs"]
                    jobs[n] = [
                        pool.submit(
                            tune, settings[n][kind == "fast"], kind, v, old and old["signs"] == v and old["parameters"],
                            seed, args.iterations,
                        )
                        for v in signs
                        for seed in (1, 2, 3)
                    ]  # fmt: skip
                for n, js in jobs.items():
                    costs = [j.result() for j in js]
                    found[n][kind] = min(costs, key=lambda r: r["cost"])
                    print(n, kind, [f"{r['cost']:.4g}" for r in costs], flush=True)
            stored.update(found)
            STORED.write_text(json.dumps(stored, indent=1) + "\n")
        print(
            "| Model | Controller | RMS distance, 6 noise samples | Mean move, % of range | Worst broken limit, % | Largest offset at the end of a set point |"
        )
        print("|---|---|---|---|---|---|")
        jobs = {n: pool.submit(evaluate, n, stored[n], args.reverse) for n in names}
        for n, job in jobs.items():
            for kind, r in job.result().items():
                lo, hi = r.min(axis=0), r.max(axis=0)
                ends = ", ".join(f"{v:.2g}" for v in hi[3:])
                print(
                    f"| `{n}` | {kind} | {lo[0]:.4g} to {hi[0]:.4g} | {hi[1]:.2g} | {hi[2]:.2g} | {ends} |",
                    flush=True,
                )


if __name__ == "__main__":
    main()
