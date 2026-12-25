"""RTI-NMPC over the operating range of the examples, against the full nonlinear controller.

    python embedded/uno_r3/robustness.py [--exact] [--seed N] [example ...]

Both controllers see only what the sensors see: the controlled variables, with noise. The plant is the
example's model with input gains, input offsets and disturbances that neither controller knows,
simulated by Runge-Kutta steps much finer than the controllers' own. "Full NMPC" is ``m.solve()`` of this
package on the PC, to convergence in double precision, with GEKKO's output bias as the feedback.
"Same estimator" gives it the board's Kalman filter instead; "linear MPC on the PC" solves the model
linearized at the first set point the same way, with the same filter.
With ``--exact`` the plant is the model itself, without noise.
"""

import argparse
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
from small_board import SmallBoard, Source, build_controller, generate  # noqa: E402

import gekko_rust  # noqa: E402

# Set points over the range, cycles at each, and per input a gain and an offset, per state a
# disturbance of its rate, per sensor the standard deviation of its noise.
SCENARIOS = {
    "tclab": dict(
        set_points=[[50, 40], [35, 45], [65, 35], [30, 30], [55, 50]],
        cycles=40,
        gain=[1.15, 0.93],
        rate={"th1": -0.015, "th2": -0.015},  # a cooler room
        noise=[0.15, 0.15],
    ),
    "quad_tank": dict(
        set_points=[[15, 14], [9, 9], [17, 15], [6, 7], [12, 13]],
        cycles=50,
        gain=[0.9, 1.05],
        rate={"h3": -0.01},  # a leak
        floor=0.0,  # a tank can run dry, not below
        noise=[0.05, 0.05],
    ),
    "cstr": dict(
        set_points=[[350], [330], [345], [325], [350]],
        cycles=40,
        offset=[-2.0],
        rate={"t": 2.0},  # warmer feed
        noise=[0.2],
    ),
    "van_de_vusse": dict(
        set_points=[[1.0, 110], [0.8, 114], [1.05, 116], [0.6, 105], [0.95, 118]],
        cycles=40,
        gain=[1.05, 0.95],
        rate={"t": -15.0},
        noise=[0.003, 0.1],
    ),
    "ph_tank": dict(
        set_points=[[6], [4], [7], [5], [8], [6]],
        cycles=40,
        gain=[1.05],
        rate={"xb": -0.05},
        noise=[0.02],
    ),
    "crane": dict(
        set_points=[[1, 0], [0.2, 0], [1.4, 0], [0, 0]],
        cycles=50,
        gain=[0.92],
        rate={"w": 0.1},  # wind
        noise=[0.002, 0.002],
    ),
    "pendulum": dict(
        set_points=[[0.5, 0], [0, 0], [-0.5, 0], [0, 0]],  # jumps of 1 m are too much
        cycles=80,
        gain=[0.95],
        offset=[0.1],  # a slope or friction
        noise=[0.0005, 0.0005],
    ),
    "maglev": dict(
        set_points=[[10], [7], [13], [9], [12]],
        cycles=40,
        gain=[1.04],
        rate={"speed": 0.1},  # a heavier load
        noise=[0.005],
    ),
}


class Full:
    """``m.solve()``, cycle after cycle."""

    def __init__(self, name, set_points):
        self.m = load(name)
        self.m.options.RTOL = self.m.options.OTOL = 1e-7
        self.cvs = [v for v in self.m._variables if hasattr(v, "SPHI") or hasattr(v, "WSP")]
        self.mvs = [v for v in self.m._parameters if hasattr(v, "DCOST")]
        self.first = True
        self.last = [float(np.atleast_1d(v.value.value)[0]) for v in self.mvs]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def step(self, sp, y):
        for v, s, value in zip(self.cvs, sp, y):
            v.SP = s
            if not self.first:
                v.MEAS = value
        self.first = False
        try:
            gekko_rust.solve(self.m, disp=False)
        except gekko_rust.SolveError:  # hold the inputs
            return self.last, "failed"
        self.last = [v.value[1] for v in self.mvs]
        return self.last, "converged"


def tables(text):
    """All tables of a generated header."""
    out = {}
    for name, dims, body in re.findall(r" LMPC_(\w+)((?:\[\d+\])+) PROGMEM = (.*?);", text, re.S):
        v = [float(w.rstrip("f").replace("INFINITY", "inf")) for w in re.findall(r"[-+\w.]+", body)]
        out[name] = np.array(v).reshape([int(d) for d in re.findall(r"\d+", dims)])
    return out


class Estimator:
    """The board's Kalman filter, written again in double precision."""

    def __init__(self, s, text, model=None):
        t, self.s = tables(text), s
        self.model = model or s.linearize
        self.x, self.w, self.p = s.table("X0"), s.table("U0"), t.get("P", np.zeros(0))
        self.bias, self.rate = np.zeros(s.ny), np.zeros(s.nx)
        self.k, self.at = t["KALMAN"], t.get("GAINS_AT")
        self.near, self.sensor = t.get("GAINS_NEAR"), t["SENSOR"].astype(int)
        size = {n: int(re.search(rf"LMPC_{n} (\d+)\n", text)[1]) for n in ("BIASES", "RATES")}
        places = [("x", i) for i in range(s.nx)] + [("w", j) for j in range(s.nu)]
        places += [("bias", i) for i in range(size["BIASES"])]
        places += [("rate", int(i)) for i in t.get("RATE_OF", [])]
        places += [("p", i) for i in range(len(self.p))]
        self.targets = [places[int(i)] for i in t["ESTIMATED"]]
        if any(name == "p" for name, _ in self.targets):
            raise NotImplementedError("tracked parameters")

    def measure(self, y):
        off = (y - self.bias - self.model(self.x, self.w)["c"][: self.s.ny])[self.sensor]
        weight = np.ones(1)
        if self.at is not None:
            weight = 1 / (1e-3 + (((self.x - self.at) * self.near) ** 2).sum(axis=1))
        change = np.tensordot(weight / weight.sum(), self.k, 1) @ off
        for (name, i), d in zip(self.targets, change):
            getattr(self, name)[i] += d

    def advance(self, u):
        self.w = np.array(u, float)
        gamma = 1 - 0.5**0.5
        first = self.euler(self.x, gamma * self.s.h[0])
        self.x = self.euler(self.x + (1 / gamma - 1) * (first - self.x), gamma * self.s.h[0])

    def euler(self, before, h):
        x = before
        for _ in range(30):
            m = self.model(x, self.w)
            step = np.linalg.solve(
                np.eye(self.s.nx) - h * m["fx"], before - x + h * (m["f"] + self.rate)
            )
            x = x + step
            if np.abs(step).max() < 1e-7:
                break
        return x


class FullEstimated:
    """``m.solve()`` from the estimate of the Kalman filter, a new model every cycle."""

    def __init__(self, name, s, text):
        self.name, self.e, self.states = name, Estimator(s, text), s.names("STATES")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def step(self, sp, y):
        self.e.measure(y)
        u, status = self.plan(sp, self.e.x, self.e.w, self.e.rate, self.e.bias)
        self.e.advance(u)
        return u, status

    def model(self):
        return load(self.name)

    def plan(self, sp, x, w, rate, bias):
        m = self.model()
        m.options.RTOL = m.options.OTOL = 1e-7
        states = {v.name: v for v in m._variables}
        for name, value, r in zip(self.states, x, rate):
            states[name].value = value
            if r != 0:
                p = m.Param(value=r, name=f"rate_of_{name}")
                for q in m._equations:
                    q.value = re.sub(rf"\${name}\b", f"(${name}-({p.name}))", str(q.value))
        cvs = [v for v in m._variables if hasattr(v, "WSP")]
        for v, s, b in zip(cvs, sp, bias):
            v.SP = s - b
        mvs = [v for v in m._parameters if hasattr(v, "DCOST")]
        for v, value in zip(mvs, w):
            v.value = value
        try:
            gekko_rust.solve(m, disp=False)
        except gekko_rust.SolveError:
            return list(w), "failed"
        return [v.value[1] for v in mvs], "converged"


class LinearEstimated(FullEstimated):
    """The same with the model linearized at a steady state for the first set points, for the plan and
    for a filter of its own. Limits and objective are those of the nonlinear controller."""

    def __init__(self, name, s, text, sp):
        super().__init__(name, s, text)
        self.inputs = s.names("INPUTS")

        def off(v):
            m = s.linearize(v[: s.nx], v[s.nx :])
            return np.concatenate([m["f"] / rate, (m["c"][: s.ny] - sp) / size])

        x0, u0 = s.table("X0"), s.table("U0")
        size = np.maximum(np.abs(sp), 1)
        rate = np.maximum(np.abs(s.linearize(x0, u0)["fx"]) @ np.maximum(np.abs(x0), 1), 1e-6)
        limits = (
            [np.full(s.nx, -np.inf), s.table("U_MIN")],
            [np.full(s.nx, np.inf), s.table("U_MAX")],
        )
        limits = [np.concatenate(v) for v in limits]
        scale = np.maximum(np.abs(np.concatenate([x0, u0])), 1e-2)
        found = least_squares(off, np.concatenate([x0, u0]), bounds=limits, x_scale=scale)
        self.x0, self.u0 = found.x[: s.nx], found.x[s.nx :]
        self.at = s.linearize(self.x0, self.u0)
        self.e = Estimator(s, text, self.linear)
        nearest = 0
        if self.e.at is not None:
            nearest = (((self.x0 - self.e.at) * self.e.near) ** 2).sum(axis=1).argmin()
        self.e.k, self.e.at = self.e.k[[nearest]], None

    def linear(self, x, u):
        m, dx, du = self.at, x - self.x0, u - self.u0
        return dict(
            m, f=m["f"] + m["fx"] @ dx + m["fu"] @ du, c=m["c"] + m["cx"] @ dx + m["cu"] @ du
        )

    def model(self):
        m, at = load(self.name), self.at
        for q in list(m._equations):
            if "$" in str(q.value):
                m._equations.remove(q)
        for i, name in enumerate(self.states):
            terms = [f"({float(at['f'][i])!r})"]
            for names, by, start in (
                (self.states, at["fx"], self.x0),
                (self.inputs, at["fu"], self.u0),
            ):
                terms += [
                    f"({float(b)!r})*({n}-({float(v)!r}))"
                    for n, b, v in zip(names, by[i], start)
                    if b
                ]
            m.Equation(f"${name}={'+'.join(terms)}")
        return m


class Small(SmallBoard):
    """The board's controller."""

    def step(self, sp, y):
        r = super().step(sp, y)
        return r.u, r.status


class Plant:
    def __init__(self, s, spec, exact, seed=0):
        self.s, self.x = s, s.table("X0")
        self.rng = np.random.default_rng(seed)
        names = s.names("STATES")
        self.gain = np.array(spec.get("gain", [1] * s.nu), float)
        self.offset = np.array(spec.get("offset", [0] * s.nu), float)
        self.rate = np.array([spec.get("rate", {}).get(n, 0) for n in names], float)
        self.noise = np.array(spec["noise"], float)
        if exact:
            self.gain[:], self.offset[:], self.rate[:], self.noise[:] = 1, 0, 0, 0
        self.exact = exact
        self.u = s.table("U0")
        self.floor = spec.get("floor", -np.inf)
        self.split = spec.get("split", 1)  # control cycles in one step of the model's horizon

    def outputs(self):
        return self.s.linearize(self.x, self.u)["c"][: self.s.ny]

    def measure(self):
        return self.outputs() + self.noise * self.rng.standard_normal(self.s.ny)

    def advance(self, u, steps=20):
        self.u = np.array(u, float)
        if self.exact:
            self.x = self.s.simulate(self.x, [self.u])[0]
            return
        real = self.gain * self.u + self.offset
        steps //= self.split
        h = self.s.h[0] / self.split / steps

        def f(x):
            return self.s.linearize(np.maximum(x, self.floor), real)["f"] + self.rate

        for _ in range(steps):
            a = f(self.x)
            b = f(self.x + h / 2 * a)
            c = f(self.x + h / 2 * b)
            d = f(self.x + h * c)
            self.x = np.maximum(self.x + h / 6 * (a + 2 * b + 2 * c + d), self.floor)


def load(name):
    return build_controller.load_model(HERE.parent / "examples" / f"{name}.py")


def loop(s, controller, spec, exact, seed=0):
    """True outputs, inputs, set points and statuses, one row per cycle."""
    plant = Plant(s, spec, exact, seed)
    ys, us, sps, statuses = [], [], [], []
    for sp in spec["set_points"]:
        for _ in range(spec["cycles"]):
            u, status = controller.step(sp, plant.measure())
            plant.advance(u)
            ys.append(plant.outputs())
            us.append(u)
            sps.append(sp)
            statuses.append(status)
            if not np.isfinite(plant.x).all() or np.abs(plant.x).max() > 1e6:
                return np.array(ys), np.array(us), np.array(sps), [*statuses, "lost"]
    return np.array(ys), np.array(us), np.array(sps), statuses


def score(s, spec, result):
    """Weighted RMS distance to the set points over all cycles, and per output the mean offset in the
    last fifth of each set point's cycles."""
    ys, us, sps, statuses = result
    if statuses[-1] == "lost":
        return np.inf, np.full(s.ny, np.inf), statuses
    e = ys - sps
    rms = np.sqrt((e**2 @ s.table("CV_WEIGHT")[-1]).mean())
    n = spec["cycles"]
    ends = [e[k + n - n // 5 : k + n].mean(axis=0) for k in range(0, len(e), n)]
    return rms, np.abs(ends).max(axis=0), statuses


def count(statuses):
    return ", ".join(f"{statuses.count(v)} {v}" for v in sorted(set(statuses)))


def compare(name, exact=False, headers=None, full=True, seed=0):
    """``{controller: (rms, offsets, statuses)}``. ``headers`` maps names to generated headers."""
    spec = SCENARIOS[name]
    if headers is None:
        headers = {"RTI-NMPC": generate(load(name), "rti_nmpc", spec["set_points"])}
    out = {}
    with Source(gekko_rust.generate_controller(load(name))) as s:
        if full:
            out["full NMPC"] = score(
                s, spec, loop(s, Full(name, spec["set_points"]), spec, exact, seed)
            )
            text = next((t for t in headers.values() if "LMPC_KALMAN" in t), None)
            if text:
                sp = np.array(spec["set_points"][0], float)
                for label, c in (
                    ("full NMPC, same estimator", FullEstimated(name, s, text)),
                    ("linear MPC on the PC", LinearEstimated(name, s, text, sp)),
                ):
                    out[label] = score(s, spec, loop(s, c, spec, exact, seed))
        for label, text in headers.items():
            with Small(text) as b:
                out[label] = score(s, spec, loop(s, b, spec, exact, seed))
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("example", nargs="*")
    a.add_argument("--exact", action="store_true")
    a.add_argument("--seed", type=int, default=0, help="of the noise")
    args = a.parse_args()
    names = args.example or list(SCENARIOS)
    with ProcessPoolExecutor(4) as pool:
        jobs = {n: pool.submit(compare, n, args.exact, seed=args.seed) for n in names}
        for n, job in jobs.items():
            for label, (rms, ends, statuses) in job.result().items():
                offsets = ", ".join(f"{v:.3g}" for v in ends)
                print(
                    f"| `{n}` | {label} | {rms:.4g} | {offsets} | {count(statuses)} |", flush=True
                )


if __name__ == "__main__":
    main()
