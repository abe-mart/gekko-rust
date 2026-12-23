"""Random control problems: the generated controller (PC build) against the full solver.

    python embedded/compare_random.py [first] [count] [--jobs 4]

The models vary in size (1-4 states, 1-3 inputs, 5-24 steps), nonlinearities, grid, limits, move
limits, weights, reference trajectories, algebraic variables and user objectives. Every model comes
from its seed, so a line can be reproduced by its number. The problems are not convex, so the two
solvers may end at different local optima: compare the objectives of the models listed. About two
minutes for 96 models on 4 cores.
"""

import argparse
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from build_controller import Board
from gekko import GEKKO

import gekko_rust

AGREE = 2e-3  # largest accepted difference of any planned input, relative to its range


def model(seed):
    r = np.random.default_rng(seed)
    m = GEKKO(remote=False)
    nx, nu, n = r.integers(1, 5), r.integers(1, 4), r.integers(5, 25)
    steps = r.choice([0.1, 0.2, 0.3], n) if r.random() < 0.5 else np.full(n, 0.2)
    m.time = np.concatenate([[0], np.cumsum(steps)])
    inputs = []
    for _ in range(nu):
        u = m.MV(value=r.uniform(-0.5, 0.5), lb=-1, ub=r.uniform(0.6, 2))
        u.STATUS = 1
        u.FSTATUS = 0
        u.DCOST = 10 ** r.uniform(-3, 0)
        if r.random() < 0.4:
            u.DMAX = r.uniform(0.1, 0.6)
        if r.random() < 0.3:
            u.MV_STEP_HOR = int(r.integers(2, 4))
        if r.random() < 0.3:
            u.COST = r.uniform(-0.5, 0.5)
        inputs.append(u)
    states = []
    for i in range(nx):
        x0 = r.uniform(-1, 1)
        limit = {"ub": x0 + r.uniform(0.3, 1.0)} if r.random() < 0.3 else {}
        if i == 0 or r.random() < 0.4:
            x = m.CV(value=x0, **limit)
            x.STATUS = 1
            x.SP = r.uniform(-1.5, 1.5)
            x.WSP = 10 ** r.uniform(-1, 1)
            x.TR_INIT = int(r.choice([0, 2]))
            x.TAU = r.uniform(0.1, 2)
            if r.random() < 0.2:
                x.COST = r.uniform(-0.3, 0.3)
        else:
            x = m.Var(value=x0, **limit)
        states.append(x)
    p = m.Param(value=r.uniform(0.5, 1.5))
    functions = [
        m.tanh,
        m.sin,
        lambda z: z**2 / (1 + z**2),
        lambda z: m.exp(-(z**2)),
        lambda z: m.sqrt(1 + z**2),
        lambda z: z**3 / (1 + z**4),
        m.atan,
        lambda z: m.log(2 + z**2),
    ]
    for i, x in enumerate(states):
        rate = -r.uniform(0.3, 2) * x
        for other in states:
            if r.random() < 0.5:
                rate = rate + r.uniform(-1, 1) * functions[r.integers(len(functions))](other * p)
        for u in inputs:
            if r.random() < 0.7 or i == 0:
                gain = r.uniform(-2, 2) * u
                if r.random() < 0.4:
                    gain = gain * (1 + 0.3 * m.cos(states[r.integers(nx)]))
                rate = rate + gain
        if r.random() < 0.3:
            z = m.Var(value=0)
            m.Equation(z + x * 2 == m.sin(x) + rate)
            m.Equation(x.dt() * p == z + 2 * x - m.sin(x))
        else:
            m.Equation(x.dt() == rate)
    if r.random() < 0.4:
        weight = r.uniform(0, 1)
        m.Minimize(weight * (states[-1] - inputs[0]) ** 2 + 0.1 * m.exp(states[0] * 0.5))
    if r.random() < 0.3:
        m.Equation(states[0] + inputs[0] ** 2 <= 3.0)
    m.options.CV_WGT_START = int(r.choice([0, 3]))
    m.options.CV_WGT_SLOPE = float(r.choice([0, 0.1]))
    m.options.IMODE = 6
    m.options.CV_TYPE = 2
    m.options.NODES = 2
    return m


def compare(seed):
    """``(kind, line to print)``; kind is ``agree``, ``differ`` or ``unsolved``."""
    m = model(seed)
    text = gekko_rust.generate_controller(m)
    m.options.RTOL = m.options.OTOL = 1e-9
    try:
        gekko_rust.solve(m, disp=False)
    except gekko_rust.SolveError as e:
        return "unsolved", f"{seed}: the full solver found no solution: {e}"
    inputs = [p for p in m._parameters if type(p).__name__ == "GK_MV"]
    full = np.array([p.value[1:] for p in inputs]).T
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / f"random{seed}.rs"
        source.write_text(text, encoding="utf-8")
        with Board(source) as b:
            r = b.solve([v.SP for v in m._variables if type(v).__name__ == "GK_CV"])
            plan = np.reshape(b.plan(), full.shape)
    worst = np.max(np.abs(plan - full) / [p.UPPER - p.LOWER for p in inputs])
    line = (
        f"{seed}: {r.status}, {r.iterations} iterations, objective {r.objective:.6g} "
        f"(full solver {m._rust_result.objective:.6g}), largest input difference {worst:.1e}"
    )
    return ("agree" if r.status == "converged" and worst <= AGREE else "differ"), line


def _worker_setup(folder):
    import multiprocessing
    import os

    # A build directory each: they build the same crate from different controllers.
    os.environ["CARGO_TARGET_DIR"] = str(Path(folder) / multiprocessing.current_process().name)


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("first", type=int, nargs="?", default=0)
    a.add_argument("count", type=int, nargs="?", default=96)
    a.add_argument("--jobs", type=int, default=4)
    args = a.parse_args()
    seeds = range(args.first, args.first + args.count)
    with tempfile.TemporaryDirectory() as tmp:
        with ProcessPoolExecutor(args.jobs, initializer=_worker_setup, initargs=(tmp,)) as pool:
            results = list(pool.map(compare, seeds))
    for kind, line in results:
        if kind != "agree":
            print(line)
    count = {k: sum(kind == k for kind, _ in results) for k in ("agree", "differ", "unsolved")}
    print(
        f"{len(results)} models: {count['agree']} agree, {count['differ']} differ or did not "
        f"converge, {count['unsolved']} the full solver could not solve"
    )


if __name__ == "__main__":
    main()
