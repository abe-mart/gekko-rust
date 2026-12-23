"""Random linear models: the Uno R3 controller (PC build) against the full solver.

    python embedded/uno_r3/compare_linear.py [first] [count]

For a linear model the linearization is exact, so the two must agree. That checks the elimination
of the states and the small solver separately from the error a linear controller makes on a
nonlinear plant. About 15 seconds for 40 models.
"""

import argparse
import multiprocessing
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from build_linear import LinearBoard, generate
from gekko import GEKKO

import gekko_rust


def model(seed):
    r = np.random.default_rng(seed)
    m = GEKKO(remote=False)
    nx, nu, n = r.integers(1, 5), r.integers(1, 3), r.integers(5, 21)
    steps = r.choice([0.1, 0.2, 0.3], n) if r.random() < 0.5 else np.full(n, 0.2)
    m.time = np.concatenate([[0], np.cumsum(steps)])
    inputs, states = [], []
    for _ in range(nu):
        u = m.MV(value=r.uniform(-0.5, 0.5), lb=-1, ub=r.uniform(0.6, 2))
        u.STATUS = 1
        u.FSTATUS = 0
        u.DCOST = 10 ** r.uniform(-3, 0)
        if r.random() < 0.5:
            u.DMAX = r.uniform(0.1, 0.6)
        if r.random() < 0.3:
            u.MV_STEP_HOR = int(r.integers(2, 4))
        if r.random() < 0.3:
            u.COST = r.uniform(-0.5, 0.5)
        inputs.append(u)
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
    for i, x in enumerate(states):
        rate = r.uniform(-0.3, 0.3) - r.uniform(0.3, 2) * x
        for other in states:
            if r.random() < 0.5:
                rate = rate + r.uniform(-1, 1) * other
        for u in inputs:
            if r.random() < 0.7 or i == 0:
                rate = rate + r.uniform(-2, 2) * u
        m.Equation(x.dt() == rate)
    if r.random() < 0.4:
        m.Minimize(r.uniform(0, 1) * (states[-1] - inputs[0]) ** 2 + 0.1 * states[0])
    if r.random() < 0.3:
        m.Equation(states[0] + inputs[0] <= 1.5)
    m.options.CV_WGT_START = int(r.choice([0, 3]))
    m.options.CV_WGT_SLOPE = float(r.choice([0, 0.1]))
    m.options.IMODE = 6
    m.options.CV_TYPE = 2
    m.options.NODES = 2
    return m


def compare(seed):
    """Line to print, and whether the two agree (to 1e-3 of each input's range)."""
    m = model(seed)
    text = generate(m, "start")
    m.options.RTOL = m.options.OTOL = 1e-9
    try:
        gekko_rust.solve(m, disp=False)
    except gekko_rust.SolveError:
        full = None
    inputs = [p for p in m._parameters if type(p).__name__ == "GK_MV"]
    with LinearBoard(text) as b:
        r = b.solve([v.SP for v in m._variables if type(v).__name__ == "GK_CV"])
        plan = b.plan()
    if m._rust_result.success:
        # The free moves only: MV_STEP_HOR holds the others.
        n = len(m.time) - 1
        free = [(k, p) for k in range(n) for p in inputs if k % max(1, p.MV_STEP_HOR or 1) == 0]
        full = [p.value[k + 1] for k, p in free]
        error = np.abs(np.subtract(plan, full)) / [p.UPPER - p.LOWER for _, p in free]
        ok = r.status == "converged" and error.max() < 1e-3
        first = error[: len(inputs)].max()
        detail = f"largest input difference {error.max():.1e}, of the first moves {first:.1e}"
    else:
        ok = r.status == "limit violated"
        detail = "the full solver found no solution"
    return f"{seed}: {r.status}, {r.iterations} sweeps, {detail}", ok


def _worker_setup(folder):
    # A build directory each, and quick builds: they only evaluate the models.
    os.environ["CARGO_TARGET_DIR"] = os.path.join(folder, multiprocessing.current_process().name)
    os.environ["CARGO_PROFILE_RELEASE_LTO"] = "off"
    os.environ["CARGO_PROFILE_RELEASE_OPT_LEVEL"] = "0"


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("first", type=int, nargs="?", default=0)
    a.add_argument("count", type=int, nargs="?", default=40)
    a.add_argument("--jobs", type=int, default=4)
    args = a.parse_args()
    seeds = range(args.first, args.first + args.count)
    with tempfile.TemporaryDirectory() as tmp:
        with ProcessPoolExecutor(args.jobs, initializer=_worker_setup, initargs=(tmp,)) as pool:
            results = list(pool.map(compare, seeds))
    for line, ok in results:
        print(("      " if ok else "DIFF  ") + line)
    print(f"{sum(ok for _, ok in results)} of {len(results)} agree")


if __name__ == "__main__":
    main()
