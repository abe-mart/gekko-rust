"""Random models: the Uno R3 controllers (PC build) against the full solver.

    python embedded/uno_r3/compare_small.py {linear,pseudo,nonlinear} [first] [count]

* ``linear``: the linear controller on linear models. The linearization is exact, so the two must
  agree. That checks the elimination of the states and the integer solver separately from the error
  a linear controller makes on a nonlinear plant.
* ``pseudo``: pseudo-NMPC on the same linear models.
* ``nonlinear``: pseudo-NMPC on the nonlinear models of ``../compare_random.py``. The two may end at
  different local optima, or pseudo-NMPC may not converge.

The stored matrices come from another state than the one that is solved from (off by up to 0.1 in
every state), as they do in use.
"""

import argparse
import multiprocessing
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from small_board import SmallBoard, generate, table
from gekko import GEKKO

import gekko_rust

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import compare_random  # noqa: E402

# Largest accepted difference of an input, relative to its range.
AGREE = {"linear": 1e-3, "pseudo": 1e-3, "nonlinear": 2e-3}


def linear_model(seed):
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


def compare(kind, seed):
    """``(outcome, line to print)``; the outcome is ``agree``, ``differ``, ``unsolved`` (the full
    solver found no solution and the controller does not claim one) or ``refused``
    (only the generator found none)."""
    m = compare_random.model(seed) if kind == "nonlinear" else linear_model(seed)
    method = "linear" if kind == "linear" else "pseudo_nmpc"
    try:
        text = generate(m, method, check_size=False)
        x, w = (np.array(table(text, name)) for name in ("X0", "U0"))
        shift = np.random.default_rng(seed + 1000).uniform(-0.1, 0.1, len(x))
        sp = [v.SP for v in m._variables if type(v).__name__ == "GK_CV"]
        points = [((x + shift).tolist(), w.tolist(), sp)]
        text = generate(m, method, points=points, max_sweeps=1000, check_size=False)
    except gekko_rust.ModelError as e:
        text, refused = None, e
    m.options.RTOL = m.options.OTOL = 1e-9
    try:
        gekko_rust.solve(m, disp=False)
    except gekko_rust.SolveError:
        pass
    if text is None:
        outcome = "refused" if m._rust_result.success else "unsolved"
        return outcome, f"{seed}: not generated: {refused}"
    inputs = [p for p in m._parameters if type(p).__name__ == "GK_MV"]
    with SmallBoard(text) as b:
        r = b.solve(sp)
        plan = b.plan()
    if not m._rust_result.success:
        claims = r.status == "converged"
        line = f"{seed}: {r.status}; the full solver found no solution"
        return ("differ" if claims else "unsolved"), line
    # The free moves only: MV_STEP_HOR holds the others. The linear controller reports the first.
    n = len(m.time) - 1
    free = [(k, p) for k in range(n) for p in inputs if k % max(1, p.MV_STEP_HOR or 1) == 0]
    free = free[: len(plan)]
    full = [p.value[k + 1] for k, p in free]
    error = np.max(np.abs(np.subtract(plan, full)) / [p.UPPER - p.LOWER for _, p in free])
    line = f"{seed}: {r.status}, {r.iterations} sweeps, largest input difference {error:.1e}"
    return ("agree" if r.status == "converged" and error < AGREE[kind] else "differ"), line


def _worker_setup(folder):
    # A build directory each, and quick builds: they only evaluate the models.
    os.environ["CARGO_TARGET_DIR"] = os.path.join(folder, multiprocessing.current_process().name)
    os.environ["CARGO_PROFILE_RELEASE_LTO"] = "off"
    os.environ["CARGO_PROFILE_RELEASE_OPT_LEVEL"] = "0"


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("kind", choices=AGREE)
    a.add_argument("first", type=int, nargs="?", default=0)
    a.add_argument("count", type=int, nargs="?", default=40)
    a.add_argument("--jobs", type=int, default=4)
    args = a.parse_args()
    seeds = range(args.first, args.first + args.count)
    with tempfile.TemporaryDirectory() as tmp:
        with ProcessPoolExecutor(args.jobs, initializer=_worker_setup, initargs=(tmp,)) as pool:
            results = list(pool.map(compare, [args.kind] * len(seeds), seeds))
    for outcome, line in results:
        if outcome != "agree":
            print(f"{outcome:9} {line}")
    outcomes = [outcome for outcome, _ in results]
    print(", ".join(f"{outcomes.count(k)} {k}" for k in ("agree", "differ", "unsolved", "refused")))


if __name__ == "__main__":
    main()
