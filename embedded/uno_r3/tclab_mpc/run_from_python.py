"""Watch and steer the controller on the board from Python (``pip install tclab``).

    python run_from_python.py

The board does the control: this only sets the set points and reads. ``tclab.TCLab`` alone works too,
for reading and for heating by hand.
"""

import time

import tclab

STATES = {1: "running", 0: "off", -1: "bad sensor", -2: "too hot", -3: "no plan"}


class MPCLab(tclab.TCLab):
    """A TCLab whose board runs ``tclab_mpc.ino``."""

    def start(self):
        """Start the controller; return its state, 1 if it runs."""
        return self.send_and_receive("MPC 1", int)

    def stop(self):
        """Stop the controller and turn the heaters off."""
        return self.send_and_receive("MPC 0", int)

    @property
    def state(self):
        """A key of ``STATES``."""
        return self.send_and_receive("MPC", int)

    def set_points(self, sp1, sp2):
        """Set both set points in degC; return them as the board limited them (20 to 65)."""
        return tuple(self.send_and_receive(f"SP{i} {v}", float) for i, v in ((1, sp1), (2, sp2)))


def run(schedule, period=10):
    """Follow ``(seconds, sp1, sp2)`` steps; return rows of time, set points, T1, T2, Q1, Q2."""
    rows = []
    with MPCLab() as lab:  # heaters off at the end, also after Ctrl-C
        sp = lab.set_points(*schedule[0][1:])
        if lab.start() != 1:
            raise RuntimeError(f"the controller did not start: {STATES[lab.state]}")
        begin = time.time()
        end = 0
        for seconds, *wanted in schedule:
            sp = lab.set_points(*wanted)
            end += seconds
            while (now := time.time() - begin) < end:
                state = lab.state
                if state != 1:
                    raise RuntimeError(f"the controller stopped: {STATES[state]}")
                rows.append((now, *sp, *lab.scan()))
                print(" ".join(f"{v:7.2f}" for v in rows[-1]))
                time.sleep(max(0, min(period, end - now)))
    return rows


if __name__ == "__main__":
    run([(300, 50, 40), (300, 40, 45)])
