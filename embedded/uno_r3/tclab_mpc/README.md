# TCLab under MPC on an Arduino Uno R3

`tclab_mpc.ino` reads the two sensors, runs the generated controller (`controller.h`, real-time iteration NMPC)
every 10 s and drives the two heaters. The computer only shows the log, or reads and steers it through the
Python package `tclab`.

**Tested in simulation only** (`../sketch.py`): the program built with the Arduino core, on a
simulated ATmega328P with a simulated lab on its pins. Nobody has run it on a real board yet, so stay
with the lab during the first runs.

## Which board

Open Tools > Board and Tools > Port in the Arduino IDE: the port's name usually includes the board.

- **Uno R3**: as below.
- **Leonardo** (some kits may have one): the nonlinear version is too large. Generate the
  linear one, which fits by size but has not been run, not even in simulation:
  `python embedded/build_controller.py embedded/examples/tclab.py --board uno_r3 --method linear -o embedded/uno_r3/tclab_mpc/controller.h`

## Run it

1. Close any Python program that uses the TCLab: it holds the serial port. Flashing replaces the
   TCLab's own firmware; `tclab` keeps working with this sketch.
2. Put `tclab_mpc.ino` and `controller.h` together in a folder named `tclab_mpc` and open the
   `.ino` in the [Arduino IDE](https://www.arduino.cc/en/software).
3. Choose Tools > Board > Arduino Uno and the port, then Upload. The IDE should report about 29 KB
   of 32 KB flash and about 1.5 KB of 2 KB RAM. A warning about low memory is expected: in simulation,
   78 bytes were never used.
4. Connect the heaters' power supply. Let the lab cool to room temperature first.
5. Open the serial monitor: **115200 baud**, line ending **Newline**. Opening it restarts the board, so
   the heaters are off. The board says nothing until you type; `?` lists the commands.
6. Type `g` to start. `s 45 35` changes the set points (20 to 65 °C, at the start 50 and 40).
   `x` stops and turns the heaters off.

Every 10 s it writes `time_s,sp1,sp2,t1,t2,q1,q2,status,solve_ms`. To plot a run, copy these lines
into a `.csv` file.

## Use it from Python

Close the serial monitor first: only one program can hold the port.

```bash
pip install tclab
python run_from_python.py
```

[`run_from_python.py`](run_from_python.py) sets the set points, starts the controller and prints
temperatures and heater levels. Its `MPCLab` is `tclab.TCLab` plus `start()`, `stop()`, `state` and
`set_points(45, 35)`. The board still does the control.

`tclab.TCLab` itself works too: `T1`, `T2`, `Q1()`, `Q2()`, `LED()`, `P1`, `P2`, `scan()`.

- Setting a heater, as in `lab.Q1(50)`, **stops the controller**: heating is then by hand.
- `P1` and `P2` only scale heating by hand. The controller always uses 200 and 100, as in its model.
- Connecting restarts an Uno, and `close()` or the end of a `with` block turns the heaters off. So the
  controller runs while your program does; to leave it running without one, start it with `g`.

The commands for other programs are listed at the top of the `.ino`.

## What to expect

- Both readings near room temperature at the start. In simulation they settle within 1 °C of 50 and
  40 °C in about 150 s.
- `status` 1 is normal: the controller does one correction per cycle, by design. `solve_ms` is about
  220, or up to 840 in the first cycle.
- If both heaters go to 100 and nothing warms up, the heater supply is not connected.
- If a temperature is wrong by many degrees before the start, type nothing and unplug the heater supply.

## Safety

The heaters stay off until you start the controller or set one by hand. They turn off, until you do so
again, when

- a sensor passes 75 °C or reads outside 0 to 125 °C (checked every second, also when heating by hand),
- the controller reports that it has no plan,
- the program hangs: a watchdog restarts the board after 4 s.

These limits rely on the sensors. A sensor that is stuck at a plausible value, or a loose input that
happens to read like one, is not detected. The program also keeps heating if the serial cable's
computer goes to sleep while the board still has power: unplug the heater supply when you leave.

## Restore the TCLab firmware

Flash [TCLab-sketch](https://github.com/jckantor/TCLab-sketch) the same way.

## Another set point range, model or plant

Edit `embedded/examples/tclab.py` and regenerate (command at the top of the `.ino`). `INTERVAL` in the
sketch must equal the model's first time step. For another plant, replace the pins, `measure`, `heat` and
the starting states in `start`; `controller.h` lists the order of states, inputs and outputs.

## Where the wiring comes from

Sensors on A0 and A2, heaters on pins 3 and 5, LED on 9, 3.3 V external reference, and full heater power
at a duty of 200/255 and 100/255: the
[TCLab firmware v2](https://github.com/APMonitor/arduino/blob/master/0_Test_Device/Python/tclab_v2/tclab_v2.ino).
