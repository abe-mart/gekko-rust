# GEKKO Embedded Control Studio

A page where you wire sensors and actuators to a drawing of an Arduino, see which predictive
controllers fit it, and flash the firmware. **Nothing it generates has run on a real board yet.**

## Run it

With GEKKO-RS installed for Python (`maturin develop --release`):

```bash
python -m gekko_rust.studio                # opens in the browser
python -m gekko_rust.studio my_model.py    # with your own GEKKO model
```

To flash from the page, install the [Arduino IDE 2](https://www.arduino.cc/en/software) or `arduino-cli`.
The studio finds the one inside the IDE. If the board's compiler is missing, the page offers to
download it.

### Your model

Any script with an `IMODE = 6` model works as it is: the studio runs it up to `m.solve()` and takes the
model from there, without solving. A file with a function `model()` that returns the model works too.
What the model needs:

- `m.options.NODES = 2` and `m.options.CV_TYPE = 2`;
- every actuator an `m.MV` with `lb`, `ub`, `STATUS = 1` and `FSTATUS = 0`;
- every sensor an `m.CV` with `STATUS = 1` and a set point.

The page then asks what a model does not say: the unit of its time, the range of the set points, and
above which reading everything switches off. The controllers are prepared for the whole range of the set
points, in simulated runs that take up to a minute; after changing the range, press "Reload it". After
changing the file, press it too (for a file named on the command line) or open it again.

## Design

Boards, devices and example plants are data. The page has no code for a particular one. In
`python/gekko_rust/studio/`:

| To add | Write | It says |
|---|---|---|
| a board | `web/boards/<id>.json` | pins with position and abilities, memory, clock, the few lines of code that differ (watchdog, sleep, analog reference) |
| a sensor or actuator | `web/devices/<id>.json` | pins it needs, settings, range, C++ to set up, read or write |
| an example plant | `web/models/catalog.json` and a file in `examples/` | signals, limits, interval, default wiring |

Also list a board or device in `web/js/app.js`, since a static page cannot list a folder. A board with a
new chip needs a way to measure or estimate controllers on it, in `measure_controllers.py` and `check.js`.

- `web/js/check.js` decides what fits and checks the wiring. `sketch.js` writes the sketch. Neither uses the
  browser, so tests run them in Node.js. `drawing.js` draws; `app.js` is the page; `local.js` talks to the app.
- `server.py` serves the page on this computer only. As it runs model files and flashes boards, every
  request needs the secret in the address it opened. `models.py` runs model files in a process of their own.
  `arduino.py` calls `arduino-cli`, and refuses a port on which it recognizes another board.
- The same page without the app (`web/` on any web server, with `web/controllers/` made by
  `measure_controllers.py`) shows the examples and offers a download.
- The controller is `controller.h` from `gekko_rust.generate_controller`. The sketch around it does the timing,
  the serial commands and the safety stops: sensor out of range, reading above its limit, no plan,
  watchdog. All outputs stay off until `g` is typed.

### What "fits" means

| | Flash, RAM | Time |
|---|---|---|
| Examples, Uno R3 and Nano | the whole sketch with the default wiring, in closed loop on simavr | the same run |
| Examples, Uno R4, full nonlinear | controller on QEMU, plus the size of an Arduino sketch | instructions × 2 cycles, an estimate |
| Examples, Uno R4, the other two | controller compiled for its chip, plus the size of an Arduino sketch | the R3's, scaled by clock speed only |
| Your own models | tables counted, code and stack fitted to the examples: within 500 bytes of flash and 30 of RAM there | fitted to the examples, up to 3 times off there; several times longer in the first cycle or with many active limits |

"Tight": less than 150 bytes of RAM never used, more than 70 % of the interval (your own models: 25 %), a
late first move, or moves that differ by 5 % or more of the inputs' range from those of full nonlinear
control, in the generator's simulated run over the set point range. That last one finds linear
controllers that would fail away from the first set point. "No" includes cycles longer than the watchdog
allows (4 s). The numbers are in `web/measurements.json`. Measure again after every change of the
generator (about 4 minutes):

```bash
python studio/tools/measure_controllers.py
```

It needs SciPy, Node.js, the Debian packages `gcc-avr avr-libc arduino-core-avr libsimavr-dev libelf-dev
gcc-arm-none-eabi qemu-system-arm llvm`, and `rustup target add thumbv7em-none-eabihf`.

The automatic choice takes the first that fits without being tight: real-time iteration, then linear,
each with the longest horizon up to the model file's.

## Not done

- **A real board.** Flashing was tested with the real `arduino-cli`, but a stand-in for the board.
- A serial monitor in the page, to start and watch the controller. Until then: the Arduino IDE's.
- The full nonlinear controller on the R4. It is Rust and still needs a bridge to an Arduino sketch.
- The R4 sketch is only checked against a stub, not built with the R4's Arduino core.
- Models without a CV to measure (`cart_pole`), and changing model parameters while running.
- A stop limit below which everything switches off; there is only one above.

## Test

```bash
node --test studio/tests/check.test.mjs
pytest tests/python/test_studio.py tests/python/test_studio_app.py
```
