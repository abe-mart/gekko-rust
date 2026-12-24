# GEKKO Embedded Control Studio

A page where you wire sensors and actuators to a drawing of an Arduino, see which predictive
controllers fit it, and get the firmware. **First version, to react to.** Nothing it generates has run
on a real board yet.

## Run it

```bash
python studio/tools/measure_controllers.py   # once, about 4 minutes: makes the controllers
python -m http.server -d studio 8000         # then open http://localhost:8000
```

The first command needs GEKKO-RS and SciPy installed for Python, Node.js, and the Debian packages
`gcc-avr avr-libc arduino-core-avr libsimavr-dev libelf-dev gcc-arm-none-eabi qemu-system-arm llvm`, plus
`rustup target add thumbv7em-none-eabihf`.

## Design

Boards, devices and plants are data. The page has no code for a particular one.

| To add | Write | It says |
|---|---|---|
| a board | `boards/<id>.json` | pins with position and abilities, memory, clock, the few lines of code that differ (watchdog, sleep, analog reference) |
| a sensor or actuator | `devices/<id>.json` | pins it needs, settings, range, C++ to set up, read or write |
| a plant | `models/catalog.json` and a file with `model()` | signals, limits, interval, default wiring |

Also list a board or device in `js/app.js`, since a static page cannot list a folder. A board with a new
chip needs a way to measure or estimate controllers on it, in `measure_controllers.py` and `check.js`.

- `js/check.js` decides what fits and checks the wiring. `js/sketch.js` writes the sketch. Neither uses the
  browser, so tests run them in Node.js. `js/drawing.js` draws; `js/app.js` is the page.
- The controller is `controller.h` from `gekko_rust.generate_controller`. The sketch around it does the timing,
  the serial commands and the safety stops: sensor out of range, reading above its limit, no plan,
  watchdog. All outputs stay off until `g` is typed.

### What "fits" means

| Board | Flash, RAM | Time |
|---|---|---|
| Uno R3, Nano | the whole sketch with the default wiring, in closed loop on simavr | the same run |
| Uno R4, full nonlinear | controller on QEMU, plus the size of an Arduino sketch | instructions × 2 cycles, an estimate |
| Uno R4, the other two | controller compiled for its chip, plus the size of an Arduino sketch | the R3's, scaled by clock speed only |

"Tight": less than 150 bytes of RAM never used, more than 70 % of the interval, or a late first move. The
numbers are in `measurements.json`. Measure again after every change of the generator.

The automatic choice takes the first that fits without being tight: real-time iteration, then linear,
each with the longest horizon up to the model file's.

## Not done

- **Your own model.** The page picks from controllers made ahead of time.
- **Flashing from the page.** It gives a folder for the Arduino IDE or `arduino-cli`.
- **The full nonlinear controller on the R4.** It is Rust and still needs a bridge to an Arduino sketch.
- The R4 sketch is only checked against a stub, not built with the R4's Arduino core.
- Controllers that need every state measured or have their own objective (`cart_pole`), and changing model
  parameters while running.

The first two need a program on the computer: generating needs Python and the Rust library, and flashing
needs the USB port. The plan is a small local server (`python -m gekko_rust.studio`) that serves this same page,
takes a Python file with `model()`, and calls the generator and `arduino-cli`.

## Test

```bash
node --test studio/tests/check.test.mjs
pytest tests/python/test_studio.py
```
