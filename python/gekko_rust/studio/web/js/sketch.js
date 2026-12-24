// Turns a project into an Arduino sketch. No browser code here: the page and the tests both use it.
//
// project: { board, model, vref, devices: [{ id, type, signal, pins: {role: pin id}, params }] }
//   with board, model as in boards/*.json and models/catalog.json
// deviceTypes: { id: contents of devices/<id>.json }

const cFloat = (v) => {
  const s = String(Number(v));
  return (/[.e]/.test(s) ? s : s + '.0') + 'f';
};

/** Fill in {{...}} of a device's code. Numbers become C constants. */
function fill(code, device, type, board, vref) {
  return code.replace(/\{\{([\w.]+)\}\}/g, (_, key) => {
    if (key === 'vref') return cFloat(vref);
    if (key === 'adc_steps') return cFloat(board.adc_steps);
    if (key.startsWith('pin.')) {
      const pin = board.pins.find((p) => p.id === device.pins[key.slice(4)]);
      if (!pin) throw new Error(`${type.name}: pin "${key.slice(4)}" is not connected`);
      return pin.code;
    }
    const param = type.params.find((p) => p.key === key);
    if (!param) throw new Error(`devices/${type.id}.json uses the unknown value ${key}`);
    const value = Number(device.params[key] ?? param.value);
    if (!Number.isFinite(value)) throw new Error(`${type.name}: ${param.label} is not a number`);
    return param.integer ? String(Math.round(value)) : cFloat(value);
  });
}

/** The values a reading can have, or null if any is possible. */
export function readingRange(device, type) {
  if (type.range) return type.range.map((v) => v + Number(device.params.offset ?? 0));
  if (!type.range_from) return null;
  const v = type.range_from.map((k) => Number(device.params[k] ?? type.params.find((p) => p.key === k).value));
  const [lo, hi] = [Math.min(...v), Math.max(...v)];
  const margin = 0.02 * (hi - lo);
  return [lo - margin, hi + margin];
}

export function makeSketch(project, deviceTypes) {
  const { board, model, vref, devices } = project;
  const typeOf = (d) => deviceTypes[d.type];
  const bound = (signal, kind) => {
    const d = devices.find((x) => x.signal === signal.id && typeOf(x).kind === kind);
    if (!d) throw new Error(`${signal.name} has no ${kind}`);
    return d;
  };
  const sensors = model.outputs.map((o) => bound(o, 'sensor'));
  const actuators = model.inputs.map((i) => bound(i, 'actuator'));
  const extras = devices.filter((d) => typeOf(d).kind === 'extra');
  const used = [...sensors, ...actuators, ...extras];
  const code = (d, part) => fill(typeOf(d)[part], d, typeOf(d), board, vref);
  const ny = sensors.length;
  const nu = actuators.length;
  const list = (values) => values.map(cFloat).join(', ');
  const ranges = sensors.map((d) => readingRange(d, typeOf(d)) ?? [-1e30, 1e30]);
  const wiring = used
    .map((d) => {
      const s = [...model.outputs, ...model.inputs].find((x) => x.id === d.signal);
      const pins = Object.entries(d.pins).map(([role, pin]) => `${role} ${pin}`).join(', ');
      return ` *     ${s ? (s.name === s.id ? s.id : `${s.name} (${s.id})`) : 'Extra'}: ${typeOf(d).name}, ${pins}`;
    })
    .join('\n');
  const usesAverage = sensors.some((d) => typeOf(d).read.includes('average('));
  const start = model.start.map((s) => (typeof s === 'number' ? cFloat(s) : `y[${model.outputs.findIndex((o) => o.id === s)}]`));
  const spExample = model.outputs.map((o) => o.sp).join(' ');
  const columns = ['time_s', ...model.outputs.map((o) => `sp_${o.id}`), ...model.outputs.map((o) => o.id), ...model.inputs.map((i) => i.id), 'status', 'solve_ms'];

  return `/* ${model.name} under model predictive control on an ${board.name}.
 * Written by GEKKO Embedded Control Studio. The controller itself is controller.h.
 *
 * Wiring (analog reference ${vref} V${vref !== board.supply_v ? ', connected to AREF' : ''}):
${wiring}
 *
 * Serial port, 115200 baud, line ending "Newline":
 *     g         start, and write a line per cycle. All outputs stay off until then
 *     s ${spExample}   set point${ny > 1 ? 's' : ''}
 *     x         stop, outputs off
 */
${board.code.includes.map((i) => `#include ${i}\n`).join('')}#include "controller.h"

const uint32_t INTERVAL = ${Math.round(model.interval_s * 1000)}; /* ms between cycles: the model's first time step */

/* By measured signal: ${model.outputs.map((o) => o.name).join(', ')} */
const float VALID_MIN[LMPC_NY] = {${list(ranges.map((r) => r[0]))}}; /* a working sensor stays inside */
const float VALID_MAX[LMPC_NY] = {${list(ranges.map((r) => r[1]))}};
const float TRIP[LMPC_NY] = {${list(model.outputs.map((o) => o.trip))}}; /* stop above this */
const float SP_MIN[LMPC_NY] = {${list(model.outputs.map((o) => o.sp_min))}};
const float SP_MAX[LMPC_NY] = {${list(model.outputs.map((o) => o.sp_max))}};
/* By output: ${model.inputs.map((i) => i.name).join(', ')} */
const float SAFE[LMPC_NU] = {${list(model.inputs.map((i) => i.off))}};

static lmpc_t mpc;
static float sp[LMPC_NY] = {${list(model.outputs.map((o) => o.sp))}};
static bool running = false;
static uint32_t started, next_cycle, next_check;
${
  usesAverage
    ? `
static float average(uint8_t pin, uint8_t samples) {
    uint16_t sum = 0;
    analogRead(pin); /* let the input settle after switching to it */
    for (uint8_t k = 0; k < samples; k++) sum += analogRead(pin);
    return (float)sum / samples;
}
`
    : ''
}
${sensors.map((d, i) => `static float read_${i}() { /* ${model.outputs[i].name} */\n    ${code(d, 'read')}\n}\n`).join('\n')}
${actuators.map((d, i) => `static void write_${i}(float value) { /* ${model.inputs[i].name} */\n    ${code(d, 'write')}\n}\n`).join('\n')}
/* Reads all sensors. Returns false if one reads what a working one cannot. */
static bool measure(float *y) {
${sensors.map((_, i) => `    y[${i}] = read_${i}();`).join('\n')}
    for (uint8_t i = 0; i < LMPC_NY; i++) {
        if (!(y[i] >= VALID_MIN[i] && y[i] <= VALID_MAX[i])) return false;
    }
    return true;
}

static void drive(const float *u) {
${actuators.map((_, i) => `    write_${i}(u[${i}]);`).join('\n')}
}

static void set_running(bool on) {
    running = on;
${extras.map((d) => `    ${code(d, 'show')}\n`).join('')}}

static void stop(const __FlashStringHelper *why) {
    drive(SAFE);
    set_running(false);
    Serial.print(F("# outputs off: "));
    Serial.println(why);
}

static void start() {
    float y[LMPC_NY];
    if (!measure(y)) return stop(F("a sensor reading makes no sense"));
    /* The model's states. Those that are not measured start at a guess. */
    const float x[LMPC_NX] = {${start.join(', ')}};
    lmpc_reset(&mpc, x, SAFE);
    set_running(true);
    started = next_cycle = millis();
    Serial.println(F("${columns.join(',')}"));
}

static void print(float v) {
    Serial.print(v);
    Serial.print(',');
}

static void control(const float *y) {
    float u[LMPC_NU];
    uint32_t begin = millis();
    uint8_t status = lmpc_step(&mpc, sp, y, u);
    uint32_t end = millis();
    if (status == LMPC_MODEL_FAILURE || status == LMPC_INVALID_INPUT) {
        return stop(F("the controller found no plan"));
    }
    drive(u);
    print((begin - started) / 1000.0f);
    for (uint8_t i = 0; i < LMPC_NY; i++) print(sp[i]);
    for (uint8_t i = 0; i < LMPC_NY; i++) print(y[i]);
    for (uint8_t i = 0; i < LMPC_NU; i++) print(u[i]);
    Serial.print(status);
    Serial.print(',');
    Serial.println(end - begin);
}

static void command(char *line) {
    if (line[0] == 'g' && !line[1]) {
        if (!running) start();
    } else if (line[0] == 'x' && !line[1]) {
        stop(F("stopped"));
    } else if (line[0] == 's' && line[1] == ' ') {
        float wanted[LMPC_NY];
        char *at = line + 1, *end;
        for (uint8_t i = 0; i < LMPC_NY; i++, at = end) {
            wanted[i] = strtod(at, &end);
            if (end == at || !(wanted[i] >= SP_MIN[i] && wanted[i] <= SP_MAX[i])) {
                Serial.println(F("# not a set point in range"));
                return;
            }
        }
        memcpy(sp, wanted, sizeof sp);
    } else if (line[0]) {
        Serial.println(F("# g: start, x: stop, s ${spExample}: set point${ny > 1 ? 's' : ''}"));
    }
}

static void listen() {
    static char line[${Math.max(16, 10 * ny + 4)}];
    static uint8_t n = 0;
    while (Serial.available()) {
        char ch = Serial.read();
        if (ch == '\\n' || ch == '\\r') {
            line[n] = 0;
            n = 0;
            command(line);
        } else if (n < sizeof line - 1) {
            line[n++] = ch;
        }
    }
}

void setup() {
    /* If the program ever hangs, the board restarts, and waits here with the outputs off. */
    ${board.code.watchdog_start}
${used.filter((d) => typeOf(d).setup).map((d) => `    ${code(d, 'setup')}\n`).join('')}    drive(SAFE);
${vref !== board.supply_v ? `    ${board.code.external_reference} /* before any reading */\n` : ''}    lmpc_init(&mpc);
    Serial.begin(115200);
    Serial.println(F("# ready, outputs off. Type g to start"));
    next_check = millis();
}

void loop() {
    ${board.code.watchdog_reset}
    listen();
    uint32_t now = millis();
    bool cycle = running && (int32_t)(now - next_cycle) >= 0;
    if (cycle || (running && (int32_t)(now - next_check) >= 0)) {
        next_check = now + 1000;
        float y[LMPC_NY];
        bool sane = measure(y), high = false;
        for (uint8_t i = 0; i < LMPC_NY; i++) high |= y[i] > TRIP[i];
        if (!sane) {
            stop(F("a sensor reading makes no sense"));
        } else if (high) {
            stop(F("a reading is above its limit"));
        } else if (cycle) {
            next_cycle += INTERVAL;
            if ((int32_t)(now - next_cycle) >= 0) next_cycle = now + 1; /* late: do not catch up */
            control(y);
        }
    }
${board.code.idle ? `    ${board.code.idle}\n` : ''}}
`.replace(/\n{3,}/g, '\n\n');
}

/** The project's default devices for a model, as the wiring in models/catalog.json lists them. */
export function defaultDevices(model) {
  return model.wiring.map((w, i) => ({ id: `d${i + 1}`, type: w.type, signal: w.signal, pins: { ...w.pins }, params: { ...w.params } }));
}
