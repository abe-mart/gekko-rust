// What fits and works: controllers on a board, and the wiring. No browser code here.
import { readingRange } from './sketch.js';

// An Arduino sketch with USB serial on the R4: 43 KB flash, 4.3 KB RAM, measured with its core
// (r4-limits, 2026-12-23). 8 KB heap, 1 KB stack and the vectors are ram_reserved in boards/uno_r4.json.
const R4_SKETCH = { flash: 43 * 1024, ram: 4.3 * 1024 };
// 2.0 cycles per instruction on the R4 is an estimate (same source).
const R4_CYCLES = 2.0;

export const METHODS = {
  nmpc: { name: 'Full nonlinear', about: 'Solves the whole nonlinear problem every cycle.' },
  rti: { name: 'Real-time iteration', about: 'Simulates the nonlinear model and improves its plan one or a few times per cycle.' },
  linear: { name: 'Linear', about: 'Uses linear models stored on the PC. Best near its set points.' },
};

const kb = (b) => `${(b / 1024).toFixed(1)} KB`;
const ms = (t) => (t < 10 ? `${+t.toFixed(1)} ms` : t < 1000 ? `${Math.round(t)} ms` : `${+(t / 1000).toFixed(1)} s`);
export const format = { kb, ms };

/** Size and time of one controller on the board: { verdict: ok | tight | no, reasons, flash, ram, time } */
export function fit(method, steps, project, deviceTypes, measurements) {
  const { board, model, devices } = project;
  const entry = measurements.controllers[`${model.id}/${steps}/${method}`];
  const out = { method, steps, verdict: 'ok', reasons: [], exportable: false, header: entry?.header };
  const fail = (text, verdict = 'no') => {
    if (out.verdict !== 'no') out.verdict = verdict;
    out.reasons.push(text);
  };
  if (!board.methods.includes(method)) {
    fail(`Too large for an ${board.chip}`);
    return out;
  }
  if (!entry || entry.refused) {
    fail(entry ? refusal(entry.refused) : 'Not measured for this horizon');
    return out;
  }
  const extra = { flash: 0, ram: 0 };
  const usual = new Set(model.wiring.map((w) => w.type));
  for (const type of new Set(devices.map((d) => d.type))) {
    const cost = measurements.devices[type];
    if (usual.has(type) || !cost) continue;
    extra.flash += Math.max(0, cost.flash);
    extra.ram += Math.max(0, cost.ram);
  }
  const readMs = devices.reduce((t, d) => t + (deviceTypes[d.type].read_ms ?? 0), 0);
  const interval = model.interval_s * 1000;
  if (board.measured_as === 'atmega328p') {
    const a = entry.avr;
    if (a.too_large_to_link) {
      fail('The program does not fit the flash');
      return out;
    }
    out.flash = a.flash + extra.flash;
    const free = a.free - extra.ram;
    out.ram = board.ram - free;
    out.time = (a.ms ?? a.ms_max) + readMs;
    if (a.ms_first + readMs > interval && out.time <= interval) fail(`The first move comes late, after ${ms(a.ms_first + readMs)}`, 'tight');
    if (free < 0) fail(`Needs ${-free} bytes more RAM`);
    else if (free < 150) fail(`Only ${free} bytes of RAM never used`, 'tight');
    if (a.stopped?.length) fail('It stopped in the simulated run');
  } else {
    const a = entry.arm;
    out.flash = a.flash + R4_SKETCH.flash + extra.flash;
    out.ram = a.ram + R4_SKETCH.ram + board.ram_reserved + Math.max(0, (a.stack ?? 1024) - 1024);
    if (method === 'nmpc' && a.instructions_max) {
      out.time = (Math.max(a.instructions_first, a.instructions_max) * R4_CYCLES) / (board.clock_mhz * 1e3) + readMs;
    } else if (method !== 'nmpc' && !entry.avr.too_large_to_link) {
      // Not timed on this chip. The same C code on the R3, scaled by the clock alone: a 32-bit chip
      // with floating-point hardware also needs fewer cycles, so this should be on the high side.
      out.time = ((entry.avr.ms ?? entry.avr.ms_max) * 16) / board.clock_mhz + readMs;
      out.time_scaled = true;
    }
    if (out.ram > board.ram) fail(`Needs ${kb(out.ram - board.ram)} more RAM`);
  }
  const longest = Math.max(out.time ?? 0, ((entry.avr?.ms_first ?? 0) * 16) / board.clock_mhz + readMs);
  if (longest > 0.9 * board.code.watchdog_ms) fail(`A cycle takes about ${ms(longest)}. The watchdog restarts the board after ${ms(board.code.watchdog_ms)}`);
  if (entry.difference >= 5) fail(`In simulated runs over the set points, its moves are off by ${Math.round(entry.difference)} % of their range on average, compared with full nonlinear control`, 'tight');
  if (out.flash > board.flash) fail(`Needs ${kb(out.flash - board.flash)} more flash`);
  if (entry.estimated) {
    // Own models: times are rough, and several times longer in the first cycle or with many active limits.
    out.estimated = true;
    if (out.time > interval) fail(`Probably too slow: about ${ms(out.time)}, and the model wants a move every ${ms(interval)}`);
    else if (4 * out.time > interval) fail(`May be too slow in the first cycle or while many limits are active: otherwise about ${ms(out.time)} of ${ms(interval)}`, 'tight');
    if (4 * out.time > board.code.watchdog_ms && longest <= 0.9 * board.code.watchdog_ms) fail(`A slow cycle may exceed the ${ms(board.code.watchdog_ms)} after which the watchdog restarts the board`, 'tight');
  } else if (out.time > interval) {
    fail(`Too slow: up to ${ms(out.time)}, and the model wants a move every ${ms(interval)}`);
  } else if (out.time > 0.7 * interval) fail(`Little time to spare: up to ${ms(out.time)} of ${ms(interval)}`, 'tight');
  out.exportable = method !== 'nmpc' && Boolean(entry.header);
  return out;
}

function refusal(text) {
  const ram = text.match(/needs (\d+) bytes of RAM and a stack of at least (\d+), of (\d+)/);
  if (ram) return `Needs at least ${Number(ram[1]) + Number(ram[2]) - Number(ram[3])} bytes more RAM`;
  return text.split('\n')[0].replace(/^\w+: /, '');
}

/** The best controller that can be exported now, as { method, steps }, or null.
 * Never with a longer horizon than the model file has, but with a shorter one if that leaves room to spare. */
export function choose(project, deviceTypes, measurements) {
  const byLength = [...project.model.steps].sort((a, b) => b - a);
  for (const wanted of ['ok', 'tight']) {
    for (const method of ['rti', 'linear']) {
      const steps = byLength.filter((n) => n <= project.model.default_steps);
      for (const n of steps) {
        const f = fit(method, n, project, deviceTypes, measurements);
        if (f.verdict === wanted && f.exportable) return { method, steps: n };
      }
    }
  }
  return null;
}

/** Problems with the wiring: [{ level: error | warn, text, device? }] */
export function checkWiring(project, deviceTypes) {
  const { board, model, devices, vref } = project;
  const out = [];
  const add = (level, text, device) => out.push({ level, text, device: device?.id });
  const usedBy = {};
  for (const [kind, signals] of [['sensor', model.outputs], ['actuator', model.inputs]]) {
    for (const s of signals) {
      const n = devices.filter((d) => d.signal === s.id && deviceTypes[d.type].kind === kind).length;
      if (n === 0) add('error', `${s.name} has no ${kind}.`);
      if (n > 1) add('error', `${s.name} has ${n} ${kind}s. Keep one.`);
    }
  }
  for (const d of devices) {
    const t = deviceTypes[d.type];
    if (t.kind !== 'extra' && !d.signal) add('error', `${t.short} is not assigned to a signal.`, d);
    for (const { role, needs } of t.pins) {
      const pin = board.pins.find((p) => p.id === d.pins[role]);
      if (!pin) {
        add('error', `${t.short}: connect its ${role} pin.`, d);
        continue;
      }
      const why = pinProblem(pin, needs);
      if (why) add('error', `${t.short}: ${pin.id} ${why}.`, d);
      if (usedBy[pin.id]) add('error', `${pin.id} is used twice: ${usedBy[pin.id]} and ${t.short}.`, d);
      usedBy[pin.id] = t.short;
    }
    for (const p of t.params) {
      const v = Number(d.params[p.key] ?? p.value);
      if (d.params[p.key] === '' || !Number.isFinite(v)) add('error', `${t.short}: "${p.label}" needs a number.`, d);
      else if (v < (p.min ?? -Infinity) || v > (p.max ?? Infinity)) add('error', `${t.short}: "${p.label}" goes from ${p.min} to ${p.max}.`, d);
    }
    if (t.needs_reference && t.needs_reference !== vref) {
      add('warn', `${t.short} reads more finely with the ${t.needs_reference} V reference.`, d);
    }
    if (t.volts_from) {
      const [a, b] = t.volts_from.map((k) => Number(d.params[k] ?? t.params.find((p) => p.key === k).value));
      if (a === b) add('error', `${t.short}: its two voltages must differ.`, d);
      if (Math.max(a, b) > vref) add('error', `${t.short}: gives up to ${Math.max(a, b)} V, but the board reads at most ${vref} V.`, d);
    }
    const signal = [...model.outputs, ...model.inputs].find((s) => s.id === d.signal);
    if (t.kind === 'sensor' && signal) {
      const range = readingRange(d, t);
      if (range && (signal.trip > range[1] || signal.sp_min < range[0])) {
        add('warn', `${t.short} reads ${+range[0].toFixed(1)} to ${+range[1].toFixed(1)}, which does not cover ${signal.name} up to its stop limit, ${signal.trip} ${signal.unit}.`, d);
      }
    }
    if (t.kind === 'actuator' && signal) {
      const full = Number(d.params.full ?? 100);
      const zero = Number(d.params.zero ?? 0);
      if (!(full > zero)) add('error', `${t.short}: "Value at full power" must be above ${zero}.`, d);
      else if (full < signal.max) add('warn', `${t.short} reaches ${full} ${signal.unit}, but the controller plans with up to ${signal.max}.`, d);
      if (signal.min < zero && d.type === 'pwm') add('error', `${signal.name} goes down to ${signal.min}, below "Value at zero power".${signal.min < 0 ? ' A motor that turns both ways needs an H-bridge.' : ''}`, d);
    }
  }
  for (const o of model.outputs) {
    const unit = o.unit && ` ${o.unit}`;
    if (!(o.sp_min < o.sp_max)) add('error', `${o.name}: the lowest set point must be below the highest.`);
    else if (o.prepared && (o.sp_min < o.prepared[0] || o.sp_max > o.prepared[1])) {
      add('warn', `${o.name}: the controllers were made for set points from ${o.prepared[0]} to ${o.prepared[1]}${unit}. Press "Reload it" to make them for the new range.`);
    }
    if (o.sp_min < o.sp_max && !(o.sp >= o.sp_min && o.sp <= o.sp_max)) add('error', `${o.name}: the set point goes from ${o.sp_min} to ${o.sp_max}${unit}.`);
    if (o.trip === null || !Number.isFinite(o.trip)) add('error', `${o.name}: say above which reading everything switches off.`);
    else if (!(o.trip > o.sp)) add('error', `${o.name}: the stop limit must be above the set point.`);
  }
  for (const i of model.inputs) {
    if (!Number.isFinite(i.off) || i.off < i.min || i.off > i.max) add('error', `${i.name}: the value when stopped goes from ${i.min} to ${i.max}.`);
  }
  if (!(model.interval_s >= 0.001)) add('error', 'The time step is below a millisecond. Check the time unit.');
  if (model.interval_s > 86400) add('error', 'The time step is above a day. Check the time unit.');
  return out;
}

/** Why a pin cannot take a role, or '' if it can. */
export function pinProblem(pin, needs) {
  if (pin.reserved) return `is taken by ${pin.reserved}`;
  if (!pin.caps.includes(needs)) return { analog: 'cannot read a voltage', pwm: 'has no PWM', digital: 'is analog only' }[needs];
  return '';
}

/** Free pins that can take each role of a device type, or null. */
export function freePins(type, board, devices) {
  const taken = new Set(devices.flatMap((d) => Object.values(d.pins)));
  const pins = {};
  for (const { role, needs } of type.pins) {
    // Plain digital roles leave the PWM and analog pins to those that need them.
    const free = board.pins.filter((p) => !taken.has(p.id) && !pinProblem(p, needs));
    const cost = (p) => (needs === 'digital' ? p.caps.length + (p.note ? 1 : 0) : 0);
    const pin = free.sort((a, b) => cost(a) - cost(b))[0];
    if (!pin) return null;
    pins[role] = pin.id;
    taken.add(pin.id);
  }
  return pins;
}
