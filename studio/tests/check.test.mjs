// node --test studio/tests
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import test from 'node:test';
import { checkWiring, choose, fit, freePins } from '../../python/gekko_rust/studio/web/js/check.js';
import { defaultDevices, makeSketch } from '../../python/gekko_rust/studio/web/js/sketch.js';

const json = (path) => JSON.parse(readFileSync(new URL(`../../python/gekko_rust/studio/web/${path}`, import.meta.url), 'utf8'));
const all = (dir) => Object.fromEntries(readdirSync(new URL(`../../python/gekko_rust/studio/web/${dir}`, import.meta.url)).map((f) => json(`${dir}/${f}`)).map((x) => [x.id, x]));
const boards = all('boards');
const types = all('devices');
const models = json('models/catalog.json');
const measurements = json('measurements.json');
const project = (model, board = 'uno_r3') => {
  const m = models.find((x) => x.id === model);
  return { board: boards[board], model: m, vref: m.vref, devices: defaultDevices(m) };
};

test('the default wiring of every plant suits every board, and gives a sketch', () => {
  for (const m of models) {
    for (const b of Object.keys(boards)) {
      const p = project(m.id, b);
      assert.deepEqual(checkWiring(p, types), []);
      assert.doesNotMatch(makeSketch(p, types), /\{\{|undefined|NaN[^;]/);
    }
  }
});

test('wiring mistakes are found', () => {
  const broken = (edit, model = 'tclab') => {
    const p = structuredClone(project(model));
    edit(p);
    return checkWiring(p, types).map((x) => `${x.level} ${x.text}`).join('\n');
  };
  assert.match(broken((p) => (p.devices[2].pins.signal = 'D4')), /error .*D4 has no PWM/);
  assert.match(broken((p) => (p.devices[0].pins.signal = 'D4')), /error .*D4 cannot read a voltage/);
  assert.match(broken((p) => (p.devices[0].pins.signal = 'A2')), /error A2 is used twice/);
  assert.match(broken((p) => (p.devices[4].pins.signal = 'D0')), /error .*serial port/);
  assert.match(broken((p) => p.devices.shift()), /error Temperature 1 has no sensor/);
  assert.match(broken((p) => delete p.devices[0].pins.signal), /error .*connect its signal pin/);
  assert.match(broken((p) => (p.vref = 3.3), 'quad_tank'), /error .*gives up to 4.5 V/);
  assert.match(broken((p) => (p.devices[0].params.y1 = 10), 'quad_tank'), /warn .*does not cover Level 1/);
  assert.match(broken((p) => (p.devices[2].params.full = 0), 'quad_tank'), /error .*must be above 0/);
});

test('what fits', () => {
  const f = (model, board, method, steps) => fit(method, steps, project(model, board), types, measurements);
  assert.equal(f('tclab', 'uno_r3', 'nmpc', 20).verdict, 'no');
  assert.equal(f('tclab', 'uno_r3', 'rti', 20).verdict, 'tight');
  assert.match(f('tclab', 'uno_r3', 'rti', 25).reasons[0], /more RAM/);
  assert.match(f('tclab', 'uno_r3', 'rti', 30).reasons[0], /more RAM/); // refused by the generator
  assert.match(f('motor_speed', 'uno_r3', 'rti', 20).reasons[0], /Too slow/);
  assert.equal(f('motor_speed', 'uno_r3', 'linear', 20).verdict, 'tight'); // late first move
  const nmpc = f('tclab', 'uno_r4', 'nmpc', 30);
  assert.deepEqual([nmpc.verdict, nmpc.exportable], ['ok', false]);
});

test('controllers that may not work are not called a fit', () => {
  const p = project('tclab');
  const with_ = (entry) => fit('rti', 15, p, types, { ...measurements, controllers: { 'tclab/15/rti': { header: 'x', ...entry } } });
  const avr = { flash: 20000, ram: 900, free: 500, ms: 100 };
  assert.equal(with_({ avr }).verdict, 'ok');
  assert.match(with_({ avr, difference: 19 }).reasons[0], /off by 19 %/);
  assert.match(with_({ avr: { ...avr, ms_first: 3900 } }).reasons[0], /watchdog/);
  assert.equal(with_({ avr: { ...avr, ms: 4100 }, estimated: true }).verdict, 'no');
  assert.equal(with_({ avr: { ...avr, ms: 1500 }, estimated: true }).verdict, 'tight');
  const wider = structuredClone(p);
  Object.assign(wider.model.outputs[0], { prepared: [30, 50], sp_max: 60 });
  assert.match(checkWiring(wider, types)[0].text, /made for set points from 30 to 50/);
});

test('the automatic choice can always be exported, and is no longer than the model asks', () => {
  for (const m of models) {
    for (const b of Object.keys(boards)) {
      const p = project(m.id, b);
      const best = choose(p, types, measurements);
      assert.ok(best && best.steps <= m.default_steps);
      assert.ok(fit(best.method, best.steps, p, types, measurements).exportable);
    }
  }
});

test('a new device gets free pins that suit it', () => {
  const p = project('tclab');
  assert.equal(freePins(types.tmp36, p.board, p.devices).signal, 'A1');
  const sonar = freePins(types.hcsr04, p.board, p.devices);
  assert.notEqual(sonar.trigger, sonar.echo);
  const full = p.board.pins.map((q) => ({ pins: { signal: q.id } }));
  assert.equal(freePins(types.led, p.board, full), null);
});
