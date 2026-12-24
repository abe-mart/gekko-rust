// Reads a project from standard input, writes its sketch to standard output:
//   { "board": id, "model": id, "vref"?, "devices"? }   (default wiring if there are no devices)
import { readFileSync, readdirSync } from 'node:fs';
import { defaultDevices, makeSketch } from '../../python/gekko_rust/studio/web/js/sketch.js';

const json = (path) => JSON.parse(readFileSync(new URL(`../../python/gekko_rust/studio/web/${path}`, import.meta.url), 'utf8'));
const types = Object.fromEntries(
  readdirSync(new URL('../../python/gekko_rust/studio/web/devices', import.meta.url)).map((f) => json(`devices/${f}`)).map((d) => [d.id, d]),
);
const wanted = JSON.parse(readFileSync(0, 'utf8'));
const model = json('models/catalog.json').find((m) => m.id === wanted.model);
const board = json(`boards/${wanted.board}.json`);
const devices = wanted.devices ?? defaultDevices(model);
process.stdout.write(makeSketch({ board, model, vref: wanted.vref ?? model.vref, devices }, types));
