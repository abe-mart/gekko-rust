// The studio's page: state, events and rendering. The rules are in check.js, the firmware in sketch.js.
import { METHODS, checkWiring, choose, fit, format, freePins, pinProblem } from './check.js';
import { GLYPHS, draw, pinAt } from './drawing.js';
import { defaultDevices, makeSketch } from './sketch.js';
import { zip } from './zip.js';
import { api, local } from './local.js';

const BOARDS = ['uno_r3', 'uno_r4', 'nano'];
const DEVICES = ['tmp36', 'analog_linear', 'hcsr04', 'pwm', 'hbridge', 'led'];
const KEY = 'gekko-embedded-studio';
const TIME_UNITS = [[1, 'seconds'], [60, 'minutes'], [3600, 'hours'], [0.001, 'milliseconds']];

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const get = async (path) => {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return r.json();
};

let boards, types, models, measurements;
let state; // what is saved and undone
let selected = null; // id of the selected device
let role = null; // which of its pins the next click on the board sets
let drag = null;
let tab = 'sketch';
let past = [];
let future = [];
let downloads = null;
let message = '';
let arduino = null; // local app: { found, core, ports }
let port = '';
let bootloader = 0; // for boards with fqbn_choices
let busy = ''; // what the Arduino tools are doing
let reading = false; // a model file
let said = null; // { ok, text }: how that ended

/** The project as check.js and sketch.js want it, with the limits set here in place of the catalog's. */
function project() {
  const model = structuredClone(models.find((m) => m.id === state.model));
  for (const s of [...model.outputs, ...model.inputs]) Object.assign(s, state.limits[s.id]);
  if (model.own) model.interval_s = model.interval * state.time_unit;
  return { board: boards[state.board], model, vref: state.vref, devices: state.devices };
}

function freshState(model, board) {
  const m = models.find((x) => x.id === model);
  return { model, board, vref: m.vref, time_unit: 1, auto: true, method: 'rti', steps: m.default_steps, limits: {}, devices: defaultDevices(m) };
}

/** A project from a file or an earlier visit, keeping only what makes sense. */
function clean(raw) {
  const m = models.find((x) => x.id === raw?.model);
  if (!m || !boards[raw.board] || !Array.isArray(raw.devices)) return null;
  const s = freshState(m.id, raw.board);
  s.vref = raw.vref === 3.3 ? 3.3 : 5;
  if (TIME_UNITS.some(([v]) => v === raw.time_unit)) s.time_unit = raw.time_unit;
  s.auto = raw.auto !== false;
  if (METHODS[raw.method]) s.method = raw.method;
  if (m.steps.includes(raw.steps)) s.steps = raw.steps;
  for (const o of [...m.outputs, ...m.inputs]) {
    const l = raw.limits?.[o.id];
    if (!l) continue;
    s.limits[o.id] = {};
    for (const k of ['sp', 'trip', 'sp_min', 'sp_max', 'off']) if (Number.isFinite(l[k])) s.limits[o.id][k] = l[k];
  }
  const signals = [...m.outputs, ...m.inputs].map((x) => x.id);
  s.devices = raw.devices.filter((d) => types[d?.type]).slice(0, 10).map((d, i) => {
    const t = types[d.type];
    const pins = {};
    for (const p of t.pins) if (boards[raw.board].pins.some((q) => q.id === d.pins?.[p.role])) pins[p.role] = d.pins[p.role];
    const params = {};
    for (const p of t.params) if (Number.isFinite(d.params?.[p.key])) params[p.key] = d.params[p.key];
    return { id: `d${i + 1}`, type: d.type, signal: signals.includes(d.signal) ? d.signal : null, pins, params };
  });
  return s;
}

function change(edit) {
  past.push(JSON.stringify(state));
  if (past.length > 100) past.shift();
  future = [];
  message = '';
  edit(state);
  update();
}

function step(from, to) {
  if (!from.length) return;
  to.push(JSON.stringify(state));
  state = JSON.parse(from.pop());
  update();
}

function update() {
  if (state.auto) {
    const best = choose(project(), types, measurements);
    if (best) Object.assign(state, best);
  }
  if (!state.devices.some((d) => d.id === selected)) selected = null;
  try {
    localStorage.setItem(KEY, JSON.stringify(state));
  } catch {
    // A private window: nothing is remembered.
  }
  render();
}

const device = () => state.devices.find((d) => d.id === selected);

function select(id, newRole) {
  selected = id;
  const d = device();
  const roles = d ? types[d.type].pins.map((p) => p.role) : [];
  role = newRole ?? roles.find((r) => !d.pins[r]) ?? roles[0] ?? null;
}

// Rendering

function render() {
  const p = project();
  const problems = checkWiring(p, types);
  const ship = fit(state.method, state.steps, p, types, measurements);
  $('model').value = state.model;
  $('board').value = state.board;
  $('vref').value = state.vref;
  $('reload').hidden = !p.model.own;
  $('own-status').textContent = reading ? 'Reading the model and making its controllers. This can take a minute.' : message;
  $('undo').disabled = !past.length;
  $('redo').disabled = !future.length;
  renderDrawing();
  renderInspector(p);
  renderChecks(p, problems);
  renderGrid(p);
  renderDetail(p, ship);
  renderShip(p, problems, ship);
}

function renderDrawing() {
  const p = project();
  const focused = document.activeElement?.closest?.('.dev')?.dataset.device;
  const { viewBox, svg } = draw({ ...p, selected, role }, types, drag);
  $('drawing').setAttribute('viewBox', viewBox);
  $('drawing').innerHTML = svg;
  if (focused) $('drawing').querySelector(`.dev[data-device="${focused}"]`)?.focus({ preventScroll: true });
}

const options = (list, value) => list.map(([v, text, off]) => `<option value="${esc(v)}" ${v === value ? 'selected' : ''} ${off ? 'disabled' : ''}>${esc(text)}</option>`).join('');
const number = (id, label, value, unit) => `<label for="${id}">${esc(label)}${unit ? `, ${esc(unit)}` : ''}<input id="${id}" type="number" step="any" value="${value}"></label>`;

function renderInspector(p) {
  const d = device();
  const box = $('inspector');
  if (!d) {
    box.innerHTML = `<h2>${esc(p.model.name)}</h2><p class="note">${esc(p.model.about)} A new move every ${format.ms(p.model.interval_s * 1000)}.</p>
      <p class="note" style="margin-top:10px">Select a device to edit it. Drag the end of its wire to another pin.</p>${p.model.own ? `<div class="fields"><label for="time-unit">The model's time is in<select id="time-unit">${options(TIME_UNITS, state.time_unit)}</select></label></div>` : ''}`;
    return;
  }
  const t = types[d.type];
  const signals = t.kind === 'sensor' ? p.model.outputs : t.kind === 'actuator' ? p.model.inputs : [];
  const signal = signals.find((s) => s.id === d.signal);
  const pinOptions = (r) => p.board.pins.filter((q) => !pinProblem(q, r.needs)).map((q) => {
    const by = state.devices.find((o) => Object.entries(o.pins).some(([k, v]) => v === q.id && !(o === d && k === r.role)));
    return [q.id, by ? `${q.id}, in use` : q.id, Boolean(by)];
  });
  box.innerHTML = `<div class="top"><h2>${esc(t.name)}</h2><button id="remove" type="button">Remove</button></div><p class="note">${esc(t.about)}</p><div class="fields">
    ${signals.length ? `<label for="signal">${t.kind === 'sensor' ? 'Measures' : 'Drives'}<select id="signal">${options([['', 'Choose'], ...signals.map((s) => [s.id, s.name === s.id ? s.id : `${s.name} (${s.id})`])], d.signal ?? '')}</select></label>` : ''}
    <div class="two">${t.pins.map((r) => `<label for="pin-${r.role}">${t.pins.length > 1 ? `${esc(r.role[0].toUpperCase() + r.role.slice(1))} pin` : 'Pin'}<select id="pin-${r.role}" data-role="${r.role}">${options([['', 'Choose'], ...pinOptions(r)], d.pins[r.role] ?? '')}</select></label>`).join('')}</div>
    <div class="two">${t.params.map((q) => number(`param-${q.key}`, q.label, d.params[q.key] ?? q.value, q.unit === 'unit' ? signal?.unit : q.unit)).join('')}</div>
    ${t.kind === 'sensor' && signal ? `<div class="two">${number('limit-sp', 'Set point at start', signal.sp, signal.unit)}${number('limit-trip', 'Switch off above', signal.trip ?? '', signal.unit)}${p.model.own ? number('limit-sp_min', 'Lowest set point', signal.sp_min, signal.unit) + number('limit-sp_max', 'Highest set point', signal.sp_max, signal.unit) : ''}</div>` : ''}
    ${t.kind === 'actuator' && signal && p.model.own ? `<div class="two">${number('limit-off', 'Value when stopped', signal.off, signal.unit)}</div>` : ''}</div>`;
}

function renderChecks(p, problems) {
  $('checks').innerHTML = `<h3>Wiring check</h3><ul>${
    problems.length
      ? problems.map((x) => `<li class="${x.level}">${esc(x.text)}</li>`).join('')
      : `<li class="ok">Every signal is connected to a pin that suits it.</li>`
  }</ul>${p.board.pin_ma < 20 ? `<p class="note" style="margin-top:10px">Pins of the ${esc(p.board.name)} give at most ${p.board.pin_ma} mA. Check what your driver stages draw.</p>` : ''}`;
}

function renderGrid(p) {
  const words = { ok: 'Fits', tight: 'Tight', no: 'No' };
  $('grid').innerHTML = `<thead><tr><th scope="col">Steps ahead</th>${p.model.steps.map((n) => `<th scope="col">${n}</th>`).join('')}</tr></thead><tbody>${Object.entries(METHODS)
    .map(([m, { name }]) => `<tr><th scope="row">${name}</th>${p.model.steps.map((n) => {
      const f = fit(m, n, p, types, measurements);
      const on = m === state.method && n === state.steps;
      return `<td><button type="button" id="fit-${m}-${n}" class="${f.verdict} ${f.verdict !== 'no' && !f.exportable ? 'later' : ''}" data-method="${m}" data-steps="${n}" aria-pressed="${on}" aria-label="${name}, ${n} steps: ${words[f.verdict]}">${words[f.verdict]}</button></td>`;
    }).join('')}</tr>`).join('')}</tbody>`;
  $('auto').setAttribute('aria-pressed', state.auto);
  $('auto').textContent = state.auto ? 'Picked automatically' : 'Pick the best for me';
  $('auto').disabled = state.auto;
}

function renderDetail(p, f) {
  const interval = p.model.interval_s * 1000;
  const bar = (label, value, limit, show, note = '') => {
    const part = value / limit;
    const color = part > 1 ? 'var(--no)' : part > 0.85 ? 'var(--tight)' : 'var(--pcb)';
    return `<div class="bar"><b>${label}</b><span>${note}${show(value)} of ${show(limit)}</span><i style="--p:${Math.min(100, 100 * part).toFixed(1)}%;--c:${color}"></i></div>`;
  };
  const seconds = f.steps === p.model.default_steps ? '' : ` The model file looks ${p.model.default_steps} steps ahead.`;
  $('detail').innerHTML = `<h3>${METHODS[f.method].name}, ${f.steps} steps</h3><p class="note">${METHODS[f.method].about}${seconds}</p>
    ${f.flash ? bar('Flash', f.flash, p.board.flash, format.kb) : ''}${f.ram ? bar('RAM', f.ram, p.board.ram, format.kb) : ''}${f.time ? bar('Time', f.time, interval, format.ms, f.estimated ? 'about ' : 'up to ') : ''}
    ${f.reasons.length ? `<ul>${f.reasons.map((r) => `<li>${esc(r)}</li>`).join('')}</ul>` : ''}
    ${f.verdict !== 'no' && !f.exportable ? '<p class="note">It should fit, but the studio cannot write firmware for it yet. The generated Rust code still needs a bridge to an Arduino sketch.</p>' : ''}
    ${f.flash ? `<p class="note">${f.estimated ? 'Estimated from the generated controller. A build gives the exact flash. Times are rough.' : p.board.measured_as === 'atmega328p' ? 'From a simulated chip running the whole sketch against a simulated plant.' : `Estimated from the compiled controller and the size of an Arduino sketch.${f.time_scaled ? ' The time is that of an Uno R3, scaled by clock speed.' : ''}`} Not confirmed on a real board.</p>` : ''}`;
}

const headers = {};
const loadHeader = (path) => (headers[path] ??= (local ? api.text(path) : fetch(path).then((r) => (r.ok ? r.text() : Promise.reject(new Error(`${path}: ${r.status}`))))));

function files(p) {
  return { folder: 'mpc', sketch: makeSketch({ ...p }, types) };
}

function renderShip(p, problems, f) {
  const errors = problems.filter((x) => x.level === 'error');
  const blocked = errors.length ? 'Fix the wiring check first.' : f.verdict === 'no' ? 'This controller does not fit. Choose another in the grid above.' : !f.exportable ? 'No firmware for this controller yet. Choose another in the grid above.' : '';
  const canSave = downloads || !insideClaude;
  $('ship').innerHTML = blocked
    ? `<p>${blocked}</p>`
    : `${local ? flashPanel(p) : ''}${canSave ? `<button id="download" class="${local ? '' : 'primary'}" type="button" ${local ? 'style="margin-top:12px"' : ''}>Download firmware (.zip)</button>` : '<p>Copy both files into a folder named <code>mpc</code>, as <code>mpc.ino</code> and <code>controller.h</code>.</p>'}
      ${local ? '' : `<ol><li>Unpack it and open <code>mpc/mpc.ino</code> in the Arduino IDE.</li><li>Choose ${esc(p.board.ide_board)} and the port, then Upload.</li>
      <li>Open the serial monitor at 115200 baud, line ending Newline. All outputs stay off until you type <code>g</code>. <code>x</code> stops.</li></ol>
      <p class="note">Or, with the Arduino CLI: <code>arduino-cli compile -b ${p.board.fqbn} -u -p PORT mpc</code></p>`}
      <p class="note">${p.board.untested ? `${esc(p.board.untested)} ` : ''}No generated firmware has run on a real board yet. Stay with the plant, and keep a way to cut its power.</p>`;
  if (message && !local) $('ship').insertAdjacentHTML('beforeend', `<p role="status" style="margin-top:12px">${esc(message)}</p>`);
  $('tab-sketch').setAttribute('aria-pressed', tab === 'sketch');
  $('tab-header').setAttribute('aria-pressed', tab === 'header');
  $('code-box').hidden = Boolean(blocked);
  const code = $('code');
  if (blocked) code.textContent = '';
  else if (tab === 'sketch') code.textContent = files(p).sketch;
  else {
    code.textContent = 'Loading';
    loadHeader(f.header).then((text) => tab === 'header' && (code.textContent = text), (e) => (code.textContent = `Could not load it. ${e.message}`));
  }
}

const fqbn = (board) => board.fqbn_choices?.[bootloader]?.[0] ?? board.fqbn;

function flashPanel(p) {
  const off = busy ? 'disabled' : '';
  const result = busy ? `<p role="status">${esc(busy)}</p>` : said ? `<p role="status" class="said ${said.ok ? 'ok' : 'error'}">${esc(said.text)}</p>` : '';
  if (!arduino) return `<div class="flash">${result || '<p>Looking for the Arduino tools.</p>'}</div>`;
  if (!arduino.found) return `<div class="flash"><p>To flash from here, install the <a href="https://www.arduino.cc/en/software">Arduino IDE 2</a>, then check again.</p><div class="row"><button id="ports" type="button" ${off}>Check again</button></div>${result}</div>`;
  if (!arduino.core) return `<div class="flash"><p>The Arduino tools have no compiler for this board yet.</p><div class="row"><button id="install" class="primary" type="button" ${off}>Download it from Arduino</button></div>${result}</div>`;
  const ports = arduino.ports.map((x) => [x.address, `${x.address}, ${x.board || 'unknown board'}`, !x.suits]);
  if (!arduino.ports.some((x) => x.address === port && x.suits)) port = arduino.ports.find((x) => x.suits)?.address ?? '';
  return `<div class="flash"><div class="row"><label for="port">Port<select id="port">${options(ports.length ? ports : [['', 'No board found']], port)}</select></label><button id="ports" type="button" ${off}>Refresh</button></div>
    ${p.board.fqbn_choices ? `<label for="bootloader">Bootloader<select id="bootloader">${options(p.board.fqbn_choices.map(([, text], i) => [i, text]), bootloader)}</select></label>` : ''}
    <div class="row"><button id="flash" class="primary" type="button" ${port ? off : 'disabled'}>Build and flash</button><button id="build" type="button" ${off}>Only build</button></div>
    <p class="note">Flashing replaces the program on the board. Then open a serial monitor at 115200 baud, line ending Newline: <code>g</code> starts, <code>x</code> stops.</p>${result}</div>`;
}

/** Runs one request of the local app, with its progress and its outcome on the page. */
async function work(text, request) {
  if (busy) return;
  busy = text;
  said = null;
  render();
  try {
    said = await request();
  } catch (e) {
    said = { ok: false, text: e.message };
  }
  busy = '';
  render();
}

const lookForBoards = () => work('Looking for boards.', async () => void (arduino = await api.post('arduino', { fqbn: fqbn(boards[state.board]) })));

function build(target) {
  const p = project();
  const f = fit(state.method, state.steps, p, types, measurements);
  const request = { fqbn: fqbn(p.board), header: f.header, sketch: files(p).sketch, port: target };
  return work(target ? `Building, then flashing ${target}. Keep the cable in.` : 'Building.', async () => {
    const r = await api.post('build', request);
    const sizes = `${format.kb(r.flash)} of flash and ${format.kb(r.ram)} of RAM before the stack`;
    return { ok: true, text: r.uploaded ? `Flashed. The program takes ${sizes}. The board waits with its outputs off until you type g in the serial monitor.` : `It builds. The program takes ${sizes}.` };
  });
}

function addOwn(own) {
  const { model, controllers } = own;
  models = [...models.filter((m) => m.id !== model.id), model];
  for (const k of Object.keys(measurements.controllers)) if (k.startsWith(`${model.id}/`)) delete measurements.controllers[k];
  Object.assign(measurements.controllers, controllers);
  for (const e of Object.values(controllers)) delete headers[e.header];
  listModels();
}

const listModels = () => ($('model').innerHTML = options([...models.map((x) => [x.id, x.name]), ...(local ? [] : [['own', 'Your own GEKKO model: local app only', true]])], state?.model));

async function openModel(action, request) {
  if (reading) return;
  reading = true;
  message = '';
  render();
  try {
    const own = await api.post(action, request);
    addOwn(own);
    reading = false;
    // Read again: keep the wiring and settings that still make sense.
    const next = state.model === own.model.id ? clean(state) : freshState(own.model.id, state.board);
    change(() => (state = next));
  } catch (e) {
    reading = false;
    say(e.message);
  }
}

// Events

const insideClaude = Boolean(window.claude);

async function save(filename, data) {
  if (downloads) return downloads.save({ filename, data });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(data);
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}

function say(text) {
  message = text;
  render();
}

function assignPin(pin) {
  const d = device();
  if (!d || !role) return;
  const need = types[d.type].pins.find((p) => p.role === role).needs;
  const board = boards[state.board];
  if (pinProblem(board.pins.find((p) => p.id === pin), need)) return;
  if (state.devices.some((o) => Object.entries(o.pins).some(([k, v]) => v === pin && !(o === d && k === role)))) return;
  change(() => (d.pins[role] = pin));
  select(d.id);
  render();
}

function bind() {
  $('model').onchange = (e) => change(() => (state = freshState(e.target.value, state.board)));
  $('board').onchange = (e) => {
    change((s) => {
    s.board = e.target.value;
    bootloader = 0;
    for (const d of s.devices) for (const [r, pin] of Object.entries(d.pins)) if (!boards[s.board].pins.some((p) => p.id === pin)) delete d.pins[r];
    });
    if (local) lookForBoards();
  };
  $('open-model').onchange = async (e) => {
    const file = e.target.files[0];
    e.target.value = '';
    if (file) openModel('open', { name: file.name, text: await file.text() });
  };
  $('reload').onclick = () => openModel('load', { id: state.model, limits: state.limits });
  $('ship').onchange = (e) => {
    if (e.target.id === 'port') port = e.target.value;
    if (e.target.id === 'bootloader') bootloader = Number(e.target.value);
  };
  $('vref').onchange = (e) => change((s) => (s.vref = Number(e.target.value)));
  $('undo').onclick = () => step(past, future);
  $('redo').onclick = () => step(future, past);
  document.addEventListener('keydown', (e) => {
    if (e.target.matches('input,select')) return;
    const key = e.key.toLowerCase();
    if ((e.ctrlKey || e.metaKey) && (key === 'z' || key === 'y')) {
      e.preventDefault();
      if (key === 'y' || e.shiftKey) step(future, past);
      else step(past, future);
    }
    if (key === 'escape') {
      select(null);
      render();
    }
  });
  $('save').onclick = () => save('project.json', new Blob([JSON.stringify(state, null, 1)], { type: 'application/json' })).catch(() => {});
  $('open').onchange = async (e) => {
    const file = e.target.files[0];
    e.target.value = '';
    let next = null;
    try {
      next = clean(JSON.parse(await file.text()));
    } catch {
      // Not JSON: the same answer as for another program's file.
    }
    if (next) change(() => (state = next));
    else say('That file is not a studio project.');
  };
  $('palette').onclick = (e) => {
    const type = types[e.target.closest('button')?.dataset.type];
    if (!type || state.devices.length >= 10) return;
    const p = project();
    const signals = type.kind === 'sensor' ? p.model.outputs : type.kind === 'actuator' ? p.model.inputs : [];
    const open = signals.find((s) => !state.devices.some((d) => d.signal === s.id));
    const id = `d${1 + Math.max(0, ...state.devices.map((d) => Number(d.id.slice(1))))}`;
    change((s) => s.devices.push({ id, type: type.id, signal: open?.id ?? null, pins: freePins(type, p.board, s.devices) ?? {}, params: {} }));
    select(id);
    render();
  };

  const svg = $('drawing');
  const point = (e) => {
    const q = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.getScreenCTM().inverse());
    return { x: q.x, y: q.y };
  };
  svg.addEventListener('pointerdown', (e) => {
    const term = e.target.closest('.term');
    if (!term) return;
    e.preventDefault();
    select(term.dataset.device, term.dataset.role);
    drag = { device: selected, role, ...point(e) };
    svg.setPointerCapture(e.pointerId);
    render();
  });
  svg.addEventListener('pointermove', (e) => {
    if (!drag) return;
    Object.assign(drag, point(e));
    renderDrawing();
  });
  const drop = (e) => {
    if (!drag) return;
    const { x, y } = e.type === 'pointerup' ? point(e) : { x: NaN, y: NaN };
    drag = null;
    const board = boards[state.board];
    const near = board.pins.map((p) => ({ p, d: Math.hypot(pinAt(board, p)[0] - x, pinAt(board, p)[1] - y) })).sort((a, b) => a.d - b.d)[0];
    if (near.d < 90) assignPin(near.p.id);
    render();
  };
  svg.addEventListener('pointerup', drop);
  svg.addEventListener('pointercancel', drop);
  svg.addEventListener('click', (e) => {
    if (e.target.closest('.term')) return;
    const pin = e.target.closest('.pin[data-pin]')?.dataset.pin;
    const dev = e.target.closest('.dev')?.dataset.device;
    if (dev) select(dev);
    else if (pin && selected) return assignPin(pin);
    else if (pin) select(state.devices.find((d) => Object.values(d.pins).includes(pin))?.id ?? null);
    else select(null);
    render();
  });
  svg.addEventListener('keydown', (e) => {
    const dev = e.target.closest?.('.dev')?.dataset.device;
    if (!dev) return;
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      select(dev);
      render();
    }
    if (e.key === 'Delete' || e.key === 'Backspace') change((s) => (s.devices = s.devices.filter((d) => d.id !== dev)));
  });

  $('inspector').onclick = (e) => {
    if (e.target.id === 'remove') change((s) => (s.devices = s.devices.filter((d) => d.id !== selected)));
  };
  $('inspector').onchange = (e) => {
    const { id, value } = e.target;
    const d = device();
    const v = value === '' ? '' : Number(value);
    if (id === 'time-unit') change((s) => (s.time_unit = v));
    else if (id === 'signal') change(() => (d.signal = value || null));
    else if (id.startsWith('pin-')) {
      const r = e.target.dataset.role;
      change(() => (value ? (d.pins[r] = value) : delete d.pins[r]));
    } else if (id.startsWith('param-')) change(() => (d.params[id.slice(6)] = v));
    else if (id.startsWith('limit-')) change((s) => (s.limits[d.signal] = { ...s.limits[d.signal], [id.slice(6)]: v === '' ? null : v }));
    $(id)?.focus({ preventScroll: true });
  };
  $('grid').onclick = (e) => {
    const b = e.target.closest('button');
    if (!b) return;
    change((s) => Object.assign(s, { auto: false, method: b.dataset.method, steps: Number(b.dataset.steps) }));
    $(b.id).focus({ preventScroll: true });
  };
  $('auto').onclick = () => change((s) => (s.auto = true));
  $('tab-sketch').onclick = () => ((tab = 'sketch'), render());
  $('tab-header').onclick = () => ((tab = 'header'), render());
  $('copy').onclick = async () => {
    try {
      await navigator.clipboard.writeText($('code').textContent);
      $('copy').textContent = 'Copied';
    } catch {
      $('copy').textContent = 'Select the text and copy it';
    }
    setTimeout(() => ($('copy').textContent = 'Copy'), 1500);
  };
  $('ship').onclick = async (e) => {
    const { id } = e.target;
    if (id === 'ports') return lookForBoards();
    if (id === 'flash') return build(port);
    if (id === 'build') return build();
    if (id === 'install') {
      return work('Downloading the compiler. This takes a few minutes.', async () => {
        arduino = await api.post('install', { fqbn: fqbn(boards[state.board]) });
        return { ok: true, text: 'Installed.' };
      });
    }
    if (id !== 'download') return;
    const p = project();
    const f = fit(state.method, state.steps, p, types, measurements);
    let data;
    try {
      const { folder, sketch } = files(p);
      data = zip([{ name: `${folder}/${folder}.ino`, text: sketch }, { name: `${folder}/controller.h`, text: await loadHeader(f.header) }]);
    } catch (error) {
      return say(`Could not build the firmware. ${error.message}`);
    }
    try {
      await save(`mpc-${state.model}-${state.board}.zip`, data);
    } catch {
      say('Nothing was saved.');
    }
  };
}

async function start(saved) {
  const [b, d, m, r] = await Promise.all([
    Promise.all(BOARDS.map((id) => get(`boards/${id}.json`))),
    Promise.all(DEVICES.map((id) => get(`devices/${id}.json`))),
    get('models/catalog.json'),
    get('measurements.json'),
  ]);
  boards = Object.fromEntries(b.map((x) => [x.id, x]));
  types = Object.fromEntries(d.map((x) => [x.id, x]));
  models = m;
  measurements = r;
  if (local) {
    $('inspector').textContent = 'Starting. Your own models can take a minute.';
    for (const own of (await api.post('own_models')).models) {
      if (own.error) message += `${own.name}: ${own.error}\n`;
      else addOwn(own);
    }
  }
  let earlier = saved?.state;
  try {
    earlier ??= JSON.parse(localStorage.getItem(KEY));
  } catch {
    // Nothing usable remembered.
  }
  const own = models.filter((x) => x.own).pop();
  state = clean(earlier);
  if (own && state?.model !== own.id) state = freshState(own.id, state?.board ?? 'uno_r3');
  state ??= freshState('tclab', 'uno_r3');
  listModels();
  $('own').hidden = !local;
  $('board').innerHTML = options(b.map((x) => [x.id, x.name]), state.board);
  $('palette').innerHTML = d.map((t) => `<button type="button" id="add-${t.id}" class="${t.kind}" data-type="${t.id}" title="${esc(t.about)}"><svg viewBox="0 0 100 100" aria-hidden="true">${GLYPHS[t.icon]}</svg>Add ${esc(t.short)}</button>`).join('');
  $('foot').innerHTML = `<p>First version. Four example plants with controllers made ahead of time by GEKKO-RS (revision ${esc(r.generator_commit)}). Sizes and times come from simulation and estimates, not from real boards.</p>`;
  bind();
  update();
  const bench = $('drawing').parentElement;
  bench.scrollLeft = bench.scrollWidth; // on a phone: the pins in use are mostly on the right
  if (local) lookForBoards();
  window.claude?.use?.('downloads').then((x) => {
    downloads = x;
    render();
  });
}

const hot = window.claude?.hot;
hot?.snapshot?.(() => ({ state }));
const begin = (saved) => start(saved).catch((e) => ($('inspector').textContent = `The studio could not start. ${e.message}`));
if (hot?.ready) hot.ready(begin);
else begin(hot?.data);
