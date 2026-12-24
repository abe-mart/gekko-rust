// The studio's page: state, events and rendering. The rules are in check.js, the firmware in sketch.js.
import { METHODS, checkWiring, choose, fit, format, freePins, pinProblem } from './check.js';
import { GLYPHS, draw, pinAt } from './drawing.js';
import { defaultDevices, makeSketch } from './sketch.js';
import { zip } from './zip.js';

const BOARDS = ['uno_r3', 'uno_r4', 'nano'];
const DEVICES = ['tmp36', 'analog_linear', 'hcsr04', 'pwm', 'hbridge', 'led'];
const KEY = 'gekko-embedded-studio';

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

/** The project as check.js and sketch.js want it, with the limits set here in place of the catalog's. */
function project() {
  const model = structuredClone(models.find((m) => m.id === state.model));
  for (const o of model.outputs) Object.assign(o, state.limits[o.id]);
  return { board: boards[state.board], model, vref: state.vref, devices: state.devices };
}

function freshState(model, board) {
  const m = models.find((x) => x.id === model);
  return { model, board, vref: m.vref, auto: true, method: 'rti', steps: m.default_steps, limits: {}, devices: defaultDevices(m) };
}

/** A project from a file or an earlier visit, keeping only what makes sense. */
function clean(raw) {
  const m = models.find((x) => x.id === raw?.model);
  if (!m || !boards[raw.board] || !Array.isArray(raw.devices)) return null;
  const s = freshState(m.id, raw.board);
  s.vref = raw.vref === 3.3 ? 3.3 : 5;
  s.auto = raw.auto !== false;
  if (METHODS[raw.method]) s.method = raw.method;
  if (m.steps.includes(raw.steps)) s.steps = raw.steps;
  for (const o of m.outputs) {
    const l = raw.limits?.[o.id];
    if (!l) continue;
    s.limits[o.id] = {};
    for (const k of ['sp', 'trip']) if (Number.isFinite(l[k])) s.limits[o.id][k] = l[k];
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
  for (const o of p.model.outputs) {
    if (!(o.sp >= o.sp_min && o.sp <= o.sp_max)) problems.push({ level: 'error', text: `${o.name}: the set point goes from ${o.sp_min} to ${o.sp_max} ${o.unit}.` });
    if (!(o.trip > o.sp)) problems.push({ level: 'error', text: `${o.name}: the stop limit must be above the set point.` });
  }
  const ship = fit(state.method, state.steps, p, types, measurements);
  $('model').value = state.model;
  $('board').value = state.board;
  $('vref').value = state.vref;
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
      <p class="note" style="margin-top:10px">Select a device to edit it. Drag the end of its wire to another pin.</p>`;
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
    ${signals.length ? `<label for="signal">${t.kind === 'sensor' ? 'Measures' : 'Drives'}<select id="signal">${options([['', 'Choose'], ...signals.map((s) => [s.id, `${s.name} (${s.id})`])], d.signal ?? '')}</select></label>` : ''}
    <div class="two">${t.pins.map((r) => `<label for="pin-${r.role}">${t.pins.length > 1 ? `${esc(r.role[0].toUpperCase() + r.role.slice(1))} pin` : 'Pin'}<select id="pin-${r.role}" data-role="${r.role}">${options([['', 'Choose'], ...pinOptions(r)], d.pins[r.role] ?? '')}</select></label>`).join('')}</div>
    <div class="two">${t.params.map((q) => number(`param-${q.key}`, q.label, d.params[q.key] ?? q.value, q.unit === 'unit' ? signal?.unit : q.unit)).join('')}</div>
    ${t.kind === 'sensor' && signal ? `<div class="two">${number('limit-sp', 'Set point at start', signal.sp, signal.unit)}${number('limit-trip', 'Switch off above', signal.trip, signal.unit)}</div>` : ''}</div>`;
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
    ${f.flash ? bar('Flash', f.flash, p.board.flash, format.kb) : ''}${f.ram ? bar('RAM', f.ram, p.board.ram, format.kb) : ''}${f.time ? bar('Time', f.time, interval, format.ms, 'up to ') : ''}
    ${f.reasons.length ? `<ul>${f.reasons.map((r) => `<li>${esc(r)}</li>`).join('')}</ul>` : ''}
    ${f.verdict !== 'no' && !f.exportable ? '<p class="note">It should fit, but the studio cannot write firmware for it yet. The generated Rust code still needs a bridge to an Arduino sketch.</p>' : ''}
    ${f.flash ? `<p class="note">${p.board.measured_as === 'atmega328p' ? 'From a simulated chip running the whole sketch against a simulated plant.' : `Estimated from the compiled controller and the size of an Arduino sketch.${f.time_scaled ? ' The time is that of an Uno R3, scaled by clock speed.' : ''}`} Not confirmed on a real board.</p>` : ''}`;
}

const headers = {};
const loadHeader = (path) => (headers[path] ??= fetch(path).then((r) => (r.ok ? r.text() : Promise.reject(new Error(`${path}: ${r.status}`)))));

function files(p) {
  return { folder: 'mpc', sketch: makeSketch({ ...p }, types) };
}

function renderShip(p, problems, f) {
  const errors = problems.filter((x) => x.level === 'error');
  const blocked = errors.length ? 'Fix the wiring check first.' : f.verdict === 'no' ? 'This controller does not fit. Choose another in the grid above.' : !f.exportable ? 'No firmware for this controller yet. Choose another in the grid above.' : '';
  const canSave = downloads || !insideClaude;
  $('ship').innerHTML = blocked
    ? `<p>${blocked}</p>`
    : `${canSave ? '<button id="download" class="primary" type="button">Download firmware (.zip)</button>' : '<p>Copy both files into a folder named <code>mpc</code>, as <code>mpc.ino</code> and <code>controller.h</code>.</p>'}
      <ol><li>Unpack it and open <code>mpc/mpc.ino</code> in the Arduino IDE.</li><li>Choose ${esc(p.board.ide_board)} and the port, then Upload.</li>
      <li>Open the serial monitor at 115200 baud, line ending Newline. All outputs stay off until you type <code>g</code>. <code>x</code> stops.</li></ol>
      <p class="note">Or, with the Arduino CLI: <code>arduino-cli compile -b ${p.board.fqbn} -u -p PORT mpc</code></p>
      <p class="note">${p.board.untested ? `${esc(p.board.untested)} ` : ''}No generated firmware has run on a real board yet. Stay with the plant, and keep a way to cut its power.</p>`;
  if (message) $('ship').insertAdjacentHTML('beforeend', `<p role="status" style="margin-top:12px">${esc(message)}</p>`);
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
  $('board').onchange = (e) => change((s) => {
    s.board = e.target.value;
    for (const d of s.devices) for (const [r, pin] of Object.entries(d.pins)) if (!boards[s.board].pins.some((p) => p.id === pin)) delete d.pins[r];
  });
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
    if (id === 'signal') change(() => (d.signal = value || null));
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
    if (e.target.id !== 'download') return;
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
  let earlier = saved?.state;
  try {
    earlier ??= JSON.parse(localStorage.getItem(KEY));
  } catch {
    // Nothing usable remembered.
  }
  state = clean(earlier) ?? freshState('tclab', 'uno_r3');
  $('model').innerHTML = options([...models.map((x) => [x.id, x.name]), ['own', 'Your own GEKKO model: not yet', true]], state.model);
  $('board').innerHTML = options(b.map((x) => [x.id, x.name]), state.board);
  $('palette').innerHTML = d.map((t) => `<button type="button" id="add-${t.id}" class="${t.kind}" data-type="${t.id}" title="${esc(t.about)}"><svg viewBox="0 0 100 100" aria-hidden="true">${GLYPHS[t.icon]}</svg>Add ${esc(t.short)}</button>`).join('');
  $('foot').innerHTML = `<p>First version, to react to. Four example plants with controllers made ahead of time by GEKKO-RS (revision ${esc(r.generator_commit)}). Sizes and times come from simulation and estimates, not from real boards.</p>`;
  bind();
  update();
  const bench = $('drawing').parentElement;
  bench.scrollLeft = bench.scrollWidth; // on a phone: the pins in use are mostly on the right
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
