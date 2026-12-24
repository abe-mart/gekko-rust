// Draws the bench: the board, the devices around it and the wires. Returns SVG text.
// Coordinates are thousandths of an inch on the board, scaled into a bench 3000 wide.
import { pinProblem } from './check.js';

const W = 3000;
const CARD = { w: 570, h: 230 };

export const GLYPHS = {
  temp: '<path d="M40 62V22a10 10 0 0 1 20 0v40a18 18 0 1 1-20 0M50 40v36"/>',
  gauge: '<path d="M14 72a38 38 0 1 1 72 0M50 62l18-24"/>',
  sonar: '<path d="M22 20h56M34 38h32M42 56h16M14 82q18-12 36 0t36 0"/>',
  power: '<path d="M56 10 26 54h22l-6 36 32-46H52z"/>',
  motor: '<circle cx="50" cy="50" r="36"/><path d="M34 66V36l16 18 16-18v30"/>',
  led: '<path d="M30 60V40a20 20 0 0 1 40 0v20zM42 60v28M58 60v28M78 18l10-8M84 36h12"/>',
};

function place(board) {
  const scale = board.width < 2000 ? 1.35 : 0.96;
  const x = (W - board.width * scale) / 2 + (board.width < 2000 ? 40 : 110); // the USB socket sticks out on the left
  return { scale, x, y: 440, bottom: 440 + board.height * scale };
}

export const pinAt = (board, pin) => {
  const p = place(board);
  return [p.x + pin.x * p.scale, p.y + pin.y * p.scale];
};

const rect = (x, y, w, h, fill, r = 0, more = '') => `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${fill}" ${more}/>`;

function parts(board) {
  const { width: w, height: h } = board;
  if (board.look === 'nano') {
    return rect(0, 0, w, h, 'var(--pcb)', 30) + rect(-60, 210, 330, 280, '#b9c0c2', 14) + rect(-60, 440, 330, 50, '#8d9698') +
      `<g transform="rotate(45 820 350)">${rect(680, 210, 280, 280, '#1d1f21', 14)}</g>` +
      rect(1120, 300, 130, 100, '#e8e4d6', 10) + '<circle cx="1185" cy="350" r="34" fill="#444"/>' +
      '<text class="silk" x="1420" y="370" text-anchor="middle">NANO</text>';
  }
  const pcb = `<path d="M30 0H2540L2600 60V480L2700 580V1840L2600 1940V2100H30Q0 2100 0 2070V30Q0 0 30 0Z" fill="var(--pcb)"/>`;
  const holes = [[550, 100], [600, 2000], [2600, 700], [2600, 1800]].map(([x, y]) => `<circle cx="${x}" cy="${y}" r="62" fill="var(--bench)"/>`).join('');
  const usb = board.usb === 'C'
    ? rect(-50, 430, 300, 350, '#c5cccd', 60) + rect(-50, 690, 300, 90, '#98a2a4', 40)
    : rect(-250, 380, 640, 470, '#c5cccd', 12) + rect(-250, 740, 640, 110, '#98a2a4') + rect(-250, 420, 60, 280, '#7d888a');
  const jack = rect(-70, 1650, 530, 350, '#232628', 20) + rect(-70, 1900, 530, 100, '#0f1112') + rect(-70, 1650, 130, 350, '#33383a', 20);
  const headers = [[690, 50, 1000, 100], [1750, 50, 800, 100], [1050, 1950, 800, 100], [1950, 1950, 600, 100]].map((r) => rect(...r, '#17191a', 8)).join('');
  const chip = board.look === 'qfp'
    ? Array.from({ length: 12 }, (_, i) => rect(1390 + 34 * i, 1010, 16, 480, '#cfd6d7') + rect(1340, 1062 + 34 * i, 480, 16, '#cfd6d7')).join('') + rect(1380, 1050, 400, 400, '#1d1f21', 16) + '<circle cx="1435" cy="1105" r="18" fill="#555b5d"/>'
    : Array.from({ length: 14 }, (_, i) => rect(1140 + 100 * i, 1290, 44, 400, '#cfd6d7')).join('') + rect(1100, 1330, 1400, 320, '#1d1f21', 14) + rect(1100, 1580, 1400, 70, '#101213', 14) + `<text x="1800" y="1510" text-anchor="middle" fill="#9aa3a5" font-size="80">ATMEGA328P</text>`;
  const small = rect(560, 430, 200, 110, '#dfe4e5', 50) + rect(430, 150, 200, 190, '#c5cccd', 12) + '<circle cx="530" cy="245" r="55" fill="#a32018"/>' +
    '<circle cx="640" cy="1500" r="105" fill="#d3d9da"/><circle cx="640" cy="1500" r="60" fill="#aeb8ba"/>' + rect(2430, 840, 90, 60, '#e9ffd8', 8);
  const title = `<text x="1420" y="820" text-anchor="middle" fill="#fff" font-size="210" font-weight="700">UNO ${board.look === 'qfp' ? 'R4' : 'R3'}</text>`;
  return pcb + holes + usb + jack + headers + chip + small + title;
}

/**
 * state: { board, model, devices, selected, role }. drag: { device, role, x, y } or null.
 */
export function draw({ board, model, devices, selected, role }, types, drag) {
  const at = place(board);
  const middle = board.height / 2;
  const first = (d) => board.pins.find((p) => Object.values(d.pins).includes(p.id));
  const rows = { top: [], bottom: [] };
  for (const d of devices) {
    const pin = first(d);
    rows[pin && pin.y < middle ? 'top' : 'bottom'].push(d);
  }
  const height = at.bottom + 440;
  const cards = [];
  const wires = [];
  const signals = [...model.outputs, ...model.inputs];
  for (const [side, list] of Object.entries(rows)) {
    list.sort((a, b) => (first(a)?.x ?? 0) - (first(b)?.x ?? 0));
    const w = Math.min(CARD.w, (W - 40) / Math.max(1, list.length) - 24);
    // Each card near its pin, then pushed apart.
    const xs = list.map((d) => (first(d) ? pinAt(board, first(d))[0] : 300) - w / 2);
    for (let i = 0; i < xs.length; i++) xs[i] = Math.max(xs[i], i ? xs[i - 1] + w + 24 : 20);
    for (let i = xs.length - 1; i >= 0; i--) xs[i] = Math.min(xs[i], i === xs.length - 1 ? W - 20 - w : xs[i + 1] - w - 24);
    list.forEach((d, i) => {
      const t = types[d.type];
      const y = side === 'top' ? 24 : height - 24 - CARD.h;
      const isSelected = d.id === selected;
      const signal = signals.find((s) => s.id === d.signal);
      const terminals = t.pins.map((p, k) => {
        const tx = xs[i] + (w * (k + 1)) / (t.pins.length + 1);
        const ty = side === 'top' ? y + CARD.h : y;
        const pin = board.pins.find((q) => q.id === d.pins[p.role]);
        const moving = drag && drag.device === d.id && drag.role === p.role;
        if (pin || moving) {
          const [px, py] = moving ? [drag.x, drag.y] : pinAt(board, pin);
          const bend = Math.max(90, Math.abs(py - ty) * 0.5) * (side === 'top' ? 1 : -1);
          const path = `M${tx} ${ty}C${tx} ${ty + bend} ${px} ${py - bend} ${px} ${py}`;
          wires.push(`<g class="${t.kind} ${selected && !isSelected ? 'dim' : ''}"><path class="halo" d="${path}"/><path class="wire" d="${path}"/></g>`);
        }
        return `<circle class="term ${pin ? '' : 'empty'}" data-device="${d.id}" data-role="${p.role}" cx="${tx}" cy="${ty}" r="34"><title>Drag the ${p.role} wire to a pin</title></circle>`;
      });
      const name = signal ? signal.name : t.kind === 'extra' ? t.name : 'Not assigned';
      const narrow = w < 420;
      cards.push(`<g class="dev ${t.kind} ${isSelected ? 'sel' : ''}" data-device="${d.id}" tabindex="0" role="button" aria-pressed="${isSelected}" aria-label="${name}, ${t.short}">
        <rect class="body" x="${xs[i]}" y="${y}" width="${w}" height="${CARD.h}" rx="22"/>
        ${narrow ? '' : `<g class="glyph" transform="translate(${xs[i] + 22} ${y + 62})">${GLYPHS[t.icon]}</g>`}
        <text x="${xs[i] + (narrow ? 24 : 144)}" y="${y + 104}" font-size="58" font-weight="600">${name}</text>
        <text class="sub" x="${xs[i] + (narrow ? 24 : 144)}" y="${y + 172}" font-size="54">${t.short}</text>
        ${terminals.join('')}</g>`);
    });
  }
  const chosen = devices.find((d) => d.id === (drag?.device ?? selected));
  const activeRole = drag?.role ?? role;
  const need = chosen && types[chosen.type].pins.find((p) => p.role === activeRole)?.needs;
  const usedPins = new Set(devices.flatMap((d) => Object.values(d.pins)));
  const top = (p) => p.y < middle;
  const label = (p) => {
    const [x, y] = [p.x, p.y + (board.look === 'nano' ? (top(p) ? 105 : -62) : top(p) ? 118 : -72)];
    return `<text class="silk" x="${x}" y="${y}" font-size="${board.look === 'nano' ? 40 : 52}" style="font-size:${board.look === 'nano' ? 38 : 50}px" text-anchor="middle">${p.label}</text>`;
  };
  const pins = [...board.power.map((p) => `<circle class="pin" cx="${p.x}" cy="${p.y}" r="24" opacity=".6"><title>${p.label}</title></circle>`),
    ...board.pins.map((p) => {
      const mine = chosen && chosen.pins[activeRole] === p.id;
      const free = need && !pinProblem(p, need) && (!usedPins.has(p.id) || mine);
      return `<circle class="pin ${mine ? 'now' : free ? 'free' : ''}" data-pin="${p.id}" cx="${p.x}" cy="${p.y}" r="${free ? 34 : 24}"><title>${p.id}${p.note ? `, ${p.note.toLowerCase()}` : ''}${p.caps.includes('pwm') ? ', PWM' : ''}</title></circle>${label(p)}`;
    })];
  const g = `<g transform="translate(${at.x} ${at.y}) scale(${at.scale})">${rect(14, 34, board.width - 20, board.height, '#000', 40, 'opacity=".18"')}${parts(board)}${pins.join('')}</g>`;
  return { viewBox: `0 0 ${W} ${Math.round(height)}`, svg: g + wires.join('') + cards.join('') };
}
