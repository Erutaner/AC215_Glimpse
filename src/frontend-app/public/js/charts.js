// Inline-SVG charts. One series, one hue: bars <= 24px, 4px rounded data-ends,
// hairline gridlines, labels in ink tokens, hover tooltips, and a table view.
import { el, esc, showTip, hideTip, compact } from "./ui.js";

const NS = "http://www.w3.org/2000/svg";
const svgEl = (tag, attrs = {}) => {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  return n;
};

function niceTicks(max, count = 4) {
  if (max <= 0) return [0];
  const raw = max / count;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) || mag * 10;
  const ticks = [];
  for (let v = 0; v <= max + step * 0.001; v += step) ticks.push(Math.round(v * 1000) / 1000);
  if (ticks[ticks.length - 1] < max) ticks.push(ticks[ticks.length - 1] + step);
  return ticks;
}

/** Rounded-top bar path (square at the baseline). */
function barPath(x, y, w, h, r) {
  r = Math.min(r, w / 2, h);
  const b = y + h;
  return `M${x},${b} V${y + r} a${r},${r} 0 0 1 ${r},-${r} h${w - 2 * r} a${r},${r} 0 0 1 ${r},${r} V${b} Z`;
}

function tableView(rows, labelKey, valueKey) {
  const d = el("details", {}, el("summary", {}, "Table view"));
  const t = el("table", {});
  for (const r of rows) t.append(el("tr", {}, el("td", {}, r[labelKey]), el("td", {}, String(r[valueKey]))));
  d.append(t);
  return d;
}

/** Draw once the card is in the DOM so the SVG can use the card's real width (crisp 1:1 text). */
function whenMounted(wrap, draw) {
  const run = () => {
    const w = wrap.clientWidth ? Math.max(260, wrap.clientWidth - 36) : 420;
    draw(w);
  };
  if (wrap.isConnected) run(); else requestAnimationFrame(() => (wrap.isConnected ? run() : requestAnimationFrame(run)));
}

/** Vertical columns for an ordered axis (years, months, weekdays, hours). */
export function columnChart({ title, subtitle, rows, labelKey = "label", valueKey = "count", height = 200, onPick }) {
  const wrap = el("div", { class: "chart" }, el("h3", {}, title), subtitle && el("div", { class: "sub" }, subtitle));
  if (!rows.length) { wrap.append(el("div", { class: "sub" }, "No data yet.")); return wrap; }
  whenMounted(wrap, (W) => drawColumns(wrap, { W, rows, labelKey, valueKey, height, onPick, title }));
  return wrap;
}

function drawColumns(wrap, { W, rows, labelKey, valueKey, height, onPick, title }) {
  const H = height, padL = 36, padR = 8, padT = 18, padB = 28;
  const max = Math.max(...rows.map((r) => r[valueKey]));
  const ticks = niceTicks(max);
  const top = ticks[ticks.length - 1];
  const innerW = W - padL - padR, innerH = H - padT - padB;
  const slot = innerW / rows.length;
  const bw = Math.min(24, slot * 0.62);
  const y = (v) => padT + innerH - (v / top) * innerH;
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": title });
  for (const t of ticks) {
    svg.append(svgEl("line", { x1: padL, x2: W - padR, y1: y(t), y2: y(t), class: t === 0 ? "axis" : "grid-line" }));
    const tx = svgEl("text", { x: padL - 6, y: y(t) + 4, "text-anchor": "end", class: "tick" }); tx.textContent = compact(t); svg.append(tx);
  }
  const maxIdx = rows.findIndex((r) => r[valueKey] === max);
  const labelEvery = Math.ceil(rows.length / Math.max(4, Math.floor(W / 48)));
  rows.forEach((r, i) => {
    const x = padL + slot * i + (slot - bw) / 2;
    const h = Math.max(0, innerH - (y(r[valueKey]) - padT));
    const bar = svgEl("path", { d: barPath(x, y(r[valueKey]), bw, h, 4), class: "bar", tabindex: "0" });
    const hit = svgEl("rect", { x: padL + slot * i, y: padT, width: slot, height: innerH, fill: "transparent" });
    const show = (e) => { const p = e.touches ? e.touches[0] : e; showTip(`${esc(r[labelKey])} <b>${r[valueKey]}</b>`, p.clientX, p.clientY); };
    for (const n of [bar, hit]) { n.addEventListener("mousemove", show); n.addEventListener("mouseleave", hideTip); if (onPick) { n.style.cursor = "pointer"; n.addEventListener("click", () => onPick(r)); } }
    svg.append(hit, bar);
    if (i === maxIdx) { const v = svgEl("text", { x: x + bw / 2, y: y(r[valueKey]) - 6, "text-anchor": "middle", class: "val" }); v.textContent = r[valueKey]; svg.append(v); }
    if (i % labelEvery === 0) { const c = svgEl("text", { x: padL + slot * i + slot / 2, y: H - 8, "text-anchor": "middle", class: "tick" }); c.textContent = r[labelKey]; svg.append(c); }
  });
  svg.style.height = H + "px";
  wrap.append(svg, tableView(rows, labelKey, valueKey));
}

/** Horizontal ranked bars (countries, cameras, concepts): value at the tip. */
export function barChart({ title, subtitle, rows, labelKey = "label", valueKey = "count", onPick }) {
  const wrap = el("div", { class: "chart" }, el("h3", {}, title), subtitle && el("div", { class: "sub" }, subtitle));
  if (!rows.length) { wrap.append(el("div", { class: "sub" }, "No data yet.")); return wrap; }
  whenMounted(wrap, (W) => drawBars(wrap, { W, rows, labelKey, valueKey, onPick, title }));
  return wrap;
}

function drawBars(wrap, { W, rows, labelKey, valueKey, onPick, title }) {
  const rowH = 30, padL = Math.min(150, Math.round(W * 0.34)), padR = 52, padT = 6;
  const H = padT + rows.length * rowH + 6;
  const max = Math.max(...rows.map((r) => r[valueKey]));
  const innerW = W - padL - padR;
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": title });
  rows.forEach((r, i) => {
    const yy = padT + i * rowH + 7;
    const w = Math.max(6, (r[valueKey] / max) * innerW);
    const label = svgEl("text", { x: padL - 10, y: yy + 12, "text-anchor": "end", class: "cat" });
    const maxChars = Math.max(8, Math.floor(padL / 7));
    label.textContent = r[labelKey].length > maxChars ? r[labelKey].slice(0, maxChars - 1) + "…" : r[labelKey];
    const track = svgEl("rect", { x: padL, y: yy, width: innerW, height: 16, rx: 4, class: "track" });
    const bar = svgEl("path", { d: `M${padL},${yy} h${w - 4} a4,4 0 0 1 4,4 v8 a4,4 0 0 1 -4,4 h-${w - 4} Z`, class: "bar" });
    const val = svgEl("text", { x: padL + w + 8, y: yy + 12, class: "val" }); val.textContent = r[valueKey];
    const hit = svgEl("rect", { x: 0, y: yy - 7, width: W, height: rowH, fill: "transparent" });
    const show = (e) => showTip(`${esc(r[labelKey])} <b>${r[valueKey]}</b>`, e.clientX, e.clientY);
    hit.addEventListener("mousemove", show); hit.addEventListener("mouseleave", hideTip);
    if (onPick) { hit.style.cursor = "pointer"; hit.addEventListener("click", () => onPick(r)); }
    svg.append(label, track, bar, val, hit);
  });
  svg.style.height = H + "px";
  wrap.append(svg, tableView(rows, labelKey, valueKey));
}

export function statTile(label, value, detail) {
  return el("div", { class: "tile" }, el("div", { class: "l" }, label), el("div", { class: "v" }, value), detail && el("div", { class: "d" }, detail));
}
