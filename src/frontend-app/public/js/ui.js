// Small DOM + formatting helpers shared by every view.

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

export const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "html") node.innerHTML = v;
    else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2).toLowerCase(), v);
    else if (k === "dataset") Object.assign(node.dataset, v);
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c === undefined || c === null || c === false) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

export const store = {
  get(k, d) { try { const v = localStorage.getItem("glimpse-" + k); return v ? JSON.parse(v) : d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem("glimpse-" + k, JSON.stringify(v)); } catch {} },
};

const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
export function fmtDate(iso, long = false) {
  if (!iso) return "Unknown date";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "Unknown date";
  return d.toLocaleDateString("en-US", long
    ? { weekday: "short", month: "long", day: "numeric", year: "numeric" }
    : { month: "short", day: "numeric", year: "numeric" });
}
export function fmtTime(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  return d.toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit" });
}
export function monthKey(iso) {
  if (!iso) return "unknown";
  return iso.slice(0, 7);
}
export function monthLabel(key) {
  if (key === "unknown") return "Unknown date";
  const [y, m] = key.split("-").map(Number);
  return `${MONTHS[m - 1]} ${y}`;
}
export const compact = (n) => (n >= 1000 ? (n / 1000).toFixed(n >= 10000 ? 0 : 1) + "K" : String(n));
export const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

export function toast(message, ms = 2600) {
  const t = el("div", { class: "toast", role: "status" }, message);
  $("#toasts").append(t);
  setTimeout(() => { t.style.opacity = "0"; t.style.transition = "opacity .25s"; setTimeout(() => t.remove(), 260); }, ms);
}

const tip = () => $("#tooltip");
export function showTip(html, x, y) { const t = tip(); t.innerHTML = html; t.hidden = false; t.style.left = x + "px"; t.style.top = y + "px"; }
export function hideTip() { tip().hidden = true; }

export function debounce(fn, ms = 200) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; }

export const ICONS = {
  grid: '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="7" height="7" rx="2"/><rect x="14" y="3" width="7" height="7" rx="2"/><rect x="3" y="14" width="7" height="7" rx="2"/><rect x="14" y="14" width="7" height="7" rx="2"/></svg>',
  heart: '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 20s-7-4.3-9-8.6C1.8 8.3 3.8 5 7 5c1.9 0 3.5 1 4.5 2.5h1C13.5 6 15.1 5 17 5c3.2 0 5.2 3.3 4 6.4C19 15.7 12 20 12 20z"/></svg>',
  heartFull: '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M12 21s-7.5-4.6-9.6-9.3C1 8.2 3.2 4.5 6.9 4.5c2 0 3.6 1.1 4.6 2.6 1-1.5 2.6-2.6 4.6-2.6 3.7 0 5.9 3.7 4.5 7.2C19.5 16.4 12 21 12 21z"/></svg>',
  heartLine: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M12 20s-7-4.3-9-8.6C1.8 8.3 3.8 5 7 5c1.9 0 3.5 1 4.5 2.5h1C13.5 6 15.1 5 17 5c3.2 0 5.2 3.3 4 6.4C19 15.7 12 20 12 20z"/></svg>',
  trips: '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 11l18-8-8 18-2-8-8-2z"/></svg>',
  album: '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 7h16v12H4z"/><path d="M7 4h10"/></svg>',
  copy: '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"/></svg>',
  chart: '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/></svg>',
  chat: '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 12a8 8 0 0 1-8 8H6l-3 3V12a8 8 0 0 1 8-8h2a8 8 0 0 1 8 8z"/></svg>',
  up: '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 16V4M7 9l5-5 5 5M4 20h16"/></svg>',
  how: '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="9"/><path d="M12 16v-4M12 8h.01" stroke-linecap="round"/></svg>',
  shot: '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="6" y="2" width="12" height="20" rx="3"/><path d="M11 18h2"/></svg>',
  trash: '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/></svg>',
  spark: '<svg width="22" height="22" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M12 2l1.9 5.6L19.5 9.5l-5.6 1.9L12 17l-1.9-5.6L4.5 9.5l5.6-1.9z"/><path d="M19 15l.9 2.1L22 18l-2.1.9L19 21l-.9-2.1L16 18l2.1-.9z"/></svg>',
  sun: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>',
  moon: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>',
};

/** Photo card used by every grid. */
export function photoCard(photo, { score, matched = [], onOpen, onFav, badge } = {}) {
  const label = badge ?? photo.place ?? (photo.is_screenshot ? "Screenshot" : "");
  const img = el("img", { src: photo.thumb_url, alt: "", loading: "lazy", width: 4, height: 3 });
  img.addEventListener("load", () => img.classList.add("loaded"), { once: true });
  if (img.complete && img.naturalWidth) img.classList.add("loaded");
  const title = photo.tags?.length ? photo.tags.slice(0, 2).join(" · ") : photo.filename;
  const card = el("div", { class: "card", dataset: { id: photo.id } },
    el("button", { class: "ph", type: "button", "aria-label": `${title}, ${fmtDate(photo.taken_at)}`, onclick: () => onOpen?.(photo) },
      img,
      score != null && el("span", { class: "score" }, score.toFixed(2)),
      label && el("span", { class: "badge" }, label),
      photo.deleted && el("span", { class: "flag" }, "In trash"),
      photo.dup_group_id && !photo.deleted && el("span", { class: "flag" }, "Duplicates"),
    ),
    el("button", { class: "heart", type: "button", "aria-pressed": String(!!photo.favorite), "aria-label": photo.favorite ? "Remove from favorites" : "Add to favorites",
      html: photo.favorite ? ICONS.heartFull : ICONS.heartLine, onclick: (e) => { e.stopPropagation(); onFav?.(photo, card); } }),
    el("div", { class: "meta" }, el("b", {}, title), el("span", {}, fmtDate(photo.taken_at))),
  );
  if (matched.length) card.title = "Matched: " + matched.join(", ");
  return card;
}

export function setFavoriteUI(card, on) {
  const h = $(".heart", card);
  if (!h) return;
  h.setAttribute("aria-pressed", String(on));
  h.innerHTML = on ? ICONS.heartFull : ICONS.heartLine;
}

/** Minimal, safe markdown: paragraphs, bullet lists, inline code; bold/headers stripped. */
export function markdown(text) {
  const lines = esc(text).replace(/\*\*(.+?)\*\*/g, "$1").replace(/^#+\s*/gm, "").split(/\r?\n/);
  let html = "", list = false;
  for (const raw of lines) {
    const line = raw.trim().replace(/`([^`]+)`/g, "<code>$1</code>");
    if (/^[-*•]\s+/.test(line)) { if (!list) { html += "<ul>"; list = true; } html += `<li>${line.replace(/^[-*•]\s+/, "")}</li>`; continue; }
    if (list) { html += "</ul>"; list = false; }
    if (line) html += `<p>${line}</p>`;
  }
  if (list) html += "</ul>";
  return html;
}

export function emptyState(title, body) {
  return el("div", { class: "empty" }, el("b", {}, title), body);
}
