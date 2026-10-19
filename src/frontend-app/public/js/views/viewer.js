// Photo viewer: a dialog over the current view with details, actions, similar photos.
import { api } from "../api.js";
import { $, el, esc, fmtDate, fmtTime, toast, ICONS, setFavoriteUI } from "../ui.js";
import { state, navigate, refreshSidebar } from "../state.js";

let current = null;     // { id, list: [ids], index }
let lastFocus = null;

export function openViewer(photoId, list = null) {
  lastFocus = document.activeElement;
  const ids = list && list.length ? list : [photoId];
  current = { id: photoId, list: ids, index: Math.max(0, ids.indexOf(photoId)) };
  render();
}

export function closeViewer() {
  const v = $("#viewer");
  v.hidden = true; v.innerHTML = "";
  current = null;
  document.body.style.overflow = "";
  if (lastFocus && lastFocus.focus) lastFocus.focus();
}

function step(delta) {
  if (!current) return;
  const next = current.index + delta;
  if (next < 0 || next >= current.list.length) return;
  current.index = next; current.id = current.list[next];
  render();
}

async function render() {
  const v = $("#viewer");
  v.hidden = false;
  document.body.style.overflow = "hidden";
  v.innerHTML = `<div class="dlg" role="dialog" aria-modal="true" aria-label="Photo"><div class="pic"></div><div class="info"><div class="hd"><h2>Loading…</h2><button class="x" type="button" aria-label="Close">✕</button></div></div></div>`;
  $(".x", v).onclick = closeViewer;
  let data;
  try { data = await api.photo(current.id); } catch (e) { $(".info h2", v).textContent = "Could not load photo"; return; }
  if (!current || data.photo.id !== current.id) return;
  const p = data.photo;
  const title = p.tags?.length ? p.tags.slice(0, 3).join(" · ") : p.filename;
  const hasPrev = current.index > 0, hasNext = current.index < current.list.length - 1;

  const pic = $(".pic", v);
  pic.innerHTML = "";
  pic.append(el("img", { src: p.display_url, alt: title }));
  if (hasPrev) pic.append(el("button", { class: "navarrow prev", type: "button", "aria-label": "Previous photo", onclick: () => step(-1) }, "‹"));
  if (hasNext) pic.append(el("button", { class: "navarrow next", type: "button", "aria-label": "Next photo", onclick: () => step(1) }, "›"));

  const info = $(".info", v);
  info.innerHTML = "";
  const favBtn = el("button", { class: "btn", type: "button", "aria-pressed": String(p.favorite) }, p.favorite ? "♥ Favorited" : "♡ Favorite");
  favBtn.onclick = async () => {
    const on = favBtn.getAttribute("aria-pressed") !== "true";
    await api.favorite(p.id, on);
    favBtn.setAttribute("aria-pressed", String(on)); favBtn.textContent = on ? "♥ Favorited" : "♡ Favorite";
    const card = document.querySelector(`.card[data-id="${p.id}"]`); if (card) setFavoriteUI(card, on);
    toast(on ? "Saved to Favorites" : "Removed from Favorites");
    refreshSidebar();
  };
  const simBtn = el("button", { class: "btn primary", type: "button", onclick: () => { closeViewer(); navigate(`#/similar/${p.id}`); } }, "Find similar photos");
  const delBtn = p.deleted
    ? el("button", { class: "btn", type: "button", onclick: async () => { await api.restorePhoto(p.id); toast("Photo restored"); render(); } }, "Restore")
    : el("button", { class: "btn ghost", type: "button", onclick: async () => { await api.deletePhoto(p.id); toast("Moved to trash"); closeViewer(); document.dispatchEvent(new CustomEvent("glimpse:changed")); } }, "Move to trash");

  const kv = el("dl", { class: "kv" },
    el("dt", {}, "Date"), el("dd", {}, `${fmtDate(p.taken_at, true)}${p.taken_at ? " · " + fmtTime(p.taken_at) : ""}${p.taken_at_source === "file_mtime" ? " (file date)" : ""}`),
    el("dt", {}, "Place"), el("dd", {}, p.place || "Unknown place"),
    el("dt", {}, "Camera"), el("dd", {}, p.camera || "Unknown camera"),
    p.f_number && el("dt", {}, "Exposure"), p.f_number && el("dd", { class: "mono" }, `ƒ/${p.f_number}${p.exposure ? " · " + p.exposure : ""}${p.iso ? " · ISO " + p.iso : ""}${p.focal_length ? " · " + p.focal_length + " mm" : ""}`),
    el("dt", {}, "Size"), el("dd", {}, `${p.width} × ${p.height}`),
  );

  const tags = el("div", { class: "tags" }, ...p.tags.map((t, i) => el("span", { class: "tag" + (state.matched.has(t) ? " hit" : "") }, t,
    p.tag_scores?.[i] != null && el("span", { class: "p" }, Math.round(p.tag_scores[i] * 100) + "%"))));

  const qual = el("div", { class: "qual" }, "Quality", el("div", { class: "meter" }, el("i", { style: `width:${Math.round((p.quality || 0) * 100)}%` })),
    el("span", { class: "mono" }, (p.quality ?? 0).toFixed(2)), p.aesthetic != null && el("span", {}, `· aesthetic ${p.aesthetic.toFixed(1)}`));

  const colsBox = el("div", { class: "row" });
  const renderCols = async () => {
    const all = await api.collections("manual");
    const mine = new Set(data.collections.filter((c) => c.kind === "manual").map((c) => c.id));
    colsBox.innerHTML = "";
    for (const c of all) {
      const on = mine.has(c.id);
      colsBox.append(el("button", { class: "btn small", type: "button", "aria-pressed": String(on), onclick: async () => {
        if (on) await api.removeFromCollection(c.id, p.id); else await api.addToCollection(c.id, [p.id]);
        toast(on ? `Removed from ${c.name}` : `Added to ${c.name}`);
        data = await api.photo(p.id); renderCols(); refreshSidebar();
      } }, (on ? "✓ " : "+ ") + c.name));
    }
  };
  renderCols();
  const newForm = el("form", { class: "row", style: "margin-top:8px" },
    el("input", { class: "inp", placeholder: "New album", "aria-label": "New album name", style: "flex:1;min-width:0" }),
    el("button", { class: "btn small", type: "submit" }, "Create"));
  newForm.onsubmit = async (e) => { e.preventDefault(); const name = $("input", newForm).value.trim(); if (!name) return;
    await api.createCollection({ name, photo_ids: [p.id] }); $("input", newForm).value = ""; toast(`Created ${name}`); data = await api.photo(p.id); renderCols(); refreshSidebar(); };

  const autoCols = data.collections.filter((c) => c.kind === "auto");
  info.append(...[
    el("div", { class: "hd" }, el("h2", {}, title), el("button", { class: "x", type: "button", "aria-label": "Close", onclick: closeViewer }, "✕")),
    kv,
    autoCols.length ? el("div", {}, el("p", { class: "lbl" }, "Part of"), el("div", { class: "row" }, ...autoCols.map((c) => el("a", { class: "chip", href: `#/collection/${c.id}`, onclick: closeViewer }, c.name)))) : null,
    el("div", {}, el("p", { class: "lbl" }, "What Glimpse sees"), tags, el("p", { class: "note" }, "Concepts closest to this photo (zero-shot CLIP). Highlighted ones matched your search.")),
    qual,
    data.duplicate_group && el("div", { class: "dupnote" }, `This photo is one of ${data.duplicate_group.photos.length} near-duplicates${data.duplicate_group.best_photo_id === p.id ? " and the best of them" : ""}. `,
      el("a", { href: "#/duplicates", onclick: closeViewer }, "Review the group")),
    el("div", {}, el("p", { class: "lbl" }, "Albums"), colsBox, newForm),
    el("div", { class: "row" }, favBtn, simBtn, delBtn),
    el("div", { id: "simStrip" }, el("p", { class: "lbl" }, "Similar photos"), el("div", { class: "strip" }, el("span", { class: "note" }, "Loading…"))),
    p.attribution && el("p", { class: "note" }, `Photo by ${p.attribution}`),
  ].filter(Boolean));
  $(".x", info).focus();

  api.similar(p.id, 10).then((hits) => {
    const strip = $("#simStrip .strip", v); if (!strip) return;
    strip.innerHTML = "";
    if (!hits.length) { strip.append(el("span", { class: "note" }, "Nothing similar yet.")); return; }
    for (const h of hits) strip.append(el("button", { type: "button", title: `${(h.score * 100).toFixed(0)}% similar`, onclick: () => openViewer(h.photo.id, hits.map((x) => x.photo.id)) }, el("img", { src: h.photo.thumb_url, alt: "" })));
  }).catch(() => {});
}

export function initViewer() {
  $("#viewer").addEventListener("click", (e) => { if (e.target.id === "viewer") closeViewer(); });
  document.addEventListener("keydown", (e) => {
    const v = $("#viewer");
    if (v.hidden) return;
    if (e.key === "Escape") closeViewer();
    else if (e.key === "ArrowLeft") step(-1);
    else if (e.key === "ArrowRight") step(1);
    else if (e.key === "Tab") {
      const f = [...v.querySelectorAll("button,input,a[href]")]; if (!f.length) return;
      const a = f[0], z = f[f.length - 1];
      if (e.shiftKey && document.activeElement === a) { e.preventDefault(); z.focus(); }
      else if (!e.shiftKey && document.activeElement === z) { e.preventDefault(); a.focus(); }
    }
  });
}
