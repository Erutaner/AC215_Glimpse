// Trips & events (automatic) and albums (manual).
import { api } from "../api.js";
import { $, el, esc, fmtDate, toast, emptyState, plural } from "../ui.js";
import { navigate, refreshSidebar } from "../state.js";
import { photoGrid } from "./library.js";

function dateRange(c) {
  if (!c.start_at) return "";
  const a = new Date(c.start_at), b = new Date(c.end_at || c.start_at);
  const same = a.toDateString() === b.toDateString();
  const f = (d, withYear) => d.toLocaleDateString("en-US", { month: "short", day: "numeric", ...(withYear ? { year: "numeric" } : {}) });
  return same ? f(a, true) : `${f(a, a.getFullYear() !== b.getFullYear())} – ${f(b, true)}`;
}

async function coverMosaic(c) {
  const cover = el("div", { class: "cover single" });
  if (c.cover) cover.append(el("img", { src: c.cover.thumb_url, alt: "", loading: "lazy" }));
  if (c.photo_count >= 3) {
    try {
      const page = await api.photos({ collection_id: c.id, sort: "quality", page_size: 3 });
      if (page.items.length >= 3) { cover.classList.remove("single"); cover.innerHTML = ""; for (const p of page.items) cover.append(el("img", { src: p.thumb_url, alt: "", loading: "lazy" })); }
    } catch {}
  }
  return cover;
}

function collectionCard(c) {
  const card = el("a", { class: "ccard", href: `#/collection/${c.id}` },
    el("div", { class: "cover single" }),
    el("div", { class: "body" }, el("b", {}, c.name), el("span", {}, [dateRange(c), plural(c.photo_count, "photo")].filter(Boolean).join(" · "))));
  coverMosaic(c).then((cv) => card.querySelector(".cover").replaceWith(cv));
  return card;
}

export async function viewCollections(root) {
  root.innerHTML = "";
  const trips = el("div", { class: "cards" });
  const albums = el("div", { class: "cards" });
  root.append(
    el("div", { class: "section" }, el("h2", {}, "Trips & events"), el("p", { class: "sub" }, "Found automatically from when and where your photos were taken. A new trip starts after a long gap or a change of place."), trips),
    el("div", { class: "section" }, el("h2", {}, "Albums"), el("p", { class: "sub" }, "Your own collections. Add photos from any photo view."), albums),
  );
  try {
    const [auto, manual] = await Promise.all([api.collections("auto"), api.collections("manual")]);
    if (!auto.length) trips.append(emptyState("No trips yet", "Trips appear once photos with dates and places are in the library."));
    for (const c of auto) trips.append(collectionCard(c));
    const newBtn = el("button", { class: "newcol", type: "button" }, "+ New album");
    newBtn.onclick = async () => { const name = prompt("Album name"); if (!name) return; const c = await api.createCollection({ name: name.trim() }); toast(`Created ${c.name}`); refreshSidebar(); navigate(`#/collection/${c.id}`); };
    albums.append(newBtn);
    for (const c of manual) albums.append(collectionCard(c));
  } catch (e) { trips.append(emptyState("Could not load collections", e.message)); }
}

export async function viewCollection(root, id) {
  root.innerHTML = "";
  let c;
  try { c = await api.collection(id); } catch (e) { root.append(emptyState("Collection not found", e.message)); return; }
  const head = el("div", { class: "hero", style: "padding-top:22px" },
    el("div", {}, el("h1", {}, c.name), el("p", {}, [c.place && `${c.place}`, dateRange(c), plural(c.photo_count, "photo"), c.kind === "auto" ? "detected automatically" : "your album"].filter(Boolean).join(" · "))),
    el("div", { class: "row" },
      el("a", { class: "btn", href: `#/ask?q=${encodeURIComponent(`Tell me about my ${c.name} photos`)}` }, "Ask about this"),
      c.kind === "manual" && el("button", { class: "btn", type: "button", onclick: async () => { const name = prompt("Rename album", c.name); if (!name) return; await api.updateCollection(c.id, { name: name.trim() }); toast("Renamed"); refreshSidebar(); viewCollection(root, id); } }, "Rename"),
      c.kind === "manual" && el("button", { class: "btn danger", type: "button", onclick: async () => { if (!confirm(`Delete album “${c.name}”? Photos stay in the library.`)) return; await api.deleteCollection(c.id); toast("Album deleted"); refreshSidebar(); navigate("#/collections"); } }, "Delete"),
    ));
  root.append(head);
  root.append(photoGrid({ fetchPage: (page) => api.photos({ collection_id: id, sort: "oldest", page, page_size: 80 }), grouped: c.kind === "manual",
    onEmpty: () => emptyState("This album is empty", "Open any photo and add it here.") }));
}
