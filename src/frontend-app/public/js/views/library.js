// Library home + search results + similar + favorites/screenshots/trash/collection grids.
import { api } from "../api.js";
import { $, el, esc, photoCard, setFavoriteUI, toast, monthKey, monthLabel, emptyState, plural, ICONS, compact, store } from "../ui.js";
import { state, navigate, refreshSidebar } from "../state.js";
import { openViewer } from "./viewer.js";

const SUGGESTIONS = ["a dog on a beach", "snowy mountains", "sushi dinner", "a city street at night", "the Iceland road trip",
  "sunset over the ocean", "cherry blossoms in Japan", "coffee and pastries", "photos from last summer", "northern lights"];

const prefs = { sort: store.get("sort", "newest"), compact: store.get("compact", false), scores: true };

function heroStats(s) {
  if (!s) return null;
  const years = s.first_photo && s.last_photo ? `${new Date(s.first_photo).getFullYear()}–${new Date(s.last_photo).getFullYear()}` : "";
  return el("div", { class: "stats" },
    el("div", {}, el("b", {}, compact(s.total_photos)), "photos"),
    el("div", {}, el("b", {}, s.countries.filter((c) => c.label !== "Unknown").length), "countries"),
    el("div", {}, el("b", {}, s.auto_collections), "trips & events"),
    years && el("div", {}, el("b", {}, years), "years"),
  );
}

export function searchCard(initial = "", collection = "personal") {
  const collectionSelect = el("select", { id: "searchCollection", class: "sel", "aria-label": "Search collection" },
    el("option", { value: "personal", selected: collection !== "demo" }, "Personal library"),
    el("option", { value: "demo", selected: collection === "demo" }, "Indexed demo collection"));
  const input = el("input", { id: "q", type: "search", placeholder: "Describe a memory. We’ll find it.", autocomplete: "off", "aria-label": "Describe the photo you’re looking for", value: initial });
  const updateInput = () => {
    const demo = collectionSelect.value === "demo";
    input.placeholder = demo ? "Describe a photo in the demo collection…" : "Describe a memory. We’ll find it.";
    if (demo) input.maxLength = 500; else input.removeAttribute("maxlength");
  };
  collectionSelect.onchange = updateInput;
  updateInput();
  const submit = (query) => {
    const hash = `#/search?q=${encodeURIComponent(query)}` + (collectionSelect.value === "demo" ? "&collection=demo" : "");
    // A second submission of the same query should retry, even without a URL change.
    if (location.hash === hash) window.dispatchEvent(new HashChangeEvent("hashchange"));
    else navigate(hash);
  };
  const form = el("form", { class: "sf", role: "search" }, el("span", { html: ICONS.spark }), input, el("button", { type: "submit" }, "Search"));
  form.onsubmit = (e) => { e.preventDefault(); const q = input.value.trim(); if (q) submit(q); };
  const chips = el("div", { class: "chips" }, el("span", {}, "Try:"), ...SUGGESTIONS.map((s) => el("button", { class: "chip" + (s === initial ? " on" : ""), type: "button", onclick: () => submit(s) }, s)));
  return el("div", { class: "searchcard" }, el("label", { class: "search-collection", for: "searchCollection" }, "Search in", collectionSelect), form, chips);
}

/** Generic grid with month grouping and infinite scroll. */
export function photoGrid({ fetchPage, grouped = true, scores = false, onEmpty }) {
  const grid = el("div", { class: "grid" + (prefs.compact ? " compact" : "") });
  const more = el("div", { class: "more" });
  const wrap = el("div", {}, grid, more);
  let page = 1, total = 0, loading = false, done = false, ids = [], lastMonth = null;
  const sentinel = el("div", { style: "height:1px" });
  more.append(sentinel);

  const onFav = async (photo, card) => {
    const on = !photo.favorite; photo.favorite = on;
    setFavoriteUI(card, on);
    try { await api.favorite(photo.id, on); toast(on ? "Saved to Favorites" : "Removed from Favorites"); refreshSidebar(); }
    catch (e) { photo.favorite = !on; setFavoriteUI(card, !on); toast("Could not update favorite"); }
  };
  const onOpen = (photo) => openViewer(photo.id, ids);

  async function load() {
    if (loading || done) return;
    loading = true;
    const skeletons = Array.from({ length: 8 }, () => el("div", { class: "skeleton" }));
    if (page === 1) grid.append(...skeletons);
    try {
      const res = await fetchPage(page);
      skeletons.forEach((s) => s.remove());
      total = res.total ?? res.items.length;
      if (page === 1 && !res.items.length) { grid.append(onEmpty ? onEmpty() : emptyState("Nothing here yet", "Try another search or upload some photos.")); done = true; return; }
      for (const item of res.items) {
        const photo = item.photo || item;
        ids.push(photo.id);
        if (grouped) {
          const mk = monthKey(photo.taken_at);
          if (mk !== lastMonth) { lastMonth = mk; grid.append(el("div", { class: "month", style: "grid-column:1/-1" }, el("h3", {}, monthLabel(mk)))); }
        }
        grid.append(photoCard(photo, { score: scores && item.score != null ? item.score : undefined, matched: item.matched_tags || [], onOpen, onFav }));
      }
      page += 1;
      if (ids.length >= total || !res.items.length || res.page_size === undefined) done = true;
      wrap.dispatchEvent(new CustomEvent("loaded", { detail: { shown: ids.length, total } }));
    } catch (e) {
      skeletons.forEach((s) => s.remove());
      grid.append(emptyState("Could not load photos", e.message)); done = true;
    } finally { loading = false; }
  }
  const io = new IntersectionObserver((entries) => { if (entries.some((x) => x.isIntersecting)) load(); }, { rootMargin: "600px" });
  io.observe(sentinel);
  load();
  wrap.setCompact = (on) => grid.classList.toggle("compact", on);
  return wrap;
}

function toolbar(title, count, { onSort, onCompact, filters = null, extra = [] } = {}) {
  const countEl = el("span", { class: "count" }, count || "");
  const sort = el("select", { class: "sel", "aria-label": "Sort" },
    ...[["newest", "Newest first"], ["oldest", "Oldest first"], ["quality", "Best quality first"], ["random", "Shuffle"]].map(([v, l]) => el("option", { value: v, selected: prefs.sort === v }, l)));
  sort.onchange = () => { prefs.sort = sort.value; store.set("sort", prefs.sort); onSort?.(sort.value); };
  const density = el("button", { class: "iconbtn", type: "button", "aria-pressed": String(prefs.compact), "aria-label": "Compact grid", html: ICONS.grid });
  density.onclick = () => { prefs.compact = !prefs.compact; store.set("compact", prefs.compact); density.setAttribute("aria-pressed", String(prefs.compact)); onCompact?.(prefs.compact); };
  const t = el("div", { class: "toolbar" }, el("h2", { html: title }), countEl, el("div", { class: "tools" }, ...(filters ? [filters] : []), ...extra, onSort && sort, density));
  t.setCount = (txt) => (countEl.textContent = txt);
  return t;
}

function filterControls(s, current, onChange) {
  const sel = (name, label, options) => {
    const e = el("select", { class: "sel", "aria-label": label }, el("option", { value: "" }, label), ...options.map(([v, l]) => el("option", { value: v, selected: current[name] === v }, l)));
    e.onchange = () => { current[name] = e.value || undefined; onChange(); };
    return e;
  };
  const years = (s?.years || []).map((r) => [r.key, r.label]).reverse();
  const countries = (s?.countries || []).filter((r) => r.label !== "Unknown").map((r) => [r.key, r.label]);
  const cameras = (s?.cameras || []).filter((r) => r.label !== "Unknown").map((r) => [r.key, r.label]);
  return el("div", { class: "row" }, sel("year", "All years", years), sel("country", "Anywhere", countries), sel("camera", "Any camera", cameras));
}

// ---- views ------------------------------------------------------------------------

export async function viewLibrary(root, { title = "All photos", baseParams = {}, hero = true, crumb = "All photos", emptyText } = {}) {
  const s = state.summary;
  const filters = {};
  root.innerHTML = "";
  if (hero) root.append(
    el("div", { class: "hero" }, el("div", {}, el("h1", {}, "Remember a glimpse. Find the photo."), el("p", {}, "Describe a moment in your own words. Glimpse reads every photo for what is in it, when and where it happened, so you never tag, sort or scroll again.")), heroStats(s)),
    searchCard(),
  );
  const section = el("div", {});
  root.append(section);
  const draw = () => {
    section.innerHTML = "";
    const grid = photoGrid({ fetchPage: (page) => api.photos({ ...baseParams, ...filters, sort: prefs.sort, page, page_size: 60, seed: String(Date.now()).slice(-5) }),
      onEmpty: () => emptyState(emptyText?.[0] || "No photos match", emptyText?.[1] || "Try different filters.") });
    const tb = toolbar(esc(title), "", { onSort: draw, onCompact: (on) => grid.setCompact(on), filters: filterControls(s, filters, draw) });
    grid.addEventListener("loaded", (e) => tb.setCount(`${plural(e.detail.total, "photo")}`));
    section.append(tb, grid);
  };
  draw();
}

export async function viewSearch(root, q) {
  state.matched = new Set();
  root.innerHTML = "";
  root.append(searchCard(q));
  const section = el("div", {});
  root.append(section);
  const tb = toolbar(`Results for <q>${esc(q)}</q>`, "Searching…", { onCompact: (on) => grid?.setCompact(on) });
  const planBox = el("div", { class: "plan" });
  section.append(tb, planBox);
  let grid = null;
  const t0 = performance.now();
  try {
    const res = await api.search({ query: q, k: 60 });
    const ms = Math.round(performance.now() - t0);
    tb.setCount(`${plural(res.results.length, "photo")} · ${ms} ms`);
    for (const r of res.results) for (const t of r.matched_tags) state.matched.add(t);
    const p = res.plan;
    if (p && (p.used_llm || p.rationale)) {
      const f = p.filters || {};
      const parts = [];
      if (p.prompts?.length) parts.push(el("span", {}, "Looking for ", ...p.prompts.map((x) => el("span", { class: "tag" }, x))));
      const fchips = [];
      if (f.date_from || f.date_to) fchips.push(`${f.date_from || "…"} → ${f.date_to || "…"}`);
      for (const k of ["city", "country", "place", "camera"]) if (f[k]) fchips.push(f[k]);
      if (fchips.length) parts.push(el("span", {}, "filtered by ", ...fchips.map((x) => el("span", { class: "tag" }, x))));
      if (p.rationale) parts.push(el("em", {}, p.rationale));
      if (p.used_llm) parts.push(el("span", {}, "· query planned by the language model"));
      planBox.append(...parts);
    } else planBox.remove();
    grid = photoGrid({ fetchPage: async () => ({ items: res.results, total: res.results.length }), grouped: false, scores: true,
      onEmpty: () => emptyState(`Nothing matches “${q}” yet`, "Try fewer words, a more visual description, or one of the suggestions above.") });
    section.append(grid);
    section.append(el("div", { class: "row", style: "margin-top:18px" }, el("a", { class: "btn", href: `#/ask?q=${encodeURIComponent("Tell me about my photos of " + q)}` }, "Ask Glimpse about these →")));
  } catch (e) {
    tb.setCount("");
    section.append(emptyState("Search failed", e.message));
  }
}

export async function viewSimilar(root, id) {
  root.innerHTML = "";
  root.append(searchCard());
  const section = el("div", {});
  root.append(section);
  const tb = toolbar("Similar photos", "", {});
  section.append(tb);
  try {
    const [hits, anchor] = await Promise.all([api.similar(id, 60), api.photo(id)]);
    tb.querySelector("h2").innerHTML = `Similar to <q>${esc(anchor.photo.tags.slice(0, 2).join(" · ") || anchor.photo.filename)}</q>`;
    tb.setCount(plural(hits.length, "photo"));
    section.append(el("div", { class: "strip", style: "margin-bottom:12px" }, el("button", { type: "button", onclick: () => openViewer(id) }, el("img", { src: anchor.photo.thumb_url, alt: "" }))));
    section.append(photoGrid({ fetchPage: async () => ({ items: hits, total: hits.length }), grouped: false, scores: true }));
  } catch (e) { section.append(emptyState("Could not load", e.message)); }
}

export function viewFavorites(root) {
  return viewLibrary(root, { title: "Favorites", baseParams: { favorites: true }, hero: false, emptyText: ["No favorites yet", "Tap the heart on any photo to keep it here."] });
}
export function viewScreenshots(root) {
  return viewLibrary(root, { title: "Screenshots", baseParams: { screenshots_only: true }, hero: false, emptyText: ["No screenshots detected", "Screenshots are kept out of search results so your photos stay in front."] });
}
export function viewTrash(root) {
  root.innerHTML = "";
  const section = el("div", {});
  root.append(el("div", { class: "section" }, el("h2", {}, "Trash"), el("p", { class: "sub" }, "Photos removed during duplicate cleanup. Restore anything here from the photo view.")), section);
  const grid = photoGrid({ fetchPage: (page) => api.photos({ deleted: true, page, page_size: 60 }), onEmpty: () => emptyState("Trash is empty", "Removed duplicates will show up here.") });
  section.append(grid);
}
