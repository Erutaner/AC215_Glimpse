// Shared app state and sidebar refresh (kept tiny on purpose).
import { api } from "./api.js";
import { $, el, esc, ICONS, compact } from "./ui.js";

export const state = {
  summary: null,
  matched: new Set(),       // tags matched by the current search, for highlighting in the viewer
  route: "",
};

export function navigate(hash) { location.hash = hash; }

const navItem = (href, label, icon, n) => el("a", { href, html: `${icon}<span class="nav-lbl">${esc(label)}</span>${n != null ? `<span class="n">${n}</span>` : ""}` });

export async function refreshSidebar() {
  try { state.summary = await api.library(); } catch (e) { $("#sideStatus").innerHTML = `<b>API offline</b>${esc(e.message)}`; return; }
  const s = state.summary;
  const main = $("#navMain");
  main.innerHTML = "";
  main.append(
    navItem("#/", "All photos", ICONS.grid, s.total_photos),
    navItem("#/favorites", "Favorites", ICONS.heart, s.favorites),
    navItem("#/screenshots", "Screenshots", ICONS.shot, s.screenshots),
    navItem("#/duplicates", "Duplicates", ICONS.copy, s.dup_groups_unresolved),
    navItem("#/insights", "Insights", ICONS.chart),
    navItem("#/ask", "Ask Glimpse", ICONS.chat),
    navItem("#/upload", "Upload", ICONS.up),
    navItem("#/how", "How it works", ICONS.how),
  );
  const [auto, manual] = await Promise.all([api.collections("auto"), api.collections("manual")]);
  const trips = $("#navTrips");
  trips.innerHTML = "";
  trips.append(navItem("#/collections", "All trips & events", ICONS.trips, s.auto_collections));
  for (const c of auto.slice(0, 7)) trips.append(navItem(`#/collection/${c.id}`, c.name, '<span class="dot" style="background:var(--accent)"></span>', c.photo_count));
  const albums = $("#navAlbums");
  albums.innerHTML = "";
  for (const c of manual) albums.append(navItem(`#/collection/${c.id}`, c.name, ICONS.album, c.photo_count));
  albums.append(el("a", { href: "#/collections", html: `${ICONS.album}<span class="nav-lbl">${manual.length ? "Manage albums" : "Create an album"}</span>` }));
  $("#sideStatus").innerHTML = `<b>${compact(s.total_photos)} photos · ${s.auto_collections} trips</b>${esc(s.embed_model || "")} · ${esc((s.llm || "").split("/").pop())}`;
  markActive();
  const pill = $("#pendingPill");
  if (s.pending_ingest > 0) { pill.hidden = false; $("span", pill).textContent = `Understanding ${s.pending_ingest} new photo${s.pending_ingest === 1 ? "" : "s"}…`; }
  else pill.hidden = true;
  return s;
}

export function markActive() {
  const h = location.hash || "#/";
  for (const a of document.querySelectorAll(".nav a")) {
    const href = a.getAttribute("href");
    const on = href === "#/" ? (h === "#/" || h.startsWith("#/search") || h.startsWith("#/similar")) : h === href || (href.startsWith("#/collection/") && h === href);
    if (on) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  }
}
