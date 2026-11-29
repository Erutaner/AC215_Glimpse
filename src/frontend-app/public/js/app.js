// Router + global behaviours (theme, drag & drop upload, keyboard shortcuts).
import { $, el, esc, store, ICONS, toast } from "./ui.js";
import { state, refreshSidebar, markActive } from "./state.js";
import { viewLibrary, viewSearch, viewSimilar, viewFavorites, viewScreenshots, viewTrash } from "./views/library.js";
import { viewDemoSearch } from "./views/demo.js";
import { viewCollections, viewCollection } from "./views/collections.js";
import { viewDuplicates } from "./views/duplicates.js";
import { viewInsights } from "./views/insights.js";
import { viewAsk } from "./views/ask.js";
import { viewUpload, uploadFiles } from "./views/upload.js";
import { viewHow } from "./views/how.js";
import { initViewer, closeViewer } from "./views/viewer.js";

const view = () => $("#view");
const crumbs = (...parts) => { $("#crumbs").innerHTML = parts.map((p, i) => (i === parts.length - 1 ? `<b>${esc(p)}</b>` : `<span>${esc(p)}</span><span aria-hidden="true">/</span>`)).join(""); };

function parse(hash) {
  const [path, query = ""] = (hash || "#/").slice(1).split("?");
  const params = Object.fromEntries(new URLSearchParams(query));
  const seg = path.split("/").filter(Boolean);
  return { seg, params };
}

async function route() {
  closeViewer();
  const { seg, params } = parse(location.hash);
  const root = view();
  window.scrollTo({ top: 0 });
  markActive();
  $(".side").classList.remove("open");
  const head = seg[0] || "";
  try {
    if (!head) { crumbs("Library", "All photos"); await viewLibrary(root, { baseParams: { year: params.year, country: params.country } }); }
    else if (head === "search") {
      const demo = params.collection === "demo";
      crumbs(demo ? "Indexed demo collection" : "Library", `Results for “${params.q || ""}”`);
      await (demo ? viewDemoSearch : viewSearch)(root, params.q || "");
    }
    else if (head === "similar") { crumbs("Library", "Similar photos"); await viewSimilar(root, seg[1]); }
    else if (head === "favorites") { crumbs("Library", "Favorites"); await viewFavorites(root); }
    else if (head === "screenshots") { crumbs("Library", "Screenshots"); await viewScreenshots(root); }
    else if (head === "trash") { crumbs("Library", "Trash"); viewTrash(root); }
    else if (head === "collections") { crumbs("Collections"); await viewCollections(root); }
    else if (head === "collection") { crumbs("Collections", "…"); await viewCollection(root, seg[1]); const h = $("h1", root); if (h) crumbs("Collections", h.textContent); }
    else if (head === "duplicates") { crumbs("Cleanup", "Duplicates"); await viewDuplicates(root); }
    else if (head === "insights") { crumbs("Insights"); await viewInsights(root); }
    else if (head === "ask") { crumbs("Ask Glimpse"); await viewAsk(root, params.q || ""); }
    else if (head === "upload") { crumbs("Upload"); viewUpload(root); }
    else if (head === "how") { crumbs("How it works"); viewHow(root); }
    else { location.hash = "#/"; }
  } catch (e) {
    root.innerHTML = "";
    root.append(el("div", { class: "empty" }, el("b", {}, "Something went wrong"), e.message));
  }
}

function initTheme() {
  const saved = store.get("theme", null);
  if (saved) document.documentElement.dataset.theme = saved;
  const btn = $("#themeToggle");
  const paint = () => { const dark = (document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")) === "dark"; btn.innerHTML = dark ? ICONS.sun : ICONS.moon; };
  btn.onclick = () => { const dark = (document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")) === "dark"; const next = dark ? "light" : "dark"; document.documentElement.dataset.theme = next; store.set("theme", next); paint(); };
  paint();
}

function initDragDrop() {
  let depth = 0;
  const drop = $("#drop");
  document.addEventListener("dragenter", (e) => { if ([...(e.dataTransfer?.types || [])].includes("Files")) { depth++; drop.hidden = false; } });
  document.addEventListener("dragleave", () => { depth = Math.max(0, depth - 1); if (!depth) drop.hidden = true; });
  document.addEventListener("dragover", (e) => e.preventDefault());
  document.addEventListener("drop", (e) => { e.preventDefault(); depth = 0; drop.hidden = true; if (e.dataTransfer?.files?.length) uploadFiles(e.dataTransfer.files); });
  $("#fileInput").onchange = (e) => { uploadFiles(e.target.files); e.target.value = ""; };
}

function initShortcuts() {
  document.addEventListener("keydown", (e) => {
    if (e.key === "/" && !["INPUT", "TEXTAREA"].includes(document.activeElement.tagName)) { const q = $("#q"); if (q) { e.preventDefault(); q.focus(); q.select(); } }
  });
  $("#menuBtn").onclick = () => $(".side").classList.toggle("open");
  document.addEventListener("click", (e) => { if (e.target.closest(".nav a")) $(".side").classList.remove("open"); });
  document.addEventListener("glimpse:changed", () => { refreshSidebar(); route(); });
}

async function main() {
  initTheme();
  initViewer();
  initDragDrop();
  initShortcuts();
  await refreshSidebar();
  window.addEventListener("hashchange", route);
  await route();
  setInterval(async () => { if (!$("#pendingPill").hidden) refreshSidebar(); }, 6000);
}

main();
