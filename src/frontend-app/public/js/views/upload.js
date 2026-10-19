// Upload: files go to the library inbox; the processor picks them up within seconds.
import { api } from "../api.js";
import { $, el, esc, toast, plural } from "../ui.js";
import { refreshSidebar, navigate } from "../state.js";

let queueBox = null;
let watcher = null;

export async function uploadFiles(files) {
  const list = [...files].filter((f) => f.type.startsWith("image/") || /\.(heic|heif)$/i.test(f.name)).slice(0, 50);
  if (!list.length) { toast("No image files found"); return; }
  if (!location.hash.startsWith("#/upload")) navigate("#/upload");
  await new Promise((r) => setTimeout(r, 50));
  const items = list.map((f) => { const it = el("div", { class: "qitem" }, el("span", {}, f.name), el("span", { class: "st" }, "uploading…")); queueBox?.prepend(it); return it; });
  try {
    const res = await api.upload(list, (frac) => items.forEach((it) => ($(".st", it).textContent = `uploading ${Math.round(frac * 100)}%`)));
    items.forEach((it) => ($(".st", it).textContent = "queued · understanding…"));
    toast(`${plural(res.queued.length, "photo")} uploaded`);
    watchIngest(items);
  } catch (e) { items.forEach((it) => ($(".st", it).textContent = "failed: " + e.message)); }
}

function watchIngest(items) {
  clearInterval(watcher);
  watcher = setInterval(async () => {
    try {
      const st = await api.ingestStatus();
      $("#pendingPill").hidden = st.pending === 0;
      if (st.pending === 0) {
        clearInterval(watcher);
        items.forEach((it) => { const s = $(".st", it); s.textContent = "ready to search ✓"; s.classList.add("done"); });
        toast("New photos are ready to search");
        refreshSidebar();
      } else { $("#pendingPill span", document).textContent = `Understanding ${st.pending} new photo${st.pending === 1 ? "" : "s"}…`; }
    } catch {}
  }, 3000);
}

export function viewUpload(root) {
  root.innerHTML = "";
  queueBox = el("div", { class: "queue" });
  const zone = el("div", { class: "dropzone", role: "button", tabindex: "0" }, el("b", {}, "Drop photos here"), "or click to choose files. JPEG, PNG, HEIC. They are saved to your library, read for date, place and camera, and understood by CLIP within seconds.");
  zone.onclick = () => $("#fileInput").click();
  zone.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("#fileInput").click(); } };
  zone.ondragover = (e) => { e.preventDefault(); zone.classList.add("over"); };
  zone.ondragleave = () => zone.classList.remove("over");
  zone.ondrop = (e) => { e.preventDefault(); zone.classList.remove("over"); uploadFiles(e.dataTransfer.files); };
  root.append(el("div", { class: "section" }, el("h2", {}, "Upload"), el("p", { class: "sub" }, "Bulk uploads become a queue of GPU jobs: each photo is processed once, then search is a single lookup.")), zone, queueBox);
  api.ingestStatus().then((st) => { if (st.pending) { queueBox.append(el("div", { class: "qitem" }, el("span", {}, `${plural(st.pending, "photo")} still being understood`), el("span", { class: "st" }, "in progress"))); watchIngest([]); } }).catch(() => {});
}
