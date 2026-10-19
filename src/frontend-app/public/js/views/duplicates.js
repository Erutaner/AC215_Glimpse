// Near-duplicate cleanup: review groups, keep the best, remove the rest (soft delete).
import { api } from "../api.js";
import { $, el, esc, fmtDate, fmtTime, toast, emptyState, plural } from "../ui.js";
import { refreshSidebar } from "../state.js";
import { openViewer } from "./viewer.js";

const WHY = { phash: "same picture", clip: "looks the same", burst: "taken seconds apart" };

function groupCard(g, onResolved) {
  const decisions = new Map(g.photos.map((p) => [p.id, p.id === g.best_photo_id || !g.best_photo_id ? "keep" : "keep"]));
  const why = (g.method || "").split("+").filter(Boolean).map((m) => WHY[m] || m).join(", ");
  const card = el("div", { class: "dgroup" });
  const photosBox = el("div", { class: "dphotos" });

  const draw = () => {
    photosBox.innerHTML = "";
    for (const p of g.photos) {
      const d = decisions.get(p.id);
      const box = el("div", { class: "dphoto" + (p.id === g.best_photo_id ? " best" : "") + (d === "delete" ? " drop" : "") },
        el("img", { src: p.thumb_url, alt: "", onclick: () => openViewer(p.id, g.photos.map((x) => x.id)) }),
        p.id === g.best_photo_id && el("span", { class: "best-tag" }, "Best shot"),
        el("div", { class: "df" },
          el("div", {}, `${fmtDate(p.taken_at)} · ${fmtTime(p.taken_at)}`),
          el("div", { class: "qual" }, el("div", { class: "meter" }, el("i", { style: `width:${Math.round((p.quality || 0) * 100)}%` })), el("span", { class: "mono" }, (p.quality ?? 0).toFixed(2))),
          el("div", { class: "keep" },
            el("button", { type: "button", "aria-pressed": String(d === "keep"), onclick: () => { decisions.set(p.id, "keep"); draw(); } }, "Keep"),
            el("button", { type: "button", class: "del", "aria-pressed": String(d === "delete"), onclick: () => { decisions.set(p.id, "delete"); draw(); } }, "Remove")),
        ));
      photosBox.append(box);
    }
    const nDel = [...decisions.values()].filter((v) => v === "delete").length;
    apply.textContent = nDel ? `Remove ${nDel} and keep ${g.photos.length - nDel}` : "Keep all";
    apply.disabled = false;
  };

  const keepBest = el("button", { class: "btn small", type: "button", onclick: () => { for (const p of g.photos) decisions.set(p.id, p.id === g.best_photo_id ? "keep" : "delete"); draw(); } }, "Keep best only");
  const apply = el("button", { class: "btn small primary", type: "button" }, "Keep all");
  apply.onclick = async () => {
    const del = [...decisions].filter(([, v]) => v === "delete").map(([k]) => k);
    const keep = [...decisions].filter(([, v]) => v === "keep").map(([k]) => k);
    apply.disabled = true;
    try {
      await api.resolve(g.id, { keep, delete: del });
      toast(del.length ? `Removed ${del.length} duplicate${del.length === 1 ? "" : "s"}` : "Group kept");
      card.style.transition = "opacity .25s"; card.style.opacity = "0";
      setTimeout(() => { card.remove(); onResolved(); }, 250);
      refreshSidebar();
    } catch (e) { toast("Could not resolve: " + e.message); apply.disabled = false; }
  };
  card.append(
    el("div", { class: "dh" }, el("b", {}, `${g.photos.length} near-identical photos`), el("span", { class: "why" }, why ? `Linked because they are ${why}.` : ""),
      el("div", { class: "actions" }, keepBest, apply)),
    photosBox,
  );
  draw();
  return card;
}

export async function viewDuplicates(root) {
  root.innerHTML = "";
  const list = el("div", {});
  const sub = el("p", { class: "sub" }, "Loading…");
  root.append(el("div", { class: "section" }, el("h2", {}, "Duplicates"), sub, list),
    el("p", { class: "note" }, "Removed photos go to the ", el("a", { href: "#/trash" }, "trash"), " and can be restored at any time."));
  try {
    const groups = await api.duplicates(true);
    const all = await api.duplicates(false);
    const update = () => {
      const left = list.querySelectorAll(".dgroup").length;
      sub.textContent = left ? `${plural(left, "group")} to review · found with perceptual hashes, CLIP similarity and timing. The best shot is picked by sharpness, exposure and an aesthetic score.`
        : `All ${all.length} groups reviewed. Nice and tidy.`;
    };
    if (!groups.length) list.append(emptyState("No duplicates to review", `${all.length} groups were found and all are resolved.`));
    for (const g of groups) list.append(groupCard(g, update));
    update();
  } catch (e) { list.append(emptyState("Could not load duplicates", e.message)); }
}
