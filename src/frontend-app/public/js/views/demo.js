// The SigLIP index returns flat records, independent of personal-library photo IDs.
import { api } from "../api.js";
import { el, emptyState, plural } from "../ui.js";
import { searchCard } from "./library.js";

function demoCard(result) {
  const caption = result.caption?.trim() || "No reference caption available.";
  const image = el("img", { src: result.image_url, alt: result.caption?.trim() || `Demo photo ranked ${result.rank}`, loading: "lazy" });
  const media = el("div", { class: "demo-image" }, image);
  image.addEventListener("error", () => {
    media.replaceChildren(el("span", { class: "demo-image-error" }, "Image unavailable"));
  }, { once: true });
  return el("article", { class: "card demo-card", dataset: { imageId: result.image_id, source: result.source }, "aria-label": `Result ${result.rank}` },
    media,
    el("div", { class: "demo-meta" },
      el("div", { class: "row" }, el("b", {}, `#${result.rank}`), el("span", { class: "tag" }, `Similarity ${result.score.toFixed(5)}`)),
      el("p", { class: "note" }, `Source: ${result.source}`),
      el("h3", {}, "Reference caption"),
      el("p", { class: "demo-caption" }, caption)));
}

export async function viewDemoSearch(root, query) {
  root.replaceChildren(searchCard(query, "demo"));
  const status = el("p", { class: "count", role: "status", "aria-live": "polite" }, "Searching the indexed demo collection…");
  const grid = el("div", { class: "grid demo-grid", "aria-busy": "true" },
    ...Array.from({ length: 3 }, () => el("div", { class: "skeleton", "aria-hidden": "true" })));
  root.append(
    el("div", { class: "toolbar" }, el("h2", {}, "Indexed demo collection")),
    el("p", { class: "demo-explanation" }, "SigLIP ranks photos by similarity to your query. Higher scores mean a closer match, not a confidence percentage."),
    el("p", { class: "demo-query" }, "Results for ", el("q", {}, query)),
    status, grid);
  try {
    const response = await api.demoSearch(query);
    status.textContent = `${plural(response.results.length, "result")} · ${response.photos_searched.toLocaleString()} photos in collection · ${response.took.total_ms} ms service time`;
    grid.replaceChildren(...response.results.map(demoCard));
    if (!response.results.length) grid.append(emptyState("No matching photos", "Try another description in the indexed demo collection."));
    grid.after(el("p", { class: "note" }, `Model: ${response.model} · Index: ${response.index}`));
  } catch (error) {
    status.textContent = "Demo search failed.";
    grid.replaceChildren(el("div", { role: "alert" }, emptyState("Could not search the demo collection", `${error.message}. Try searching again.`)));
  } finally {
    grid.setAttribute("aria-busy", "false");
  }
}
