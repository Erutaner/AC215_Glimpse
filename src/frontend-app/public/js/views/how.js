// How it works: the pipeline, the models, and where the numbers come from.
import { el, esc } from "../ui.js";
import { state } from "../state.js";

export function viewHow(root) {
  const s = state.summary;
  root.innerHTML = "";
  const step = (ms, title, body, hot = false) => el("div", { class: "step" + (hot ? " hot" : "") }, el("em", {}, ms), el("b", {}, title), el("span", {}, body));
  root.append(
    el("div", { class: "section" }, el("h2", {}, "How Glimpse finds a photo"),
      el("p", { class: "sub" }, "Every photo is processed once in the background. After that, a search is a single lookup, so results come back in well under a second."),
      el("div", { class: "pipe" },
        step("1 · upload", "Save", "The original goes to your own cloud bucket; nothing is ever uploaded to a third party."),
        step("2 · read", "Read the details", "Date, place and camera come from the photo’s EXIF. Thumbnails are made without GPS."),
        step("3 · understand", "Embed", "CLIP turns each image into 512 numbers on a GPU, and scores it against 226 everyday concepts.", true),
        step("4 · index", "Index", "Vectors go to ChromaDB; everything you can filter or count goes to Postgres."),
        step("5 · search", "Search", "Your words become numbers too; the closest photos win. Time and place words become filters."),
      )),
    el("div", { class: "section" }, el("h2", {}, "Beyond search"),
      el("div", { class: "pipe" },
        step("duplicates", "Near-duplicate groups", "Perceptual hashes, CLIP similarity and timing link bursts and retakes; sharpness, exposure and an aesthetic score pick the best shot."),
        step("trips", "Trips & events", "Gaps in time and jumps in place split the timeline into events; the bigger ones become collections."),
        step("ask", "The assistant", "A language model with tools: it searches, counts and looks at the photos it finds, then answers with citations."),
        step("agents", "MCP server", "The same tools are exposed over the Model Context Protocol, so any agent can use your library."),
      )),
    el("div", { class: "section" }, el("h2", {}, "Right now"),
      el("dl", { class: "kvl" },
        el("dt", {}, "Embedding model"), el("dd", {}, esc(s?.embed_model || "—")),
        el("dt", {}, "Language model"), el("dd", {}, esc(s?.llm || "—")),
        el("dt", {}, "Photos indexed"), el("dd", {}, String(s?.total_photos ?? "—")),
        el("dt", {}, "Last ingest"), el("dd", {}, s?.last_ingest ? `${s.last_ingest.mode} · ${s.last_ingest.n_new} new, ${s.last_ingest.n_aliases} exact copies skipped · data ${s.last_ingest.data_version ? s.last_ingest.data_version.slice(0, 8) : "unversioned"}` : "—"),
      ),
      el("p", { class: "note" }, "Zero-shot CLIP ViT-B/32 is the baseline. Its published text→image Recall@5 is about 56% on COCO; the evaluation container measures our pipeline against that and against hand-labelled queries on this library.")),
  );
}
