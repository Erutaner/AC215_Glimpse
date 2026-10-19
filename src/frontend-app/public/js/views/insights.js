// Insights: stat tiles and single-hue charts over the metadata database.
import { api } from "../api.js";
import { el, emptyState, compact } from "../ui.js";
import { state, navigate } from "../state.js";
import { columnChart, barChart, statTile } from "../charts.js";

const MONTH_ABBR = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

export async function viewInsights(root) {
  root.innerHTML = "";
  const s = state.summary;
  root.append(el("div", { class: "section" }, el("h2", {}, "Insights"), el("p", { class: "sub" }, "Everything below is counted from the photos’ own dates, places and cameras, read once at import.")));
  const tiles = el("div", { class: "tiles" });
  const charts = el("div", { class: "charts" });
  root.append(tiles, charts);
  if (!s) { charts.append(emptyState("No data", "The API is not reachable.")); return; }
  const span = s.first_photo && s.last_photo ? `${new Date(s.first_photo).getFullYear()} – ${new Date(s.last_photo).getFullYear()}` : "";
  tiles.append(
    statTile("Photos", compact(s.total_photos), span),
    statTile("Countries", String(s.countries.filter((c) => c.label !== "Unknown").length), "with GPS in the photo"),
    statTile("Trips & events", String(s.auto_collections), "detected from time and place"),
    statTile("Duplicate groups", String(s.dup_groups), `${s.dup_groups_unresolved} to review`),
    statTile("Screenshots", String(s.screenshots), "kept out of search"),
    statTile("Cameras", String(s.cameras.length), s.cameras[0]?.label || ""),
  );
  try {
    const [year, month, country, city, camera, weekday, hour, tag] = await Promise.all([
      api.stats("year"), api.stats("month", { limit: 60 }), api.stats("country", { limit: 10 }), api.stats("city", { limit: 10 }),
      api.stats("camera", { limit: 8 }), api.stats("weekday"), api.stats("hour"), api.stats("tag", { limit: 14 }),
    ]);
    const monthRows = month.rows.map((r) => { const [y, m] = r.key.split("-"); return { ...r, label: `${MONTH_ABBR[+m - 1]} ${y.slice(2)}` }; });
    const hourRows = Array.from({ length: 24 }, (_, h) => ({ label: `${h % 12 || 12}${h < 12 ? "am" : "pm"}`, count: hour.rows.find((r) => +r.key === h)?.count || 0 }));
    charts.append(
      columnChart({ title: "Photos per year", subtitle: "Click a year to browse it", rows: year.rows, onPick: (r) => navigate(`#/?year=${r.key}`) }),
      columnChart({ title: "Photos per month", subtitle: "Trips show up as spikes", rows: monthRows, height: 200 }),
      barChart({ title: "Where", subtitle: "Countries, by photo count", rows: country.rows.filter((r) => r.label !== "Unknown") }),
      barChart({ title: "Places", subtitle: "Top cities and regions", rows: city.rows.filter((r) => r.label !== "Unknown") }),
      columnChart({ title: "Day of the week", subtitle: "When you take photos", rows: weekday.rows.map((r) => ({ ...r, label: r.label.slice(0, 3) })), height: 170 }),
      columnChart({ title: "Time of day", subtitle: "Hour the shutter clicked", rows: hourRows, height: 170 }),
      barChart({ title: "Cameras", subtitle: "From the EXIF make and model", rows: camera.rows }),
      barChart({ title: "What you photograph", subtitle: "Most common concepts (zero-shot CLIP)", rows: tag.rows, onPick: (r) => navigate(`#/search?q=${encodeURIComponent(r.label)}`) }),
    );
  } catch (e) { charts.append(emptyState("Could not load statistics", e.message)); }
}
