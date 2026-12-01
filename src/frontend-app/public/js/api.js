// Thin client for the Glimpse API (same origin; nginx proxies /api to the API service).
const BASE = "/api/v1";

async function request(method, path, body, isForm = false, prefix = BASE) {
  const opts = { method, headers: {} };
  if (body !== undefined) {
    if (isForm) opts.body = body;
    else { opts.headers["content-type"] = "application/json"; opts.body = JSON.stringify(body); }
  }
  const res = await fetch(prefix + path, opts);
  if (!res.ok) {
    let detail = res.statusText;
    try { const j = await res.json(); detail = j.detail || JSON.stringify(j); } catch {}
    throw new Error(`${res.status}: ${detail}`);
  }
  if (res.status === 204) return null;
  return res.json();
}

// Readable text for an error body: FastAPI's 422 `detail` is a list of {loc, msg}.
function errorDetail(j, fallback) {
  if (Array.isArray(j?.detail)) return j.detail.map((d) => `${(d.loc || []).filter((x) => x !== "body").join(".")}: ${d.msg}`).join("; ");
  return j?.detail || (j ? JSON.stringify(j) : fallback);
}

// The demo routes go to the search service through nginx, which tags every
// request with an X-Request-ID. Keep it so the UI can show it next to results,
// votes and errors, and it can be looked up in the logs.
async function demoRequest(method, path, body) {
  const opts = { method, headers: {} };
  if (body !== undefined) { opts.headers["content-type"] = "application/json"; opts.body = JSON.stringify(body); }
  const res = await fetch(path, opts);
  const requestId = res.headers?.get?.("x-request-id") || "";
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = errorDetail(await res.json(), detail); } catch {}
    const error = new Error(`${res.status}: ${detail}`);
    error.status = res.status;
    error.requestId = requestId;
    throw error;
  }
  const data = await res.json();
  if (requestId && data && typeof data === "object" && !data.request_id) data.request_id = requestId;
  return data;
}

const qs = (params = {}) => {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== null && v !== "" && v !== false) p.set(k, v);
  const s = p.toString();
  return s ? "?" + s : "";
};

export const api = {
  library: () => request("GET", "/library"),
  overview: () => request("GET", "/library/overview"),
  ingestStatus: () => request("GET", "/ingest/status"),
  photos: (params) => request("GET", "/photos" + qs(params)),
  photo: (id) => request("GET", `/photos/${id}`),
  similar: (id, k = 12) => request("GET", `/photos/${id}/similar?k=${k}`),
  deletePhoto: (id) => request("DELETE", `/photos/${id}`),
  restorePhoto: (id) => request("POST", `/photos/${id}/restore`),
  search: (body) => request("POST", "/search", body),
  // The indexed demo has its own proxy route, outside the personal-library API.
  demoSearch: (query) => demoRequest("POST", "/api/demo/search", { query, k: 10 }),
  // A useful / not-useful vote on one demo result: { request_id, query, image_id, image_url, source, rank, vote }.
  demoFeedback: (vote) => demoRequest("POST", "/api/demo/feedback", vote),
  demoFeedbackList: (limit = 20) => demoRequest("GET", "/api/demo/feedback" + qs({ limit })),
  query: (body) => request("POST", "/query", body),
  chat: (body) => request("POST", "/chat", body),
  stats: (by, params = {}) => request("GET", "/stats" + qs({ by, ...params })),
  duplicates: (unresolved = false) => request("GET", "/duplicates" + qs({ unresolved })),
  resolve: (gid, body) => request("POST", `/duplicates/${gid}/resolve`, body),
  collections: (kind) => request("GET", "/collections" + qs({ kind })),
  collection: (id) => request("GET", `/collections/${id}`),
  createCollection: (body) => request("POST", "/collections", body),
  updateCollection: (id, body) => request("PATCH", `/collections/${id}`, body),
  deleteCollection: (id) => request("DELETE", `/collections/${id}`),
  addToCollection: (id, photo_ids) => request("POST", `/collections/${id}/photos`, { photo_ids }),
  removeFromCollection: (id, pid) => request("DELETE", `/collections/${id}/photos/${pid}`),
  favorite: (id, on) => request(on ? "PUT" : "DELETE", `/favorites/${id}`),
  upload(files, onProgress) {
    return new Promise((resolve, reject) => {
      const fd = new FormData();
      for (const f of files) fd.append("files", f, f.name);
      const xhr = new XMLHttpRequest();
      xhr.open("POST", BASE + "/photos/upload");
      xhr.upload.onprogress = (e) => { if (e.lengthComputable && onProgress) onProgress(e.loaded / e.total); };
      xhr.onload = () => (xhr.status < 300 ? resolve(JSON.parse(xhr.responseText)) : reject(new Error(xhr.statusText)));
      xhr.onerror = () => reject(new Error("upload failed"));
      xhr.send(fd);
    });
  },
};
