// Run with Node 20+: node --test tests/frontend-client.test.mjs
import assert from "node:assert/strict";
import { randomUUID } from "node:crypto";
import { copyFile, mkdir, unlink } from "node:fs/promises";
import test from "node:test";

// Give the unchanged browser module a .mjs extension for Node, without adding
// a package.json or a build step to the app. Remove the ignored copy afterward.
await mkdir(new URL("../tmp/", import.meta.url), { recursive: true });
const moduleCopy = new URL(`../tmp/frontend-api-${randomUUID()}.mjs`, import.meta.url);
await copyFile(new URL("../src/frontend-app/public/js/api.js", import.meta.url), moduleCopy);
let api;
try {
  ({ api } = await import(moduleCopy.href));
} finally {
  await unlink(moduleCopy);
}
export let checksPassed = 0;

await test("demo search bypasses /api/v1 and always requests ten results", async (t) => {
  t.mock.method(globalThis, "fetch", async (url, options) => {
    assert.equal(url, "/api/demo/search");
    assert.equal(options.method, "POST");
    assert.equal(options.headers["content-type"], "application/json");
    assert.deepEqual(JSON.parse(options.body), { query: "books & CEOs", k: 10 });
    return { ok: true, status: 200, json: async () => ({ results: [] }) };
  });
  assert.deepEqual(await api.demoSearch("books & CEOs"), { results: [] });
  checksPassed += 1;
});

await test("personal-library search retains its endpoint and supplied payload", async (t) => {
  t.mock.method(globalThis, "fetch", async (url, options) => {
    assert.equal(url, "/api/v1/search");
    assert.equal(options.method, "POST");
    assert.deepEqual(JSON.parse(options.body), { query: "a dog", k: 60 });
    return { ok: true, status: 200, json: async () => ({ results: [] }) };
  });
  await api.search({ query: "a dog", k: 60 });
  checksPassed += 1;
});

await test("HTTP failures reject instead of returning saved results", async (t) => {
  t.mock.method(globalThis, "fetch", async () => ({
    ok: false, status: 503, statusText: "Unavailable",
    json: async () => ({ detail: "Service unavailable" }),
  }));
  await assert.rejects(api.demoSearch("books"), /503: Service unavailable/);
  checksPassed += 1;
});

await test("network failures reject instead of returning saved results", async (t) => {
  t.mock.method(globalThis, "fetch", async () => { throw new Error("Network failure"); });
  await assert.rejects(api.demoSearch("books"), /Network failure/);
  checksPassed += 1;
});

// ---- MS4: request ids and result feedback (search service through nginx) ----
const headers = (map) => ({ get: (name) => map[name.toLowerCase()] ?? null });

await test("demo search keeps the X-Request-ID that nginx returns", async (t) => {
  t.mock.method(globalThis, "fetch", async () => ({
    ok: true, status: 200, headers: headers({ "x-request-id": "demo-123" }), json: async () => ({ results: [] }),
  }));
  assert.deepEqual(await api.demoSearch("books"), { results: [], request_id: "demo-123" });
  checksPassed += 1;
});

await test("failed demo requests carry the request id and readable 422 details", async (t) => {
  t.mock.method(globalThis, "fetch", async () => ({
    ok: false, status: 422, statusText: "Unprocessable Entity", headers: headers({ "x-request-id": "bad-k-1" }),
    json: async () => ({ detail: [{ loc: ["body", "k"], msg: "Input should be greater than or equal to 1" }] }),
  }));
  const error = await api.demoSearch("books").catch((e) => e);
  assert.equal(error.message, "422: k: Input should be greater than or equal to 1");
  assert.equal(error.requestId, "bad-k-1");
  assert.equal(error.status, 422);
  checksPassed += 1;
});

await test("a vote is posted to the demo feedback route with its search's request id", async (t) => {
  const vote = { request_id: "demo-123", query: "books", image_id: "42", image_url: "https://x/42.jpg", source: "textcaps_val", rank: 1, vote: "up" };
  t.mock.method(globalThis, "fetch", async (url, options) => {
    assert.equal(url, "/api/demo/feedback");
    assert.equal(options.method, "POST");
    assert.equal(options.headers["content-type"], "application/json");
    assert.deepEqual(JSON.parse(options.body), vote);
    return { ok: true, status: 201, headers: headers({ "x-request-id": "vote-1" }), json: async () => ({ id: 7, ...vote }) };
  });
  const saved = await api.demoFeedback(vote);
  assert.equal(saved.id, 7);
  assert.equal(saved.request_id, "demo-123"); // the search's id, not the vote request's
  checksPassed += 1;
});

await test("feedback is read back newest first through the demo route", async (t) => {
  t.mock.method(globalThis, "fetch", async (url, options) => {
    assert.equal(url, "/api/demo/feedback?limit=5");
    assert.equal(options.method, "GET");
    assert.equal(options.body, undefined);
    return { ok: true, status: 200, json: async () => ({ count: 0, totals: { up: 0, down: 0 }, items: [] }) };
  });
  assert.equal((await api.demoFeedbackList(5)).count, 0);
  checksPassed += 1;
});
