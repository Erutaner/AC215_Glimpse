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
