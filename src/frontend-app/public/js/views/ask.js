// Ask Glimpse: a conversation grounded in the library (tool calls + thumbnails).
import { api } from "../api.js";
import { $, el, esc, markdown, store, toast } from "../ui.js";
import { state } from "../state.js";
import { openViewer } from "./viewer.js";

const SUGGEST = ["What did I do on my Japan trip?", "How many photos of dogs do I have?", "Which city have I photographed the most?",
  "Find my best sunset photo", "When was the last time I went skiing?", "Show me the Iceland road trip highlights", "What do I usually photograph at home?"];

export async function viewAsk(root, initialQ = "") {
  root.innerHTML = "";
  let session = store.get("session", null);
  const msgs = el("div", { class: "msgs" });
  const ta = el("textarea", { placeholder: "Ask about your photos… (Enter to send, Shift+Enter for a new line)", rows: 1, "aria-label": "Message" });
  const send = el("button", { class: "btn accent", type: "button" }, "Send");
  const chat = el("div", { class: "chat" }, msgs, el("div", { class: "composer" }, ta, send));
  const side = el("div", { class: "suggest" }, el("h3", {}, "Try asking"), ...SUGGEST.map((q) => el("button", { type: "button", onclick: () => ask(q) }, q)),
    el("button", { type: "button", style: "margin-top:6px", onclick: () => { session = null; store.set("session", null); msgs.innerHTML = ""; hello(); } }, "Start a new conversation"));
  root.append(el("div", { class: "section" }, el("h2", {}, "Ask Glimpse"), el("p", { class: "sub" }, `Answers come from your library: the assistant searches and counts with the same tools the app uses, looks at the photos it finds, and cites them. Model: ${esc((state.summary?.llm || "").split("/").pop() || "none")}.`)),
    el("div", { class: "ask" }, chat, side));

  const addUser = (text) => { msgs.append(el("div", { class: "msg user" }, text)); msgs.scrollTop = msgs.scrollHeight; };
  const addBot = (res) => {
    const m = el("div", { class: "msg bot", html: markdown(res.answer) });
    if (res.photos?.length) m.append(el("div", { class: "cited" }, ...res.photos.map((p) => el("button", { type: "button", title: `${p.place || ""} ${p.taken_at ? p.taken_at.slice(0, 10) : ""}`, onclick: () => openViewer(p.id, res.photos.map((x) => x.id)) }, el("img", { src: p.thumb_url, alt: "" })))));
    if (res.tool_calls?.length) m.append(el("details", {}, el("summary", {}, `How I found this · ${res.tool_calls.length} lookup${res.tool_calls.length === 1 ? "" : "s"} · ${(res.took_ms / 1000).toFixed(1)} s`),
      el("ul", {}, ...res.tool_calls.map((t) => el("li", {}, el("code", {}, t.name + "(" + Object.entries(t.args).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(", ") + ")"), " → " + t.result_summary)))));
    msgs.append(m); msgs.scrollTop = msgs.scrollHeight;
  };
  const hello = () => msgs.append(el("div", { class: "msg bot" }, el("p", {}, "Hi! Ask me anything about your photos: where you went, what you shot, how many, or help finding one picture.")));

  async function ask(q) {
    q = q.trim(); if (!q) return;
    ta.value = ""; ta.style.height = "";
    addUser(q);
    const typing = el("div", { class: "msg bot" }, el("span", { class: "typing" }, el("i"), el("i"), el("i")));
    msgs.append(typing); msgs.scrollTop = msgs.scrollHeight;
    send.disabled = true;
    try {
      const res = await api.chat({ message: q, session_id: session || undefined });
      session = res.session_id; store.set("session", session);
      typing.remove(); addBot(res);
    } catch (e) { typing.remove(); msgs.append(el("div", { class: "msg bot" }, el("p", {}, "Sorry, something went wrong: " + e.message))); }
    finally { send.disabled = false; ta.focus(); }
  }
  send.onclick = () => ask(ta.value);
  ta.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(ta.value); } });
  ta.addEventListener("input", () => { ta.style.height = "auto"; ta.style.height = Math.min(140, ta.scrollHeight) + "px"; });

  hello();
  if (initialQ) ask(initialQ); else ta.focus();
}
