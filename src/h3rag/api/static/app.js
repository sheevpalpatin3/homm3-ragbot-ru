// The page of h3rag: asks /search (the sources come in a second), then /ask (the answer with citations).
// The examples come from /config: the service answers them in advance (configs/api.yaml).
"use strict";

const VERSION_HINTS = {
  "": "Авто — версия из вопроса («в HotA», «in SoD»). Если правила версий различаются, ответ будет для обеих.",
  SoD: "Только правила Shadow of Death: фрагменты, относящиеся лишь к HotA, не используются.",
  HotA: "Только правила Horn of the Abyss: фрагменты, относящиеся лишь к SoD, не используются.",
  any: "Без фильтра версий: в источниках будут правила обеих.",
};
const KEY_CODE = "h3rag.code";
const KEY_HISTORY = "h3rag.history";
const PREVIEW = 360;

const $ = (id) => document.getElementById(id);
const state = { version: "", askId: null, busy: false, quotes: {} };  // quotes: source n -> the phrases found in it

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

function store(key, value) {
  try {
    if (value === undefined) localStorage.removeItem(key);
    else localStorage.setItem(key, JSON.stringify(value));
  } catch (e) { /* private mode: nothing kept */ }
}

function stored(key, fallback) {
  try {
    const raw = localStorage.getItem(key);
    return raw === null ? fallback : JSON.parse(raw);
  } catch (e) { return fallback; }
}

// ---- requests

class ApiError extends Error {
  constructor(status, message) { super(message); this.status = status; }
}

async function api(path, body) {
  const headers = { "Content-Type": "application/json" };
  const code = stored(KEY_CODE, null);
  if (code) headers["X-Access-Code"] = encodeURIComponent(code);  // a header takes no Cyrillic
  let resp;
  try {
    resp = await fetch(path, { method: body ? "POST" : "GET", headers, body: body ? JSON.stringify(body) : undefined });
  } catch (e) {
    throw new ApiError(0, "Сервис не отвечает. Возможно, он сейчас выключен.");
  }
  let data = null;
  try { data = await resp.json(); } catch (e) { /* not JSON */ }
  if (!resp.ok) {
    const detail = data && typeof data.detail === "string" ? data.detail : "Ошибка " + resp.status + ".";
    throw new ApiError(resp.status, detail);
  }
  return data;
}

// ---- rendering

function quotesBySource(quotes) {
  // only the quotes code found in their source: a phrase the model did not copy is not shown as the source's
  const out = {};
  for (const q of quotes || []) {
    if (q.found) (out[q.n] = out[q.n] || []).push(q.text);
  }
  return out;
}

function showTip(anchor, n) {
  const tip = $("quote-tip");
  tip.replaceChildren(el("div", "from", "Источник " + n + " — цитата"));
  for (const text of state.quotes[n]) tip.append(el("p", "", "«" + text + "»"));
  tip.classList.remove("hidden");
  const box = anchor.getBoundingClientRect();
  const width = tip.offsetWidth;
  const left = Math.min(Math.max(8, box.left - 12), window.innerWidth - width - 8);
  const below = box.bottom + 6 + tip.offsetHeight < window.innerHeight;
  tip.style.left = left + "px";
  tip.style.top = (below ? box.bottom + 6 : box.top - tip.offsetHeight - 6) + "px";
}

function hideTip() {
  $("quote-tip").classList.add("hidden");
}

function citeNode(numbers) {
  const sup = el("sup", "cite");
  sup.append("[");
  numbers.forEach((n, i) => {
    if (i) sup.append(", ");
    const a = el("a", "", String(n));
    a.href = "#src-" + n;
    a.addEventListener("click", (e) => { e.preventDefault(); hideTip(); showSource(n); });
    if (state.quotes[n]) {
      a.classList.add("quoted");
      a.setAttribute("aria-describedby", "quote-tip");
      a.addEventListener("mouseenter", () => showTip(a, n));
      a.addEventListener("focus", () => showTip(a, n));
      a.addEventListener("mouseleave", hideTip);
      a.addEventListener("blur", hideTip);
    }
    sup.append(a);
  });
  sup.append("]");
  return sup;
}

function inline(text) {
  // **bold** and [1, 2] citations; everything else stays text
  const frag = document.createDocumentFragment();
  const re = /\*\*(.+?)\*\*|\[(\d+(?:\s*[,;–-]\s*\d+)*)\]/g;
  let last = 0;
  for (const m of text.matchAll(re)) {
    frag.append(text.slice(last, m.index));
    if (m[1] !== undefined) frag.append(el("strong", "", m[1]));
    else frag.append(citeNode(m[2].split(/\s*[,;]\s*/).map((part) => parseInt(part, 10))));
    last = m.index + m[0].length;
  }
  frag.append(text.slice(last));
  return frag;
}

function renderAnswer(text) {
  const box = document.createDocumentFragment();
  let list = null;
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    if (!line) { list = null; continue; }
    const bullet = line.match(/^[-•*]\s+(.*)$/);
    if (bullet) {
      if (!list) { list = el("ul"); box.append(list); }
      const li = el("li");
      li.append(inline(bullet[1]));
      list.append(li);
    } else {
      list = null;
      const p = el("p");
      p.append(inline(line));
      box.append(p);
    }
  }
  return box;
}

function renderSources(sources, cited) {
  const box = $("sources");
  box.replaceChildren();
  for (const s of sources) {
    const card = el("article", "src" + (cited.includes(s.n) ? " cited" : ""));
    card.id = "src-" + s.n;
    const head = el("div", "src-head");
    head.append(el("span", "n", s.n));
    const label = el("span", "src-label");
    if (s.url) {
      const a = el("a", "", s.label);
      a.href = s.url; a.target = "_blank"; a.rel = "noopener";
      label.append(a);
    } else {
      label.textContent = s.label;
    }
    head.append(label);
    for (const v of s.versions) head.append(el("span", "badge " + v, v));
    card.append(head);
    for (const text of state.quotes[s.n] || []) card.append(el("blockquote", "src-quote", "«" + text + "»"));
    const body = s.text.trim();
    const text = el("p", "src-text", body.length > PREVIEW ? body.slice(0, PREVIEW) + "…" : body);
    card.append(text);
    if (body.length > PREVIEW) {
      const more = el("button", "src-more", "показать фрагмент целиком");
      more.type = "button";
      more.addEventListener("click", () => {
        const open = more.dataset.open === "1";
        text.textContent = open ? body.slice(0, PREVIEW) + "…" : body;
        more.textContent = open ? "показать фрагмент целиком" : "свернуть";
        more.dataset.open = open ? "0" : "1";
      });
      card.append(more);
    }
    box.append(card);
  }
  $("sources-title").classList.toggle("hidden", sources.length === 0);
}

function showSource(n) {
  const card = $("src-" + n);
  if (!card) return;
  card.scrollIntoView({ behavior: "smooth", block: "center" });
  card.classList.add("flash");
  setTimeout(() => card.classList.remove("flash"), 1600);
}

function setStatus(text, spinning) {
  const box = $("status");
  box.replaceChildren();
  if (!text) return;
  if (spinning) box.append(el("span", "spinner"));
  box.append(el("span", "", text));
}

function versionName(v) {
  return v ? "версия: " + v : "версия не указана — правила обеих";
}

// ---- history

function remember(question, version) {
  const items = stored(KEY_HISTORY, []).filter((h) => !(h.q === question && h.v === version));
  items.unshift({ q: question, v: version });
  store(KEY_HISTORY, items.slice(0, 8));
  renderHistory();
}

function renderHistory() {
  const items = stored(KEY_HISTORY, []);
  const list = $("history");
  list.replaceChildren();
  for (const h of items) {
    const li = el("li");
    const b = el("button", "", h.q);
    b.type = "button";
    if (h.v) b.append(el("span", "v", h.v === "any" ? "обе версии" : h.v));
    b.addEventListener("click", () => { $("q").value = h.q; setVersion(h.v || ""); run(); });
    li.append(b);
    list.append(li);
  }
  $("history-box").classList.toggle("hidden", items.length === 0);
}

// ---- version switch

function setVersion(v) {
  state.version = v;
  for (const b of $("version").querySelectorAll("button")) {
    const on = b.dataset.v === v;
    b.classList.toggle("on", on);
    b.setAttribute("aria-checked", on ? "true" : "false");
  }
  $("version-hint").textContent = VERSION_HINTS[v];
}

// ---- access code

function showGate(error) {
  $("gate").classList.remove("hidden");
  $("gate-error").classList.toggle("hidden", !error);
  $("gate-code").focus();
}

// ---- asking

async function run() {
  const question = $("q").value.trim();
  if (!question || state.busy) return;
  state.busy = true;
  state.askId = null;
  state.quotes = {};
  hideTip();
  $("ask-btn").disabled = true;
  $("result").classList.remove("hidden");
  $("answer").replaceChildren();
  $("answer").className = "answer";
  $("meta").replaceChildren();
  $("rate").classList.add("hidden");
  $("rate-thanks").classList.add("hidden");
  for (const b of $("rate").querySelectorAll("button")) b.classList.remove("on");
  $("sources").replaceChildren();
  $("sources-title").classList.add("hidden");
  setStatus("Ищу источники…", true);
  $("result").scrollIntoView({ behavior: "smooth", block: "start" });
  const body = { question, version: state.version || null };
  remember(question, state.version);
  try {
    const found = await api("/search", body);
    renderSources(found.sources, []);
    setStatus("Источники найдены. Модель пишет ответ — обычно 3–10 секунд, а если ищет сама — до 30…", true);
    const data = await api("/ask", body);
    setStatus("", false);
    state.quotes = quotesBySource(data.quotes);
    const answer = $("answer");
    if (data.refusal) {
      answer.className = "answer refusal";
      answer.append(el("div", "tag-refusal", "в источниках нет ответа"));
    }
    answer.append(renderAnswer(data.answer || "В источниках нет ответа на этот вопрос."));
    renderSources(data.sources, data.citations || []);
    const meta = [versionName(data.version), "поиск " + (data.retrieve_ms / 1000).toFixed(1) + " с",
                  data.cached ? "ответ из кэша" : "ответ " + (data.generate_ms / 1000).toFixed(1) + " с"];
    if (data.second_chance) meta.push("со второго поиска, источников " + data.sources.length);
    if (data.searches && data.searches.length)
      meta.push("модель искала сама: " + data.searches.map((q) => "«" + q + "»").join(", ") +
                "; источников " + data.sources.length);
    if (data.model) meta.push(data.model);
    $("meta").textContent = meta.join(" · ");
    state.askId = data.ask_id;
    $("rate").classList.remove("hidden");
  } catch (e) {
    setStatus("", false);
    if (e.status === 401) {
      store(KEY_CODE, undefined);
      showGate(true);
      $("result").classList.add("hidden");
    } else {
      $("answer").className = "answer refusal";
      $("answer").append(el("p", "", e.message));
    }
  } finally {
    state.busy = false;
    $("ask-btn").disabled = false;
  }
}

async function rate(rating, button) {
  if (!state.askId) return;
  for (const b of $("rate").querySelectorAll("button")) b.classList.toggle("on", b === button);
  try {
    await api("/feedback", { ask_id: state.askId, rating });
    $("rate-thanks").classList.remove("hidden");
  } catch (e) { /* a lost rating is not worth an error message */ }
}

// ---- start

function renderExamples(examples) {
  for (const text of examples) {
    const b = el("button", "", text);
    b.type = "button";
    b.addEventListener("click", () => { $("q").value = text; setVersion(""); run(); });
    $("examples").append(b);
  }
}

function start() {
  for (const b of $("version").querySelectorAll("button")) {
    b.addEventListener("click", () => setVersion(b.dataset.v));
  }
  $("ask-form").addEventListener("submit", (e) => { e.preventDefault(); run(); });
  $("q").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); run(); }
  });
  for (const b of $("rate").querySelectorAll("button")) b.addEventListener("click", () => rate(b.dataset.r, b));
  $("gate-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    store(KEY_CODE, $("gate-code").value.trim());
    $("gate").classList.add("hidden");
    if ($("q").value.trim()) run();
  });
  $("about-open").addEventListener("click", () => $("about").showModal());
  renderHistory();
  setVersion("");

  api("/config").then((cfg) => {
    renderExamples(cfg.examples || []);
    if (cfg.access_required && !stored(KEY_CODE, null)) showGate(false);
  }).catch(() => { /* the first question will say what is wrong */ });

  const params = new URLSearchParams(location.search);
  if (params.get("q")) {
    $("q").value = params.get("q");
    setVersion(params.get("v") || "");
    run();
  }
}

start();
