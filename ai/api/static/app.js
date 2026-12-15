const form = document.getElementById("ask-form");
const questionEl = document.getElementById("question");
const topkEl = document.getElementById("topk");
const askBtn = document.getElementById("ask-btn");
const statusEl = document.getElementById("status");
const resultEl = document.getElementById("result");
const metaEl = document.getElementById("meta");
const answerEl = document.getElementById("answer");
const sourcesEl = document.getElementById("sources");
const docListEl = document.getElementById("doc-list");

const exhaustiveEl = document.getElementById("exhaustive");
const searchAllBtn = document.getElementById("search-all-btn");
const searchAllIntro = document.getElementById("search-all-intro");
const searchAllMeta = document.getElementById("search-all-meta");
const searchAllResults = document.getElementById("search-all-results");
const paginationEl = document.getElementById("pagination");
const prevBtn = document.getElementById("prev-page");
const nextBtn = document.getElementById("next-page");
const pageInfoEl = document.getElementById("page-info");
const pageSizeEl = document.getElementById("page-size");

function show(el) { el.classList.remove("hidden"); }
function hide(el) { el.classList.add("hidden"); }

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

async function loadDocuments() {
  try {
    const res = await fetch("/api/documents");
    const docs = await res.json();
    docListEl.innerHTML = "";
    for (const d of docs) {
      const li = document.createElement("li");
      li.innerHTML = `<span>${escapeHtml(d.document_name)}</span><span class="chunks">${d.chunks} fragmentos</span>`;
      docListEl.appendChild(li);
    }
  } catch (e) {
    docListEl.innerHTML = "<li>No se pudo cargar la lista de documentos.</li>";
  }
}

let lastQuestion = "";

async function runQuery() {
  const question = questionEl.value.trim();
  if (!question) return;
  lastQuestion = question;

  hide(resultEl);
  hide(exhaustiveEl);
  show(statusEl);
  askBtn.disabled = true;

  try {
    const res = await fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, topK: Number(topkEl.value) }),
    });
    const data = await res.json();

    metaEl.innerHTML = "";
    if (data.hasEvidence) {
      metaEl.innerHTML = `<span class="badge ok">Con evidencia</span>`;
    } else {
      metaEl.innerHTML = `<span class="badge no">Sin evidencia suficiente</span>`;
    }
    metaEl.innerHTML += ` &middot; modelo ${escapeHtml(data.model)} &middot; ${data.durationMs} ms`;

    answerEl.textContent = data.answer;

    sourcesEl.innerHTML = "";
    for (const s of data.sources) {
      const li = document.createElement("li");
      li.innerHTML = `
        <div class="source-meta">
          <strong>${escapeHtml(s.document)}</strong> &middot; pág. ${s.page}
          <span class="source-score">relevancia ${Number(s.score).toFixed(2)}</span>
        </div>
        <div class="source-text">${escapeHtml(s.fragment)}</div>`;
      sourcesEl.appendChild(li);
    }

    searchAllIntro.textContent = "";
    show(exhaustiveEl);
    hide(searchAllMeta);
    searchAllResults.innerHTML = "";
    hide(paginationEl);
    show(resultEl);
  } catch (err) {
    answerEl.textContent = "Error al consultar: " + err.message;
    show(resultEl);
  } finally {
    hide(statusEl);
    askBtn.disabled = false;
  }
}

let offset = 0;

async function runExhaustive() {
  if (!lastQuestion) return;
  const limit = Number(pageSizeEl.value);
  hide(searchAllMeta);
  show(statusEl);
  searchAllBtn.disabled = true;
  searchAllResults.innerHTML = "";

  try {
    const res = await fetch("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: lastQuestion, limit, offset, minScore: 0.1 }),
    });
    const data = await res.json();

    searchAllIntro.textContent = `Pregunta: ${lastQuestion}`;
    searchAllMeta.innerHTML = `Se encontraron <strong>${data.total}</strong> fragmentos relevantes en ${data.durationMs} ms (mostrando ${data.offset + 1}–${Math.min(data.offset + data.limit, data.total)}).`;
    show(searchAllMeta);

    searchAllResults.innerHTML = "";
    if (data.results.length === 0) {
      searchAllResults.innerHTML = "<li>Sin resultados para esta página.</li>";
    }
    for (const r of data.results) {
      const li = document.createElement("li");
      const pages = r.pageStart === r.pageEnd ? `pág. ${r.pageStart}` : `págs. ${r.pageStart}–${r.pageEnd}`;
      li.innerHTML = `
        <div class="source-meta">
          <strong>${escapeHtml(r.document)}</strong> &middot; ${pages}
          <span class="source-score">relevancia ${Number(r.score).toFixed(3)}</span>
        </div>
        <div class="source-text">${escapeHtml(r.fragment)}</div>`;
      searchAllResults.appendChild(li);
    }

    const pages = Math.max(1, Math.ceil(data.total / limit));
    const current = Math.floor(data.offset / limit) + 1;
    pageInfoEl.textContent = `Página ${current} de ${pages}`;
    prevBtn.disabled = data.offset <= 0;
    nextBtn.disabled = data.offset + data.limit >= data.total;
    show(paginationEl);
  } catch (err) {
    searchAllResults.innerHTML = "<li>Error al buscar: " + escapeHtml(err.message) + "</li>";
    show(paginationEl);
  } finally {
    hide(statusEl);
    searchAllBtn.disabled = false;
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  runQuery();
});

topkEl.addEventListener("change", () => {
  if (questionEl.value.trim()) runQuery();
});

searchAllBtn.addEventListener("click", () => {
  offset = 0;
  runExhaustive();
});

prevBtn.addEventListener("click", () => {
  offset = Math.max(0, offset - Number(pageSizeEl.value));
  runExhaustive();
});

nextBtn.addEventListener("click", () => {
  offset += Number(pageSizeEl.value);
  runExhaustive();
});

pageSizeEl.addEventListener("change", () => {
  offset = 0;
  if (lastQuestion) runExhaustive();
});

loadDocuments();
