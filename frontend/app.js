/* Higgs Studio — Speech Studio Frontend */

const state = {
  options: null,
  status: null,
  voices: [],
  history: [],
  batches: [],
  activeBatchId: null,
  batchPollTimer: null,
  downloadPollTimer: null,
  voiceFilters: { search: "", lang: "", fav: false, archived: false },
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function toast(msg, isError = false) {
  const el = document.createElement("div");
  el.className = `toast ${isError ? "error" : ""}`;
  el.textContent = msg;
  $("#toast-container").appendChild(el);
  setTimeout(() => el.remove(), 3800);
}

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Erro ${res.status}`);
  }
  return data;
}

function escapeHtml(str) {
  return String(str || "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function initials(name) {
  const parts = (name || "V").trim().split(/\s+/);
  return (parts[0]?.[0] || "V").toUpperCase() + (parts[1]?.[0] || "").toUpperCase();
}

function formatTime(sec) {
  if (!isFinite(sec)) return "0:00";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}

function formatDate(iso) {
  if (!iso) return "Ainda não utilizada";
  try {
    return new Date(iso).toLocaleDateString("pt-BR", { day: "2-digit", month: "short", year: "numeric" });
  } catch {
    return iso;
  }
}

/* ── Navigation ───────────────────────────────────────────────────────────── */
function switchView(viewName) {
  $$(".view").forEach((v) => v.classList.remove("active"));
  $$(".nav-item").forEach((n) => n.classList.remove("active"));
  const target = $(`#view-${viewName}`);
  if (target) target.classList.add("active");
  const nav = $(`.nav-item[data-view="${viewName}"]`);
  if (nav) nav.classList.add("active");
}

function setupNav() {
  $$(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });
  $$("[data-goto]").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.goto));
  });
  $("#btn-new-creation").addEventListener("click", () => switchView("generate"));
  $("#home-open-create-voice").addEventListener("click", () => openVoiceModal());
}

/* ── Persistent Player ────────────────────────────────────────────────────── */
const audioEl = $("#global-audio");

function playInBar({ url, title, eyebrow, wavUrl, mp3Url }) {
  $("#player-bar").classList.remove("hidden");
  $("#player-eyebrow").textContent = eyebrow || "REPRODUZINDO";
  $("#player-title").textContent = title || "Áudio";

  const dlBox = $("#player-downloads");
  if (wavUrl && mp3Url) {
    dlBox.classList.remove("hidden");
    $("#player-dl-wav").href = wavUrl;
    $("#player-dl-mp3").href = mp3Url;
  } else {
    dlBox.classList.add("hidden");
  }

  audioEl.src = url;
  audioEl.play().catch(() => {});
  $("#player-toggle").textContent = "❚❚";
}

function setupPlayer() {
  $("#player-toggle").addEventListener("click", () => {
    if (audioEl.paused) {
      audioEl.play().catch(() => {});
      $("#player-toggle").textContent = "❚❚";
    } else {
      audioEl.pause();
      $("#player-toggle").textContent = "▶";
    }
  });
  audioEl.addEventListener("ended", () => {
    $("#player-toggle").textContent = "▶";
  });
  audioEl.addEventListener("timeupdate", () => {
    const dur = audioEl.duration || 0;
    const cur = audioEl.currentTime || 0;
    $("#player-seek").value = dur ? (cur / dur) * 100 : 0;
    $("#player-time").textContent = `${formatTime(cur)} / ${formatTime(dur)}`;
  });
  $("#player-seek").addEventListener("input", (e) => {
    if (audioEl.duration) {
      audioEl.currentTime = (Number(e.target.value) / 100) * audioEl.duration;
    }
  });
}

/* ── Status & Options ─────────────────────────────────────────────────────── */
async function loadStatus() {
  const st = await api("/api/status");
  state.status = st;

  const dot = $("#sidebar-dot");
  dot.className = `status-dot ${st.ready ? "ok" : ""}`;
  $("#sidebar-status-title").textContent = st.ready ? "Backend conectado" : "Modelos pendentes";
  $("#sidebar-status-sub").textContent = st.cuda.available
    ? `Higgs TTS 3 · ${st.cuda.device_name}`
    : "Higgs TTS 3 · CPU";

  const banner = $("#readiness-alert");
  if (!st.ready && st.banner) {
    banner.textContent = st.banner;
    banner.classList.remove("hidden");
  } else {
    banner.classList.add("hidden");
  }

  $("#setup-model-info").textContent = st.model_info_markdown;
  $("#setup-system-status").textContent = st.system_markdown;
}

async function loadOptions() {
  const opt = await api("/api/options");
  state.options = opt;

  // Languages
  const langSelectors = ["#gen-language", "#batch-lang", "#vf-lang"];
  langSelectors.forEach((sel) => {
    const el = $(sel);
    el.innerHTML = opt.languages
      .map((l) => `<option value="${l.code}">${l.label} (${l.code})</option>`)
      .join("");
  });
  $("#voices-lang-filter").innerHTML =
    `<option value="">Todos os idiomas</option>` +
    opt.languages.map((l) => `<option value="${l.code}">${l.label}</option>`).join("");

  // Expression dropdowns
  $("#gen-emotion").innerHTML =
    `<option value="">Nenhuma</option>` + opt.emotions.map((e) => `<option value="${e}">${e}</option>`).join("");
  $("#gen-style").innerHTML =
    `<option value="">Nenhum</option>` + opt.styles.map((s) => `<option value="${s}">${s}</option>`).join("");
  $("#gen-prosody").innerHTML =
    `<option value="">Padrão</option>` + opt.prosody.map((p) => `<option value="${p}">${p}</option>`).join("");

  // SFX & Pause chips (insert at cursor position)
  const chipsEl = $("#gen-sfx-chips");
  const allTokens = [...opt.sfx, ...opt.pauses];
  chipsEl.innerHTML = allTokens
    .map((t) => `<button type="button" class="tag-chip" data-token="${escapeHtml(t.token)}">${escapeHtml(t.label)}</button>`)
    .join("");
  chipsEl.querySelectorAll(".tag-chip").forEach((btn) => {
    btn.addEventListener("click", () => insertAtCursor($("#gen-text"), btn.dataset.token));
  });

  // Presets
  const presetsEl = $("#gen-presets");
  presetsEl.innerHTML = Object.entries(opt.presets)
    .map(
      ([key, val]) =>
        `<button type="button" class="chip-toggle ${key === "stable" ? "active" : ""}" data-preset="${key}">${val.label}</button>`
    )
    .join("");
  presetsEl.querySelectorAll(".chip-toggle").forEach((btn) => {
    btn.addEventListener("click", () => applySamplingPreset(btn.dataset.preset));
  });
}

function applySamplingPreset(presetKey) {
  const p = state.options?.presets?.[presetKey];
  if (!p) return;
  $$("#gen-presets .chip-toggle").forEach((b) => b.classList.toggle("active", b.dataset.preset === presetKey));
  $("#gen-temp").value = p.temperature;
  $("#lbl-temp").textContent = Number(p.temperature).toFixed(2);
  $("#gen-topp").value = p.top_p;
  $("#lbl-topp").textContent = Number(p.top_p).toFixed(2);
  $("#gen-topk").value = p.top_k;
}

function insertAtCursor(textarea, token) {
  const start = textarea.selectionStart ?? textarea.value.length;
  const end = textarea.selectionEnd ?? textarea.value.length;
  const before = textarea.value.slice(0, start);
  const after = textarea.value.slice(end);
  const padLeft = before && !before.endsWith(" ") && !before.endsWith("\n") ? " " : "";
  const padRight = after && !after.startsWith(" ") ? " " : "";
  const inserted = padLeft + token + padRight;
  textarea.value = before + inserted + after;
  const pos = start + inserted.length;
  textarea.focus();
  textarea.setSelectionRange(pos, pos);
  $("#gen-char-count").textContent = `${textarea.value.length} caracteres`;
}

/* ── Voices ───────────────────────────────────────────────────────────────── */
async function loadVoices() {
  const data = await api("/api/voices");
  state.voices = data.voices || [];
  renderVoices();
  populateVoiceSelectors();
}

function populateVoiceSelectors() {
  const activeVoices = state.voices.filter((v) => !v.archived);
  const genVoice = $("#gen-voice");
  const prevGen = genVoice.value;
  genVoice.innerHTML =
    `<option value="">Clonagem rápida / Sem voz salva</option>` +
    activeVoices.map((v) => `<option value="${v.id}">${escapeHtml(v.name)} (${v.language})</option>`).join("");
  if (prevGen) genVoice.value = prevGen;
  toggleAdhocBox();

  const batchVoice = $("#batch-default-voice");
  batchVoice.innerHTML =
    `<option value="">Escolher por fala</option>` +
    activeVoices.map((v) => `<option value="${v.id}">${escapeHtml(v.name)} (${v.language})</option>`).join("");
}

function toggleAdhocBox() {
  $("#gen-adhoc-box").classList.toggle("hidden", Boolean($("#gen-voice").value));
}

function renderVoices() {
  const { search, lang, fav, archived } = state.voiceFilters;
  const q = search.trim().toLowerCase();
  const list = state.voices.filter((v) => {
    if (Boolean(v.archived) !== archived) return false;
    if (fav && !v.favorite) return false;
    if (lang && v.language !== lang) return false;
    if (q) {
      const hay = `${v.name} ${v.description} ${(v.tags || []).join(" ")}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  const grid = $("#voices-grid");
  if (!list.length) {
    grid.innerHTML = `<div class="empty-box" style="grid-column: 1 / -1;">Nenhuma voz encontrada. Clique em <strong>+ Criar voz</strong> para clonar sua primeira referência.</div>`;
    return;
  }

  grid.innerHTML = list
    .map(
      (v) => `
    <div class="voice-card">
      <div class="voice-top">
        <div class="voice-avatar" style="background:${v.color || "#B84A27"}">${escapeHtml(initials(v.name))}</div>
        <div style="flex:1; min-width:0;">
          <div class="voice-name">${escapeHtml(v.name)}</div>
          <div class="voice-sub">${escapeHtml(v.type)} · ${escapeHtml(v.language)} · ${v.duration || 0}s</div>
        </div>
        <button class="icon-btn" title="Favoritar" data-fav-voice="${v.id}">${v.favorite ? "★" : "☆"}</button>
      </div>
      <div class="voice-desc">${escapeHtml(v.description || "Sem descrição.")}</div>
      <div class="voice-tags">
        ${(v.tags || []).map((t) => `<span class="voice-tag">${escapeHtml(t)}</span>`).join("")}
      </div>
      <div class="hint-text">${v.last_used_at ? "Último uso em " + formatDate(v.last_used_at) : "Ainda não utilizada"}</div>
      <div class="voice-foot">
        <div style="display:flex; gap:6px;">
          <button class="btn-outline btn-xs" data-play-voice="${v.id}">▶ Prévia</button>
          <button class="btn-dark btn-xs" data-use-voice="${v.id}">Usar</button>
        </div>
        <div style="display:flex; gap:6px;">
          <button class="icon-btn" title="Editar" data-edit-voice="${v.id}">✎</button>
          <button class="icon-btn" title="${v.archived ? "Restaurar" : "Arquivar"}" data-arch-voice="${v.id}">▣</button>
          <button class="icon-btn" title="Excluir" data-del-voice="${v.id}">🗑</button>
        </div>
      </div>
    </div>`
    )
    .join("");

  grid.querySelectorAll("[data-play-voice]").forEach((b) =>
    b.addEventListener("click", () => {
      const v = state.voices.find((x) => x.id === b.dataset.playVoice);
      if (v) playInBar({ url: `/api/voices/${v.id}/audio`, title: v.name, eyebrow: `VOZ · ${v.language}` });
    })
  );
  grid.querySelectorAll("[data-use-voice]").forEach((b) =>
    b.addEventListener("click", () => {
      const v = state.voices.find((x) => x.id === b.dataset.useVoice);
      if (!v) return;
      $("#gen-voice").value = v.id;
      $("#gen-language").value = v.language;
      toggleAdhocBox();
      switchView("generate");
    })
  );
  grid.querySelectorAll("[data-fav-voice]").forEach((b) =>
    b.addEventListener("click", async () => {
      const v = state.voices.find((x) => x.id === b.dataset.favVoice);
      if (!v) return;
      await api(`/api/voices/${v.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ favorite: !v.favorite }),
      });
      await loadVoices();
    })
  );
  grid.querySelectorAll("[data-arch-voice]").forEach((b) =>
    b.addEventListener("click", async () => {
      const v = state.voices.find((x) => x.id === b.dataset.archVoice);
      if (!v) return;
      await api(`/api/voices/${v.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ archived: !v.archived }),
      });
      await loadVoices();
    })
  );
  grid.querySelectorAll("[data-edit-voice]").forEach((b) =>
    b.addEventListener("click", () => {
      const v = state.voices.find((x) => x.id === b.dataset.editVoice);
      if (v) openVoiceModal(v);
    })
  );
  grid.querySelectorAll("[data-del-voice]").forEach((b) =>
    b.addEventListener("click", async () => {
      if (!confirm("Excluir esta voz clonada permanentemente?")) return;
      await api(`/api/voices/${b.dataset.delVoice}`, { method: "DELETE" });
      toast("Voz excluída.");
      await loadVoices();
    })
  );
}

function openVoiceModal(voice = null) {
  $("#voice-modal").classList.remove("hidden");
  $("#vf-id").value = voice ? voice.id : "";
  $("#voice-modal-title").textContent = voice ? `Editar: ${voice.name}` : "Criar nova voz";
  $("#vf-name").value = voice ? voice.name : "";
  $("#vf-lang").value = voice ? voice.language : "pt-BR";
  $("#vf-transcript").value = voice ? voice.transcript : "";
  $("#vf-desc").value = voice ? voice.description : "";
  $("#vf-tags").value = voice ? (voice.tags || []).join(", ") : "";
  $("#vf-audio").value = "";
  $("#vf-audio-group").classList.toggle("hidden", Boolean(voice));
}

function closeVoiceModal() {
  $("#voice-modal").classList.add("hidden");
}

function setupVoicesUI() {
  $("#btn-open-voice-modal").addEventListener("click", () => openVoiceModal());
  $("#btn-close-voice-modal").addEventListener("click", closeVoiceModal);
  $("#btn-cancel-voice-modal").addEventListener("click", closeVoiceModal);

  $("#voices-search").addEventListener("input", (e) => {
    state.voiceFilters.search = e.target.value;
    renderVoices();
  });
  $("#voices-lang-filter").addEventListener("change", (e) => {
    state.voiceFilters.lang = e.target.value;
    renderVoices();
  });
  $("#voices-fav-filter").addEventListener("click", (e) => {
    state.voiceFilters.fav = !state.voiceFilters.fav;
    e.target.classList.toggle("active", state.voiceFilters.fav);
    renderVoices();
  });
  $("#voices-arch-filter").addEventListener("click", (e) => {
    state.voiceFilters.archived = !state.voiceFilters.archived;
    e.target.classList.toggle("active", state.voiceFilters.archived);
    renderVoices();
  });

  $("#btn-vf-transcribe").addEventListener("click", async () => {
    const file = $("#vf-audio").files[0];
    if (!file) return toast("Selecione um áudio primeiro.", true);
    const btn = $("#btn-vf-transcribe");
    btn.disabled = true;
    btn.textContent = "Transcrevendo...";
    try {
      const fd = new FormData();
      fd.append("audio", file);
      const res = await api("/api/transcribe", { method: "POST", body: fd });
      $("#vf-transcript").value = res.text || "";
      toast("Transcrição concluída.");
    } catch (err) {
      toast(err.message, true);
    } finally {
      btn.disabled = false;
      btn.textContent = "Auto-transcrever (EN)";
    }
  });

  $("#voice-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const id = $("#vf-id").value;
    const btn = $("#btn-save-voice");
    btn.disabled = true;
    try {
      if (id) {
        const tags = $("#vf-tags").value.split(",").map((s) => s.trim()).filter(Boolean);
        await api(`/api/voices/${id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            name: $("#vf-name").value,
            language: $("#vf-lang").value,
            transcript: $("#vf-transcript").value,
            description: $("#vf-desc").value,
            tags,
          }),
        });
        toast("Voz atualizada!");
      } else {
        const file = $("#vf-audio").files[0];
        if (!file) {
          toast("Selecione o áudio de referência.", true);
          return;
        }
        const fd = new FormData();
        fd.append("name", $("#vf-name").value);
        fd.append("language", $("#vf-lang").value);
        fd.append("transcript", $("#vf-transcript").value);
        fd.append("description", $("#vf-desc").value);
        fd.append("tags", $("#vf-tags").value);
        fd.append("audio", file);
        await api("/api/voices", { method: "POST", body: fd });
        toast("Voz clonada salva na biblioteca!");
      }
      closeVoiceModal();
      await loadVoices();
    } catch (err) {
      toast(err.message, true);
    } finally {
      btn.disabled = false;
    }
  });
}

/* ── Generate Single Audio ────────────────────────────────────────────────── */
function setupGenerateUI() {
  $("#gen-voice").addEventListener("change", () => {
    toggleAdhocBox();
    const v = state.voices.find((x) => x.id === $("#gen-voice").value);
    if (v) $("#gen-language").value = v.language;
  });

  $("#gen-language").addEventListener("change", () => {
    const lang = state.options?.languages?.find((l) => l.code === $("#gen-language").value);
    if (lang?.preset) applySamplingPreset(lang.preset);
  });

  $("#gen-text").addEventListener("input", (e) => {
    $("#gen-char-count").textContent = `${e.target.value.length} caracteres`;
  });

  $("#gen-speed").addEventListener("input", (e) => ($("#lbl-speed").textContent = `${Number(e.target.value).toFixed(2)}x`));
  $("#gen-pitch").addEventListener("input", (e) => ($("#lbl-pitch").textContent = `${e.target.value} st`));
  $("#gen-reverb").addEventListener("input", (e) => ($("#lbl-reverb").textContent = `${Math.round(Number(e.target.value) * 100)}%`));
  $("#gen-temp").addEventListener("input", (e) => ($("#lbl-temp").textContent = Number(e.target.value).toFixed(2)));
  $("#gen-topp").addEventListener("input", (e) => ($("#lbl-topp").textContent = Number(e.target.value).toFixed(2)));

  $$(".example-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("#gen-text").value = btn.dataset.example;
      $("#gen-emotion").value = btn.dataset.emotion || "";
      $("#gen-char-count").textContent = `${$("#gen-text").value.length} caracteres`;
    });
  });

  $("#btn-generate").addEventListener("click", async () => {
    const text = $("#gen-text").value.trim();
    if (!text) return toast("Digite um texto para gerar o áudio.", true);

    const btn = $("#btn-generate");
    btn.disabled = true;
    btn.textContent = "⏳ Gerando áudio na GPU...";

    try {
      const fd = new FormData();
      fd.append("text", text);
      fd.append("language", $("#gen-language").value);
      fd.append("voice_id", $("#gen-voice").value);
      fd.append("reference_text", $("#gen-adhoc-transcript").value);
      fd.append("emotion", $("#gen-emotion").value);
      fd.append("style", $("#gen-style").value);
      fd.append("prosody", $("#gen-prosody").value);
      fd.append("temperature", $("#gen-temp").value);
      fd.append("top_p", $("#gen-topp").value);
      fd.append("top_k", $("#gen-topk").value);
      fd.append("max_new_tokens", $("#gen-tokens").value);
      fd.append("seed", $("#gen-seed").value);
      fd.append("speed", $("#gen-speed").value);
      fd.append("pitch_semitones", $("#gen-pitch").value);
      fd.append("normalize", $("#gen-normalize").checked ? "true" : "false");
      fd.append("filter_preset", $("#gen-filter").value);
      fd.append("reverb", $("#gen-reverb").value);

      const adhocFile = $("#gen-adhoc-file").files[0];
      if (!$("#gen-voice").value && adhocFile) {
        fd.append("reference_audio", adhocFile);
      }

      const res = await api("/api/generate", { method: "POST", body: fd });
      const item = res.item;

      const streamUrl = `/api/history/${item.id}/audio?format=wav`;
      const wavUrl = `/api/history/${item.id}/audio?format=wav&download=1`;
      const mp3Url = `/api/history/${item.id}/audio?format=mp3&download=1`;

      $("#gen-result-empty").classList.add("hidden");
      $("#gen-result-ready").classList.remove("hidden");
      $("#gen-result-meta").innerHTML = `<strong>${escapeHtml(item.voice_name)}</strong> · ${escapeHtml(item.language)} · ${item.duration}s`;
      $("#gen-result-audio").src = streamUrl;
      $("#gen-dl-wav").href = wavUrl;
      $("#gen-dl-mp3").href = mp3Url;

      playInBar({
        url: streamUrl,
        title: item.text,
        eyebrow: `${item.voice_name} · ${item.language}`,
        wavUrl,
        mp3Url,
      });

      toast("Áudio gerado com sucesso!");
      await loadHistory();
    } catch (err) {
      toast(err.message, true);
    } finally {
      btn.disabled = false;
      btn.textContent = "🔊 Gerar áudio";
    }
  });
}

/* ── History & Home Recents ───────────────────────────────────────────────── */
async function loadHistory() {
  const data = await api("/api/history");
  state.history = data.items || [];
  renderHistory();
  renderHomeRecents();
}

function renderHomeRecents() {
  const box = $("#home-recent-list");
  const recents = state.history.slice(0, 4);
  if (!recents.length) {
    box.innerHTML = `
      <div class="empty-box">
        <p>Nenhum áudio por aqui ainda. Quando você gerar, o áudio aparece aqui pronto para ouvir e baixar.</p>
        <button class="btn-terracotta" onclick="document.querySelector('[data-view=generate]').click()">Gerar o primeiro áudio →</button>
      </div>`;
    return;
  }
  box.innerHTML = recents
    .map(
      (it) => `
    <div class="list-row">
      <div style="min-width:0; flex:1;">
        <div style="font-weight:600; font-size:13px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">${escapeHtml(it.text)}</div>
        <div class="hint-text">${escapeHtml(it.voice_name)} · ${escapeHtml(it.language)} · ${it.duration}s</div>
      </div>
      <button class="btn-outline btn-xs" data-play-hist="${it.id}">▶ Ouvir</button>
    </div>`
    )
    .join("");
  box.querySelectorAll("[data-play-hist]").forEach((b) =>
    b.addEventListener("click", () => playHistoryItem(b.dataset.playHist))
  );
}

function playHistoryItem(id) {
  const it = state.history.find((x) => x.id === id);
  if (!it) return;
  playInBar({
    url: `/api/history/${it.id}/audio?format=wav`,
    title: it.text,
    eyebrow: `${it.voice_name} · ${it.language}`,
    wavUrl: `/api/history/${it.id}/audio?format=wav&download=1`,
    mp3Url: `/api/history/${it.id}/audio?format=mp3&download=1`,
  });
}

function renderHistory() {
  const list = $("#history-list");
  if (!state.history.length) {
    list.innerHTML = `<div class="empty-box">Nenhum áudio gerado ainda.</div>`;
    return;
  }
  list.innerHTML = state.history
    .map(
      (it) => `
    <div class="list-row">
      <div style="min-width:0; flex:1;">
        <div style="font-weight:600; font-size:14px;">${escapeHtml(it.text)}</div>
        <div class="hint-text">${escapeHtml(it.voice_name)} · ${escapeHtml(it.language)} · ${it.duration}s · ${formatDate(it.created_at)}</div>
      </div>
      <div style="display:flex; gap:6px; align-items:center;">
        <button class="btn-outline btn-xs" data-play-hist="${it.id}">▶ Ouvir</button>
        <a class="btn-outline btn-xs" href="/api/history/${it.id}/audio?format=wav&download=1" download>WAV</a>
        <a class="btn-dark btn-xs" href="/api/history/${it.id}/audio?format=mp3&download=1" download>MP3</a>
        <button class="icon-btn" data-del-hist="${it.id}">🗑</button>
      </div>
    </div>`
    )
    .join("");

  list.querySelectorAll("[data-play-hist]").forEach((b) =>
    b.addEventListener("click", () => playHistoryItem(b.dataset.playHist))
  );
  list.querySelectorAll("[data-del-hist]").forEach((b) =>
    b.addEventListener("click", async () => {
      await api(`/api/history/${b.dataset.delHist}`, { method: "DELETE" });
      await loadHistory();
    })
  );
}

/* ── Batches (Multi-character per-line separate files) ────────────────────── */
async function loadBatches() {
  const data = await api("/api/batches");
  state.batches = data.batches || [];
  renderBatchesList();
}

function renderBatchesList() {
  const list = $("#batches-list");
  if (!state.batches.length) {
    list.innerHTML = `<div class="empty-box">Nenhum lote criado ainda. Cole um roteiro acima para começar.</div>`;
    return;
  }
  list.innerHTML = state.batches
    .map((b) => {
      const done = b.items.filter((x) => x.status === "done").length;
      const total = b.items.length;
      const pct = total ? Math.round((done / total) * 100) : 0;
      return `
      <div class="list-row">
        <div style="flex:1;">
          <div style="font-weight:700; font-size:15px;">${escapeHtml(b.name)} <span class="badge badge-${b.status === "completed" ? "done" : "pending"}">${done}/${total}</span></div>
          <div class="hint-text">${escapeHtml(b.language)} · ${pct}% concluído</div>
        </div>
        <div style="display:flex; gap:8px;">
          <button class="btn-outline btn-xs" data-open-batch="${b.id}">Abrir revisão →</button>
          <button class="icon-btn" data-del-batch="${b.id}">🗑</button>
        </div>
      </div>`;
    })
    .join("");

  list.querySelectorAll("[data-open-batch]").forEach((b) =>
    b.addEventListener("click", () => openBatchDetail(b.dataset.openBatch))
  );
  list.querySelectorAll("[data-del-batch]").forEach((b) =>
    b.addEventListener("click", async () => {
      if (!confirm("Excluir este lote e seus áudios?")) return;
      await api(`/api/batches/${b.dataset.delBatch}`, { method: "DELETE" });
      if (state.activeBatchId === b.dataset.delBatch) closeBatchDetail();
      await loadBatches();
    })
  );
}

async function openBatchDetail(batchId) {
  state.activeBatchId = batchId;
  $("#batch-create-panel").classList.add("hidden");
  $("#batch-detail-panel").classList.remove("hidden");
  await refreshBatchDetail();
}

function closeBatchDetail() {
  state.activeBatchId = null;
  clearInterval(state.batchPollTimer);
  $("#batch-detail-panel").classList.add("hidden");
  $("#batch-create-panel").classList.remove("hidden");
}

async function refreshBatchDetail() {
  if (!state.activeBatchId) return;
  const { batch } = await api(`/api/batches/${state.activeBatchId}`);
  const done = batch.items.filter((x) => x.status === "done").length;
  const total = batch.items.length;
  const pct = total ? Math.round((done / total) * 100) : 0;

  $("#batch-detail-title").textContent = batch.name;
  $("#batch-detail-stats").textContent = `${done}/${total} falas concluídas (${pct}%) · ${batch.language}`;
  $("#batch-progress-fill").style.width = `${pct}%`;

  const fmt = $("#batch-zip-format").value;
  $("#btn-batch-zip").href = `/api/batches/${batch.id}/download?format=${fmt}`;

  const isRunning = batch.status === "running";
  $("#btn-batch-run").classList.toggle("hidden", isRunning);
  $("#btn-batch-cancel").classList.toggle("hidden", !isRunning);

  if (isRunning && !state.batchPollTimer) {
    state.batchPollTimer = setInterval(refreshBatchDetail, 1500);
  } else if (!isRunning && state.batchPollTimer) {
    clearInterval(state.batchPollTimer);
    state.batchPollTimer = null;
    loadBatches();
  }

  const activeVoices = state.voices.filter((v) => !v.archived);
  const emotions = state.options?.emotions || [];

  const tbody = $("#batch-items-tbody");
  tbody.innerHTML = batch.items
    .map(
      (it) => `
    <tr data-item-id="${it.id}">
      <td>${it.index}</td>
      <td>
        <input class="input" style="min-width:110px;" data-field="character" value="${escapeHtml(it.character)}" />
        <div class="hint-text">${escapeHtml(it.filename)}</div>
      </td>
      <td>
        <select class="select" data-field="voice_id" style="min-width:150px;">
          <option value="">Sem voz (padrão)</option>
          ${activeVoices
            .map((v) => `<option value="${v.id}" ${it.voice_id === v.id ? "selected" : ""}>${escapeHtml(v.name)}</option>`)
            .join("")}
        </select>
      </td>
      <td>
        <select class="select" data-field="emotion" style="min-width:120px;">
          <option value="">Normal</option>
          ${emotions
            .map((em) => `<option value="${em}" ${it.emotion === em ? "selected" : ""}>${em}</option>`)
            .join("")}
        </select>
      </td>
      <td>
        <input class="input" style="min-width:240px;" data-field="text" value="${escapeHtml(it.text)}" />
      </td>
      <td>
        <span class="badge badge-${it.status}">${it.status}${it.duration ? ` (${it.duration}s)` : ""}</span>
        ${it.error ? `<div class="hint-text" style="color:var(--red);">${escapeHtml(it.error)}</div>` : ""}
      </td>
      <td>
        <div style="display:flex; gap:5px;">
          ${it.status === "done" ? `<button class="btn-outline btn-xs" data-play-bitem="${it.id}">▶</button>` : ""}
          ${it.status === "done" ? `<a class="btn-outline btn-xs" href="/api/batches/${batch.id}/items/${it.id}/audio?format=wav&download=1" download>WAV</a>` : ""}
          ${it.status === "done" ? `<a class="btn-dark btn-xs" href="/api/batches/${batch.id}/items/${it.id}/audio?format=mp3&download=1" download>MP3</a>` : ""}
          <button class="btn-outline btn-xs" title="Regenerar linha" data-regen-bitem="${it.id}">↻</button>
        </div>
      </td>
    </tr>`
    )
    .join("");

  tbody.querySelectorAll("input, select").forEach((el) => {
    el.addEventListener("change", async () => {
      const tr = el.closest("tr");
      const itemId = tr.dataset.itemId;
      const patch = {
        id: itemId,
        character: tr.querySelector('[data-field="character"]').value,
        voice_id: tr.querySelector('[data-field="voice_id"]').value || null,
        emotion: tr.querySelector('[data-field="emotion"]').value,
        text: tr.querySelector('[data-field="text"]').value,
      };
      await api(`/api/batches/${batch.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ items: [patch] }),
      });
    });
  });

  tbody.querySelectorAll("[data-play-bitem]").forEach((b) =>
    b.addEventListener("click", () => {
      const it = batch.items.find((x) => x.id === b.dataset.playBitem);
      if (!it) return;
      playInBar({
        url: `/api/batches/${batch.id}/items/${it.id}/audio?format=wav`,
        title: it.text,
        eyebrow: `${batch.name} · ${it.character}`,
        wavUrl: `/api/batches/${batch.id}/items/${it.id}/audio?format=wav&download=1`,
        mp3Url: `/api/batches/${batch.id}/items/${it.id}/audio?format=mp3&download=1`,
      });
    })
  );

  tbody.querySelectorAll("[data-regen-bitem]").forEach((b) =>
    b.addEventListener("click", async () => {
      await api(`/api/batches/${batch.id}/run?item_id=${b.dataset.regenBitem}`, { method: "POST" });
      await refreshBatchDetail();
    })
  );
}

function setupBatchesUI() {
  $("#batch-file-input").addEventListener("change", (e) => {
    const f = e.target.files[0];
    $("#batch-file-name").textContent = f ? f.name : "Nenhum arquivo selecionado";
  });

  $("#btn-create-batch-text").addEventListener("click", async () => {
    const rawText = $("#batch-raw-text").value.trim();
    if (!rawText) return toast("Cole pelo menos uma fala para criar o lote.", true);
    try {
      const parsed = await api("/api/batches/parse", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          raw_text: rawText,
          default_voice_id: $("#batch-default-voice").value || null,
        }),
      });
      const created = await api("/api/batches", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: $("#batch-name").value || "",
          language: $("#batch-lang").value,
          items: parsed.items,
        }),
      });
      $("#batch-raw-text").value = "";
      $("#batch-name").value = "";
      await loadBatches();
      await openBatchDetail(created.batch.id);
    } catch (err) {
      toast(err.message, true);
    }
  });

  $("#btn-create-batch-file").addEventListener("click", async () => {
    const file = $("#batch-file-input").files[0];
    if (!file) return toast("Selecione um arquivo TXT ou CSV.", true);
    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("default_voice_id", $("#batch-default-voice").value || "");
      const parsed = await api("/api/batches/parse-file", { method: "POST", body: fd });
      const created = await api("/api/batches", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: $("#batch-name").value || file.name.replace(/\.[^.]+$/, ""),
          language: $("#batch-lang").value,
          items: parsed.items,
        }),
      });
      await loadBatches();
      await openBatchDetail(created.batch.id);
    } catch (err) {
      toast(err.message, true);
    }
  });

  $("#btn-batch-back").addEventListener("click", closeBatchDetail);
  $("#batch-zip-format").addEventListener("change", () => {
    if (state.activeBatchId) {
      $("#btn-batch-zip").href = `/api/batches/${state.activeBatchId}/download?format=${$("#batch-zip-format").value}`;
    }
  });
  $("#btn-batch-run").addEventListener("click", async () => {
    if (!state.activeBatchId) return;
    await api(`/api/batches/${state.activeBatchId}/run`, { method: "POST" });
    await refreshBatchDetail();
  });
  $("#btn-batch-cancel").addEventListener("click", async () => {
    if (!state.activeBatchId) return;
    await api(`/api/batches/${state.activeBatchId}/cancel`, { method: "POST" });
    toast("Pausando após a fala atual...");
  });
}

/* ── Setup / Models ───────────────────────────────────────────────────────── */
function setupModelsUI() {
  $("#btn-refresh-status").addEventListener("click", loadStatus);

  $("#btn-download-models").addEventListener("click", async () => {
    await api("/api/models/download", { method: "POST" });
    $("#setup-download-log").classList.remove("hidden");
    clearInterval(state.downloadPollTimer);
    state.downloadPollTimer = setInterval(async () => {
      const st = await api("/api/models/download/status");
      $("#setup-download-log").textContent = (st.logs || []).join("\n") || "Iniciando download...";
      if (!st.running) {
        clearInterval(state.downloadPollTimer);
        await loadStatus();
        toast("Processo de download finalizado.");
      }
    }, 1500);
  });

  $("#btn-cancel-download").addEventListener("click", async () => {
    await api("/api/models/cancel", { method: "POST" });
    toast("Cancelamento solicitado.");
  });
}

/* ── Boot ─────────────────────────────────────────────────────────────────── */
async function init() {
  setupNav();
  setupPlayer();
  setupVoicesUI();
  setupGenerateUI();
  setupBatchesUI();
  setupModelsUI();

  await Promise.all([loadOptions(), loadStatus()]);
  await Promise.all([loadVoices(), loadHistory(), loadBatches()]);
}

init().catch((err) => {
  console.error(err);
  toast("Erro ao inicializar o Higgs Studio: " + err.message, true);
});

