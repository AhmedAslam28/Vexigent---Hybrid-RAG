// ── State ──────────────────────────────────────────────────────────────────
let sidebarCollapsed = false;
let settingsOpen = false;
let attachmentOpen = false;
let modelDropdownOpen = false;
let activeTab = 'llm';

let selectedProvider = '';
let selectedModelId  = '';      // empty → backend uses its default LLM_MODEL
let selectedModelLabel = '';
let selectedDomain   = 'General';

// Provider → model catalogue (populated from backend)
let providerModels = {};
let availableDomains = [];

// ── API helper: any 401 means the session/token expired → back to login ──
async function apiFetch(url, opts) {
  const resp = await fetch(url, opts);
  if (resp.status === 401 && !url.startsWith('/api/auth/')) {
    window.location.href = '/login';
    throw new Error('Session expired');
  }
  return resp;
}

function escapeAttr(t) {
  return String(t).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')
                  .replace(/"/g,'&quot;').replace(/'/g,'&#39;');
}

// ── Bootstrap ──────────────────────────────────────────────────────────────
window.addEventListener('DOMContentLoaded', async () => {
  await loadProviderModels();
  updateHints();
  loadDbFiles();   // populate Vector DB panel on startup
  initUser();      // populate user profile card
});

// ── User profile ──────────────────────────────────────────────────────────────
async function initUser() {
  try {
    const resp = await fetch('/api/auth/me');
    if (resp.status === 401) {
      // Not logged in — redirect to login
      window.location.href = '/login';
      return;
    }
    const user = await resp.json();
    applyUserToUI(user);
  } catch(e) {
    console.warn('Could not load user info:', e);
  }
}

function applyUserToUI(user) {
  if (!user || !user.username) return;
  const nameEl   = document.getElementById('user-name');
  const emailEl  = document.getElementById('user-email');
  const avatarEl = document.getElementById('user-avatar');
  if (nameEl)   nameEl.textContent  = user.username;
  if (emailEl)  emailEl.textContent = user.email;
  if (avatarEl) avatarEl.textContent = user.username.charAt(0).toUpperCase();
}

async function logout() {
  if (!confirm('Sign out of Vexigent?')) return;
  await fetch('/api/auth/logout', { method: 'POST' });
  window.location.href = '/login';
}

// ── Vector DB Files Panel ─────────────────────────────────────────────────────
const TYPE_ICON  = { image: '🖼️', audio: '🎵', video: '🎬', text: '📄' };
const TYPE_ORDER = ['image', 'audio', 'video', 'text'];

async function loadDbFiles() {
  const scroll  = document.getElementById('db-files-scroll');
  const btn     = document.getElementById('db-refresh-btn');
  if (!scroll) return;

  // Spinner on button
  btn && btn.classList.add('spinning');
  scroll.innerHTML = `<div class="db-loading">
    <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"
      style="animation:spin .8s linear infinite"><path d="M21 12a9 9 0 1 1-6.22-8.56"/></svg>
    Loading…
  </div>`;

  try {
    const resp = await apiFetch('/api/db-files');
    const data = await resp.json();
    renderDbFiles(data.files || []);
  } catch(e) {
    scroll.innerHTML = `<div class="db-empty">Could not load files</div>`;
  } finally {
    btn && btn.classList.remove('spinning');
  }
}

function renderDbFiles(files) {
  const scroll = document.getElementById('db-files-scroll');
  if (!files.length) {
    scroll.innerHTML = `<div class="db-empty">No files in Vector DB yet</div>`;
    return;
  }

  // Group by content_type
  const groups = {};
  for (const f of files) {
    const ct = f.content_type || 'text';
    if (!groups[ct]) groups[ct] = [];
    groups[ct].push(f);
  }

  let html = '';
  for (const ct of TYPE_ORDER) {
    if (!groups[ct] || !groups[ct].length) continue;
    const icon  = TYPE_ICON[ct] || '📁';
    const label = ct.charAt(0).toUpperCase() + ct.slice(1);
    html += `<div class="db-type-group">
      <div class="db-type-label ${ct}">${icon} ${label} (${groups[ct].length})</div>`;
    for (const f of groups[ct]) {
      const name   = f.filename || f.source || 'Unknown';
      const short  = name.length > 28 ? '…' + name.slice(-26) : name;
      const chunks = f.chunk_count ? `${f.chunk_count} chunks` : '';
      const sid    = f.session_id  ? `session: ${f.session_id.slice(0,8)}…` : '';
      const meta   = [chunks, sid].filter(Boolean).join(' · ');
      html += `<div class="db-file-card" title="${escapeAttr(name)}">
        <div class="db-file-icon">${icon}</div>
        <div class="db-file-info">
          <div class="db-file-name">${escapeAttr(short)}</div>
          ${meta ? `<div class="db-file-meta">${meta}</div>` : ''}
        </div>
      </div>`;
    }
    html += `</div>`;
  }
  scroll.innerHTML = html;
}

// Auto-refresh DB panel after any upload completes
function refreshDbPanelAfterUpload() {
  setTimeout(loadDbFiles, 2000);   // give backend a moment to index
}

async function loadProviderModels() {
  try {
    const resp = await apiFetch('/api/models');
    const data = await resp.json();
    providerModels  = data.providers  || {};
    availableDomains = data.domains   || ['General','Legal','Medical','Finance','Code','Science','Creative','Customer Service','Vision'];
    selectDefaultModel(data.default_model);
    buildProviderTabs();
    buildModelDropdown();
    buildProviderPanel();
    buildDomainGrid();
  } catch(e) {
    console.warn('Could not load models from backend:', e);
    providerModels = {};   // the backend falls back to its default model
    document.getElementById('selected-model-label').textContent = 'Server default';
    availableDomains = ['General','Legal','Medical','Finance','Code','Science','Creative','Customer Service','Vision'];
    buildModelDropdown();
    buildProviderPanel();
    buildDomainGrid();
  }
}

function selectDefaultModel(defaultId) {
  for (const [prov, models] of Object.entries(providerModels)) {
    for (const [mid, info] of Object.entries(models)) {
      if (!selectedModelId || mid === defaultId) {
        selectedProvider = prov; selectedModelId = mid; selectedModelLabel = info.label;
      }
    }
  }
  document.getElementById('selected-model-label').textContent = selectedModelLabel || 'Server default';
}

function buildProviderTabs() {
  const tabs = document.getElementById('provider-tabs');
  if (!tabs) return;
  tabs.innerHTML = '';
  for (const prov of Object.keys(providerModels)) {
    const btn = document.createElement('button');
    btn.className = 'provider-tab' + (prov === selectedProvider ? ' active' : '');
    btn.dataset.provider = prov;
    btn.textContent = prov.charAt(0).toUpperCase() + prov.slice(1);
    btn.onclick = () => selectProvider(prov);
    tabs.appendChild(btn);
  }
}

function buildModelDropdown() {
  const content = document.getElementById('model-dropdown-content');
  content.innerHTML = '';
  for (const [prov, models] of Object.entries(providerModels)) {
    const title = document.createElement('div');
    title.className = 'model-section-title';
    title.textContent = prov.charAt(0).toUpperCase() + prov.slice(1);
    content.appendChild(title);
    for (const [mid, info] of Object.entries(models)) {
      const btn = document.createElement('button');
      btn.className = 'model-opt' + (mid === selectedModelId ? ' selected' : '');
      btn.innerHTML = `<span class="model-opt-name">${info.label}</span><span class="model-opt-cost">${info.cost}</span>`;
      btn.onclick = () => pickModel(prov, mid, info.label);
      content.appendChild(btn);
    }
  }
}

function buildProviderPanel() {
  // Rebuild model list for current provider
  renderModelList();
}

function renderModelList() {
  const list = document.getElementById('model-list');
  list.innerHTML = '';
  const models = providerModels[selectedProvider] || {};
  for (const [mid, info] of Object.entries(models)) {
    const row = document.createElement('div');
    row.className = 'model-row' + (mid === selectedModelId ? ' active' : '');
    row.innerHTML = `<span class="model-row-name">${info.label}</span><span class="model-row-cost">${info.cost}</span>`;
    row.onclick = () => {
      selectedModelId = mid;
      selectedModelLabel = info.label;
      document.getElementById('selected-model-label').textContent = info.label;
      renderModelList();
      buildModelDropdown();
    };
    list.appendChild(row);
  }
}

function buildDomainGrid() {
  const grid = document.getElementById('domain-grid');
  grid.innerHTML = '';
  const icons = {General:'🌐',Legal:'⚖️',Medical:'🏥',Finance:'📈',Code:'💻',
                  Science:'🔬',Creative:'✍️','Customer Service':'💬',Vision:'👁'};
  for (const d of availableDomains) {
    const btn = document.createElement('button');
    btn.className = 'domain-btn' + (d === selectedDomain ? ' active' : '');
    btn.textContent = `${icons[d]||'🎯'} ${d}`;
    btn.onclick = () => {
      selectedDomain = d;
      document.getElementById('selected-domain-label').textContent = d;
      document.querySelectorAll('.domain-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
    };
    grid.appendChild(btn);
  }
}

function pickModel(prov, mid, label) {
  selectedProvider   = prov;
  selectedModelId    = mid;
  selectedModelLabel = label;
  document.getElementById('selected-model-label').textContent = label;
  // Sync provider tabs
  document.querySelectorAll('.provider-tab').forEach(t => {
    t.classList.toggle('active', t.dataset.provider === prov);
  });
  renderModelList();
  buildModelDropdown();
  document.getElementById('model-dropdown').classList.remove('open');
  modelDropdownOpen = false;
}

function selectProvider(prov) {
  selectedProvider = prov;
  document.querySelectorAll('.provider-tab').forEach(t => {
    t.classList.toggle('active', t.dataset.provider === prov);
  });
  // Auto-select first model for new provider
  const models = providerModels[prov] || {};
  const firstKey = Object.keys(models)[0];
  if (firstKey) {
    selectedModelId    = firstKey;
    selectedModelLabel = models[firstKey].label;
    document.getElementById('selected-model-label').textContent = models[firstKey].label;
  }
  renderModelList();
  buildModelDropdown();
}

// ── Model Dropdown ─────────────────────────────────────────────────────────
function toggleModelDropdown() {
  modelDropdownOpen = !modelDropdownOpen;
  document.getElementById('model-dropdown').classList.toggle('open', modelDropdownOpen);
}
document.addEventListener('click', (e) => {
  if (!e.target.closest('#model-badge')) {
    document.getElementById('model-dropdown').classList.remove('open');
    modelDropdownOpen = false;
  }
});

// ── Sidebar ────────────────────────────────────────────────────────────────
function toggleSidebar() {
  sidebarCollapsed = !sidebarCollapsed;
  document.getElementById('sidebar').classList.toggle('collapsed', sidebarCollapsed);
}

// Narrow screens: start collapsed so the chat column stays usable.
(function autoCollapseSidebar() {
  const mq = window.matchMedia('(max-width: 760px)');
  const apply = () => {
    sidebarCollapsed = mq.matches;
    const sb = document.getElementById('sidebar');
    if (sb) sb.classList.toggle('collapsed', sidebarCollapsed);
  };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', apply);
  else apply();
  mq.addEventListener('change', apply);
})();

function setNav(id) {
  document.querySelectorAll('.nav-item').forEach(el => el.classList.remove('active'));
  const el = document.getElementById('nav-' + id);
  if (el) el.classList.add('active');
  if (id === 'sessions') openSessionsPanel();
}

// ── Settings Panel ─────────────────────────────────────────────────────────
function openSettings(tab) {
  settingsOpen = true;
  document.getElementById('panel-backdrop').classList.add('open');
  document.getElementById('settings-panel').classList.add('open');
  if (tab) switchTab(tab);
  // Hide support FAB so it doesn't overlap the settings panel
  const fab = document.querySelector('.support-fab');
  if (fab) fab.style.display = 'none';
}
function closeSettings() {
  settingsOpen = false;
  document.getElementById('panel-backdrop').classList.remove('open');
  document.getElementById('settings-panel').classList.remove('open');
  // Restore support FAB
  const fab = document.querySelector('.support-fab');
  if (fab) fab.style.display = '';
}
function switchTab(id) {
  activeTab = id;
  const tabIds = ['llm','retrieval','agent'];
  document.querySelectorAll('.settings-tab').forEach((btn, i) => {
    btn.classList.toggle('active', tabIds[i] === id);
  });
  document.querySelectorAll('.tab-content').forEach(el => el.classList.remove('active'));
  const el = document.getElementById('tab-' + id);
  if (el) el.classList.add('active');
}

// ── Settings ───────────────────────────────────────────────────────────────
// LLM keys live on the server only; settings here are per-browser UI state.
function saveSettings() {
  const btn = document.querySelector('.btn-save');
  const orig = btn.textContent;
  btn.textContent = '✅ Saved!';
  btn.style.background = 'linear-gradient(135deg,#16a34a,#15803d)';
  setTimeout(() => { btn.textContent = orig; btn.style.background = ''; closeSettings(); }, 800);
}

// ── Toggle buttons ─────────────────────────────────────────────────────────
function toggle(id) {
  document.getElementById('toggle-' + id).classList.toggle('on');
  updateHints();
}
function updateHints() {
  const topk = document.getElementById('topk-slider')?.value || '8';
  const reranker = document.getElementById('toggle-reranker')?.classList.contains('on');
  const qr = document.getElementById('toggle-queryrewriter')?.classList.contains('on');
  const agent = document.getElementById('toggle-agentmode')?.classList.contains('on');
  const hTopk = document.getElementById('hint-topk');
  const hRR = document.getElementById('hint-reranker');
  const hQR = document.getElementById('hint-qr');
  const hAgent = document.getElementById('hint-agent');
  if (hTopk) { hTopk.textContent = `k=${topk}`; hTopk.style.display = 'inline-block'; }
  if (hRR) hRR.style.display = reranker ? 'inline-block' : 'none';
  if (hQR) hQR.style.display = qr ? 'inline-block' : 'none';
  if (hAgent) hAgent.style.display = agent ? 'inline-block' : 'none';
}

// ── Auto-resize textarea ───────────────────────────────────────────────────
function autoResize(el) {
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 140) + 'px';
}

// ── New chat ───────────────────────────────────────────────────────────────
function newChat() {
  document.getElementById('messages').innerHTML = '';
  apiFetch('/api/session/new', {method:'POST'}).catch(() => {});
}

// ── Attach modal ───────────────────────────────────────────────────────────
function openAttachmentModal() {
  attachmentOpen = true;
  document.getElementById('attachment-modal').classList.add('open');
}
function closeAttachmentModal(e) {
  if (!e || e.target === document.getElementById('attachment-modal')) {
    attachmentOpen = false;
    document.getElementById('attachment-modal').classList.remove('open');
  }
}

// Drag & drop
const dz = document.getElementById('drop-zone');
dz.addEventListener('dragover', e => { e.preventDefault(); dz.style.borderColor = 'rgba(124,58,237,0.5)'; });
dz.addEventListener('dragleave', () => { dz.style.borderColor = ''; });
dz.addEventListener('drop', e => { e.preventDefault(); dz.style.borderColor = ''; handleFileUpload(e.dataTransfer.files); });

function promptWebURL() {
  const url = prompt('Enter a website URL to scrape and index:');
  if (!url) return;
  closeAttachmentModal();
  apiFetch('/api/website', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({url})})
    .then(r => r.json())
    .then(d => {
      appendMessage('assistant', (d.upload_ids && d.upload_ids.length ? '⏳ ' : '❌ ') + (d.status || 'Done'), {});
      (d.upload_ids || []).forEach(uid => pollUploadStatus(uid));
    })
    .catch(e => appendMessage('assistant', '❌ Website error: ' + e.message, {}));
}
function fmtSize(b) {
  if (b >= 1e6) return (b/1e6).toFixed(1)+' MB';
  if (b >= 1e3) return (b/1e3).toFixed(0)+' KB';
  return b+' B';
}

const STAGE_CFG = {
  queued:   {label:'Queued',    pct:10,  fill:'#6b7280'},
  parsing:  {label:'Parsing…',  pct:35,  fill:'#f59e0b'},
  chunking: {label:'Chunking…', pct:62,  fill:'#3b82f6'},
  indexing: {label:'Indexing…', pct:85,  fill:'#a78bfa'},
  indexed:  {label:'Indexed ✓', pct:100, fill:'#22c55e'},
  error:    {label:'Error',     pct:100, fill:'#ef4444'},
};

async function handleFileUpload(files) {
  if (!files || !files.length) return;
  const status = document.getElementById('upload-status');
  status.style.display = 'block';
  status.textContent = `Uploading ${files.length} file(s)…`;

  const fd = new FormData();
  for (const f of files) fd.append('files', f);

  try {
    const resp = await apiFetch('/api/upload', {method:'POST', body: fd});
    const data = await resp.json();
    status.textContent = data.status || 'Upload complete';
    if (!resp.ok) return;

    // Add file items to the recent list
    const list = document.getElementById('recent-attachments-list');
    list.querySelectorAll('[data-placeholder]').forEach(el => el.remove());

    for (let i = 0; i < files.length; i++) {
      const f = files[i];
      const uid = data.upload_ids ? data.upload_ids[i] : null;
      const itemId = 'file-' + (uid || i);
      const div = document.createElement('div');
      div.className = 'file-item';
      div.id = itemId;
      div.innerHTML = `
        <div class="file-icon">📄</div>
        <div class="file-info">
          <div class="file-name">${escapeAttr(f.name)}</div>
          <div class="file-size">${fmtSize(f.size)}</div>
          <div class="file-progress-bar"><div class="file-progress-fill" id="prog-${uid}" style="width:10%;background:#6b7280"></div></div>
        </div>
        <div id="stage-${uid}" class="file-status-uploading">Queued</div>`;
      list.prepend(div);

      if (uid) pollUploadStatus(uid);
    }
  } catch(e) {
    status.textContent = '❌ Upload failed: ' + e.message;
  }
}

async function pollUploadStatus(uid) {
  const maxAttempts = 60;
  for (let i = 0; i < maxAttempts; i++) {
    await new Promise(r => setTimeout(r, 3000));
    try {
      const resp = await apiFetch('/api/upload-status/' + uid);
      if (!resp.ok) break;
      const data = await resp.json();
      const stage = data.stage || 'queued';
      const cfg = STAGE_CFG[stage] || STAGE_CFG.queued;
      const stageEl = document.getElementById('stage-' + uid);
      const progEl  = document.getElementById('prog-' + uid);
      if (stageEl) stageEl.textContent = cfg.label;
      if (progEl)  { progEl.style.width = cfg.pct + '%'; progEl.style.background = cfg.fill; }
      if (stage === 'indexed' || stage === 'error') {
        if (stage === 'indexed') refreshDbPanelAfterUpload();
        break;
      }
    } catch(e) { break; }
  }
}

// ── Sessions Panel ─────────────────────────────────────────────────────────
async function openSessionsPanel() {
  document.getElementById('sessions-modal').classList.add('open');
  const body = document.getElementById('sessions-body');
  body.innerHTML = '<div style="color:#9ca3af;font-size:13px;">Loading…</div>';
  try {
    const resp = await apiFetch('/api/session-info');
    const data = await resp.json();
    if (data.error) { body.innerHTML = `<div style="color:#f87171;">${data.error}</div>`; return; }
    const logs = data.logs || {};
    const uploads = logs.uploads || [];
    const queries = logs.queries || [];
    const chains = logs.active_chains || [];
    const topics = (data.topics || {}).topics || [];
    body.innerHTML = `
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:12px;">
        <div class="status-card blue" style="flex-direction:column;align-items:flex-start;">
          <div class="status-main">Session ID</div>
          <div class="status-sub" style="word-break:break-all;">${data.session_id}</div>
        </div>
        <div class="status-card purple" style="flex-direction:column;align-items:flex-start;">
          <div class="status-main">Active Indexes</div>
          <div class="status-sub">${chains.length} chain(s)</div>
        </div>
      </div>
      <div class="recent-title">Topics (${topics.length})</div>
      <div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px;">
        ${topics.length ? topics.map(t=>`<span style="background:rgba(124,58,237,0.1);border:1px solid rgba(124,58,237,0.2);border-radius:6px;padding:3px 10px;font-size:12px;color:#a78bfa;">${t}</span>`).join('') : '<span style="color:#6b7280;font-size:12px;">No topics</span>'}
      </div>
      <div class="recent-title">Uploads (${uploads.length})</div>
      ${uploads.map(u=>`<div class="file-item"><div class="file-icon">📄</div><div class="file-info"><div class="file-name">${u.filename}</div><div class="file-size">${u.file_type} · ${u.topic||'general'} · ${(u.timestamp||'').slice(0,19).replace('T',' ')}</div></div><div class="file-status-indexed">✓ Uploaded</div></div>`).join('')||'<div style="color:#6b7280;font-size:12px;padding:8px 0;">No uploads yet</div>'}
      <div class="recent-title" style="margin-top:12px;">Recent Queries (${queries.length})</div>
      ${queries.slice(-5).reverse().map(q=>`<div class="file-item" style="flex-direction:column;align-items:flex-start;"><div style="font-size:13px;color:#e5e7eb;">${q.query}</div><div style="font-size:11px;color:#6b7280;margin-top:4px;">${q.model_used} · ${q.results_count} chunks · ${(q.timestamp||'').slice(0,19).replace('T',' ')}</div></div>`).join('')||'<div style="color:#6b7280;font-size:12px;">No queries yet</div>'}
    `;
  } catch(e) {
    body.innerHTML = `<div style="color:#f87171;">Error: ${e.message}</div>`;
  }
}
function closeSessionsPanel(e) {
  if (!e || e.target === document.getElementById('sessions-modal'))
    document.getElementById('sessions-modal').classList.remove('open');
}

// ── Reset ──────────────────────────────────────────────────────────────────
async function resetVectorStore() {
  if (!confirm('Delete all of YOUR indexed documents? This cannot be undone.')) return;
  try {
    const resp = await apiFetch('/api/reset', {method:'POST'});
    const data = await resp.json();
    appendMessage('assistant', '🔄 ' + (data.status || 'Your documents were deleted.'), {});
    loadDbFiles();
  } catch(e) {
    appendMessage('assistant', '❌ Reset failed: ' + e.message, {});
  }
}

// ── Chat messages ──────────────────────────────────────────────────────────
function appendMessage(role, content, meta) {
  const container = document.getElementById('messages');
  const time = new Date().toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'});
  if (role === 'user') {
    container.insertAdjacentHTML('beforeend', `
      <div class="msg-row-user">
        <div class="msg-user-bubble">
          <div class="msg-user-text">${escapeHtml(content)}</div>
          <div class="msg-user-time">${time}</div>
        </div>
      </div>`);
  } else {
    const domainTag = selectedDomain !== 'General' ? `<span class="domain-tag">🎯 ${selectedDomain}</span>` : '';
    const agentTag  = (meta && meta.agent_mode) ? '<span class="domain-tag" style="background:rgba(249,115,22,0.1);border-color:rgba(249,115,22,0.2);color:#fb923c;">⚡ ReAct Agent</span>' : '';
    container.insertAdjacentHTML('beforeend', `
      <div class="msg-row-assistant">
        <div class="msg-assistant">
          <div class="msg-assistant-inner">
            <div class="bot-avatar"><img src="/static/img/logo.png" style="width:44px;height:44px;object-fit:cover;border-radius:12px;display:block;" alt="AI"></div>
            <div class="msg-content">
              <div class="msg-text">${escapeHtml(content)}</div>
              <div class="msg-footer">
                <span class="msg-time">${time}</span>
                ${domainTag}
                ${agentTag}
              </div>
            </div>
          </div>
        </div>
      </div>`);
  }
  container.scrollTop = container.scrollHeight;
}

function showTyping() {
  const container = document.getElementById('messages');
  const agentMode = document.getElementById('toggle-agentmode')?.classList.contains('on');
  const label = agentMode
    ? `⚡ ReAct Agent [${selectedDomain}] reasoning…`
    : `${selectedDomain !== 'General' ? `[${selectedDomain} expert]` : 'AI'} is thinking…`;
  container.insertAdjacentHTML('beforeend', `
    <div class="msg-row-assistant" id="typing-row">
      <div class="typing-indicator">
        <div class="spinner"></div>
        <div class="typing-text">${label}</div>
      </div>
    </div>`);
  container.scrollTop = container.scrollHeight;
}
function removeTyping() {
  const el = document.getElementById('typing-row');
  if (el) el.remove();
}

function escapeHtml(t) {
  return t.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')
           .replace(/"/g,'&quot;').replace(/\n/g,'<br>');
}

// ── Send message ───────────────────────────────────────────────────────────
async function sendMessage() {
  const input = document.getElementById('message-input');
  const query = input.value.trim();
  if (!query) return;

  input.value = '';
  input.style.height = 'auto';
  appendMessage('user', query);
  showTyping();

  // Collect settings
  const topK           = parseInt(document.getElementById('topk-slider')?.value || '8');
  const useReranker    = document.getElementById('toggle-reranker')?.classList.contains('on') || false;
  const useQR          = document.getElementById('toggle-queryrewriter')?.classList.contains('on') || false;
  const agentMode      = document.getElementById('toggle-agentmode')?.classList.contains('on') || false;

  const contentTypes = ['text','image','audio','video'].filter(ct => {
    const el = document.getElementById('ct-' + ct);
    return el ? el.checked : true;
  });

  const payload = {
    query,
    model_name:         selectedModelId || null,
    domain:             selectedDomain,
    top_k:              topK,
    use_reranker:       useReranker,
    use_query_rewriter: useQR,
    agent_mode:         agentMode,
    content_types:      contentTypes,
  };

  try {
    const resp = await apiFetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    removeTyping();
    if (data.error) {
      appendMessage('assistant', '❌ Error: ' + data.error, {agent_mode: agentMode});
    } else {
      appendMessage('assistant', data.answer || 'No response received.', {agent_mode: agentMode});
    }
  } catch(err) {
    removeTyping();
    appendMessage('assistant', '❌ Connection error: ' + err.message, {agent_mode: false});
  }
}

// ═══════════════════════════════════════════════════════════════════
//  SUPPORT MODAL — Call Support (twili.py backend)
// ═══════════════════════════════════════════════════════════════════

function openSupportModal() {
  document.getElementById('support-modal').classList.add('open');
  // Auto-focus the phone input immediately — no extra click needed
  setTimeout(() => {
    const inp = document.getElementById('sp-phone-input');
    if (inp) { inp.focus(); inp.value = ''; }
  }, 120);
  // Reset status + waves on each open
  const msg = document.getElementById('sp-status-msg');
  if (msg) { msg.className = 'sp-status-msg'; msg.innerHTML = ''; }
  const waves = document.getElementById('sp-calling-waves');
  if (waves) waves.classList.remove('sp-visible');
  const btn = document.getElementById('sp-call-btn');
  if (btn) btn.disabled = false;
}
function closeSupportModal() {
  document.getElementById('support-modal').classList.remove('open');
}

// Close on backdrop click — deferred so the modal div exists in DOM first
document.addEventListener('DOMContentLoaded', function() {
  var modal = document.getElementById('support-modal');
  if (modal) modal.addEventListener('click', function(e) {
    if (e.target === this) closeSupportModal();
  });
});

function spFormatPhone(input) {
  let v = input.value;
  let hasPlus = v.startsWith('+');
  let digits = v.replace(/\D/g, '');
  if (hasPlus) {
    if (digits.startsWith('91') && digits.length <= 12) {
      let local = digits.slice(2);
      let f = '+91';
      if (local.length > 0) f += ' ' + local.slice(0, 5);
      if (local.length >= 6) f += ' ' + local.slice(5, 10);
      input.value = f;
    } else {
      input.value = '+' + digits;
    }
  } else {
    if (digits.length <= 10) {
      let f = '';
      if (digits.length > 0) f = digits.slice(0, 5);
      if (digits.length >= 6) f += ' ' + digits.slice(5, 10);
      input.value = f;
    } else {
      input.value = digits;
    }
  }
}

function spGetRaw(formatted) {
  const d = formatted.replace(/\D/g, '');
  if (formatted.trim().startsWith('+')) return '+' + d;
  if (d.length === 10) return '+91' + d;
  if (d.length === 12 && d.startsWith('91')) return '+' + d;
  return '+' + d;
}

function spShowStatus(type, msg) {
  const el = document.getElementById('sp-status-msg');
  el.className = `sp-status-msg sp-${type} sp-visible`;
  el.innerHTML = msg;
}

async function spInitiateCall() {
  const phoneVal = document.getElementById('sp-phone-input').value;
  const callBtn  = document.getElementById('sp-call-btn');
  const waves    = document.getElementById('sp-calling-waves');

  if (!phoneVal || phoneVal.replace(/\D/g, '').length < 10) {
    spShowStatus('error', '⚠ Please enter a valid phone number'); return;
  }

  const phone = spGetRaw(phoneVal);
  callBtn.disabled = true;
  spShowStatus('loading', `<span class="sp-spinner"></span>Connecting to ${phone}…`);

  try {
    const res  = await apiFetch('/api/call-support', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ phone_number: phone })
    });
    const data = await res.json();
    if (data.success) {
      spShowStatus('success', `✓ Call placed! Your phone (${phone}) will ring shortly.<br/><small style="opacity:.7">Call SID: ${data.call_sid}</small>`);
      waves.classList.add('sp-visible');
      setTimeout(() => { waves.classList.remove('sp-visible'); callBtn.disabled = false; }, 20000);
    } else {
      spShowStatus('error', '✕ ' + (data.error || 'Call failed. Is the support server running?'));
      callBtn.disabled = false;
    }
  } catch (err) {
    spShowStatus('error', `✕ Support service unavailable.<br/><small style="opacity:.7">${err.message}</small>`);
    callBtn.disabled = false;
  }
}

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    closeSupportModal();
    document.getElementById('model-dropdown').classList.remove('open');
    modelDropdownOpen = false;
  }
  // Enter key submits if phone input is focused
  if (e.key === 'Enter' &&
      document.activeElement === document.getElementById('sp-phone-input')) {
    spInitiateCall();
  }
});
