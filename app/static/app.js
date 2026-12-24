// Sekme geçişleri
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

// Hızlı örnek butonları
document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    const input = document.getElementById("urlInput");
    input.value = chip.dataset.url;
    document.getElementById("predictForm").dispatchEvent(new Event("submit"));
  });
});

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function renderResult(data) {
  const card = document.getElementById("resultCard");
  const badge = document.getElementById("verdictBadge");
  const urlEl = document.getElementById("resultUrl");
  const probEl = document.getElementById("phishingProb");
  const riskEl = document.getElementById("riskLevel");
  const bar = document.getElementById("riskBar");

  card.classList.remove("hidden");
  badge.textContent = data.label_tr;
  badge.className = `verdict-badge ${data.prediction}`;
  urlEl.textContent = data.url;
  probEl.textContent = `%${data.phishing_probability.toFixed(1)}`;
  riskEl.textContent = `Risk Seviyesi: ${data.risk_level}`;

  bar.style.width = `${Math.max(4, data.phishing_probability)}%`;
  if (data.phishing_probability >= 70) {
    bar.style.background = "#ef4444";
    probEl.style.color = "#f87171";
  } else if (data.phishing_probability >= 40) {
    bar.style.background = "#f59e0b";
    probEl.style.color = "#fbbf24";
  } else {
    bar.style.background = "#22c55e";
    probEl.style.color = "#4ade80";
  }

  // Sinyaller
  const signalsList = document.getElementById("signalsList");
  signalsList.innerHTML = data.signals
    .map(
      (s) => `
      <li class="signal-item ${escapeHtml(s.type)}">
        <div class="signal-title">${escapeHtml(s.title)}</div>
        <div class="signal-detail">${escapeHtml(s.detail)}</div>
      </li>
    `
    )
    .join("");

  // Özellikler
  const featuresGrid = document.getElementById("featuresGrid");
  featuresGrid.innerHTML = Object.entries(data.features)
    .map(
      ([k, v]) => `
      <div class="feature-pill">
        <span>${escapeHtml(k)}</span>
        <span>${escapeHtml(v)}</span>
      </div>
    `
    )
    .join("");
}

// Tekil tahmin
document.getElementById("predictForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const url = document.getElementById("urlInput").value.trim();
  const btn = document.getElementById("analyzeBtn");
  const errBox = document.getElementById("errorBox");
  errBox.classList.add("hidden");

  if (!url) return;
  btn.disabled = true;
  btn.textContent = "Analiz ediliyor...";

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Tahmin sırasında hata oluştu.");
    }
    renderResult(data);
  } catch (err) {
    errBox.textContent = err.message;
    errBox.classList.remove("hidden");
  } finally {
    btn.disabled = false;
    btn.textContent = "Analiz Et";
  }
});

// Toplu tahmin
document.getElementById("batchBtn").addEventListener("click", async () => {
  const raw = document.getElementById("batchInput").value;
  const urls = raw
    .split("\n")
    .map((u) => u.trim())
    .filter(Boolean);
  const summaryEl = document.getElementById("batchSummary");
  const wrap = document.getElementById("batchResultsWrap");
  const tbody = document.getElementById("batchTableBody");

  if (urls.length === 0) {
    summaryEl.textContent = "Lütfen en az bir URL girin.";
    return;
  }

  summaryEl.textContent = "Analiz ediliyor...";
  try {
    const res = await fetch("/api/predict/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ urls }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Toplu analiz başarısız.");

    summaryEl.textContent = `Toplam ${data.total} URL: ${data.safe_count} Güvenli, ${data.phishing_count} Phishing`;
    tbody.innerHTML = data.results
      .map(
        (r) => `
        <tr>
          <td style="font-family:monospace;word-break:break-all;">${escapeHtml(r.url)}</td>
          <td><span class="verdict-badge ${r.prediction}" style="margin:0;font-size:0.78rem;">${escapeHtml(r.label_tr)}</span></td>
          <td>%${r.phishing_probability.toFixed(1)}</td>
          <td>${escapeHtml(r.risk_level)}</td>
        </tr>
      `
      )
      .join("");
    wrap.classList.remove("hidden");
  } catch (err) {
    summaryEl.textContent = err.message;
  }
});

// Model metriklerini yükle
async function loadMetrics() {
  const pill = document.getElementById("activeModelPill");
  try {
    const res = await fetch("/api/metrics");
    if (!res.ok) {
      pill.textContent = "Model henüz eğitilmedi";
      return;
    }
    const data = await res.json();
    pill.textContent = `Aktif Model: ${data.best_model}`;

    const ds = data.dataset_stats;
    document.getElementById("datasetStatsGrid").innerHTML = `
      <div class="stat-card">
        <div class="stat-label">Ham Kaggle Veri Seti</div>
        <div class="stat-value">${ds.raw_rows.toLocaleString("tr-TR")}</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Temiz Benzersiz URL</div>
        <div class="stat-value">${ds.cleaned_total_rows.toLocaleString("tr-TR")}</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Eğitim / Test Ayrımı</div>
        <div class="stat-value">${ds.train_rows.toLocaleString("tr-TR")} / ${ds.test_rows.toLocaleString("tr-TR")}</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Phishing Sınıf Oranı</div>
        <div class="stat-value">%${ds.phishing_ratio_pct}</div>
      </div>
    `;

    const tbody = document.getElementById("metricsTableBody");
    tbody.innerHTML = data.models
      .map((m) => {
        const isBest = m.name === data.best_model;
        const paramsStr = Object.entries(m.best_params)
          .map(([k, v]) => `${k}=${v ?? "None"}`)
          .join(", ");
        return `
          <tr class="${isBest ? "best-row" : ""}">
            <td><strong>${escapeHtml(m.name)}</strong>${isBest ? '<span class="best-tag">EN İYİ</span>' : ""}</td>
            <td>${escapeHtml(m.family)}</td>
            <td>${escapeHtml(m.search_type)}</td>
            <td>${m.cv_best_f1.toFixed(4)}</td>
            <td>${m.accuracy.toFixed(4)}</td>
            <td>${m.precision.toFixed(4)}</td>
            <td>${m.recall.toFixed(4)}</td>
            <td><strong>${m.f1.toFixed(4)}</strong></td>
            <td><strong>${m.roc_auc.toFixed(4)}</strong></td>
            <td><code>${escapeHtml(paramsStr)}</code></td>
          </tr>
        `;
      })
      .join("");
  } catch {
    pill.textContent = "API bağlantısı bekleniyor";
  }
}

loadMetrics();
