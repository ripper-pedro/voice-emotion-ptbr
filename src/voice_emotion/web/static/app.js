/* Voice Emotion Lab — RipperBlog Monochrome Edition */

const state = {
  metricsData: null,
  activeCmView: "ptbr",
  recording: false,
  audioCtx: null,
  mediaStream: null,
  analyser: null,
  processor: null,
  pcmChunks: [],
  sampleRate: 48000,
  startTime: 0,
  timerInterval: null,
  rafId: null,
};

// Inferno-like colormap LUT (0..255 -> [r, g, b])
const COLORMAP = (() => {
  const stops = [
    [0.0, 2, 4, 15],
    [0.2, 40, 11, 84],
    [0.42, 120, 28, 109],
    [0.64, 187, 55, 84],
    [0.82, 249, 142, 9],
    [1.0, 252, 255, 164],
  ];
  const lut = new Array(256);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s0 = stops[0];
    let s1 = stops[stops.length - 1];
    for (let k = 0; k < stops.length - 1; k++) {
      if (t >= stops[k][0] && t <= stops[k + 1][0]) {
        s0 = stops[k];
        s1 = stops[k + 1];
        break;
      }
    }
    const f = s1[0] === s0[0] ? 0 : (t - s0[0]) / (s1[0] - s0[0]);
    lut[i] = [
      Math.round(s0[1] + f * (s1[1] - s0[1])),
      Math.round(s0[2] + f * (s1[2] - s0[2])),
      Math.round(s0[3] + f * (s1[3] - s0[3])),
    ];
  }
  return lut;
})();

function $(id) {
  return document.getElementById(id);
}

function showError(msg) {
  const el = $("error-banner");
  if (!msg) {
    el.classList.add("hidden");
    el.textContent = "";
    return;
  }
  el.textContent = msg;
  el.classList.remove("hidden");
}

/* ==================== Theme Toggle (RipperBlog style) ==================== */
$("theme-toggle").addEventListener("click", () => {
  const root = document.documentElement;
  const next = root.dataset.theme === "light" ? "dark" : "light";
  root.dataset.theme = next;
  try {
    localStorage.setItem("vel-theme", next);
  } catch (e) {}
});

/* ==================== Navigation Tabs ==================== */
document.querySelectorAll(".nav-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    const tab = btn.dataset.tab;
    document.querySelectorAll(".nav-tab").forEach((b) => b.classList.toggle("active", b === btn));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tab}`));
  });
});

document.querySelectorAll(".seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.activeCmView = btn.dataset.cm;
    document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    if (state.metricsData) renderConfusionMatrices(state.metricsData);
  });
});

/* ==================== Bootstrap Metadata ==================== */
async function loadAppMetadata() {
  try {
    const metricsRes = await fetch("/api/metrics");
    if (metricsRes.ok) {
      state.metricsData = await metricsRes.json();
      renderResultsTab(state.metricsData);
    }
  } catch (err) {
    showError(`Failed to load model metrics: ${err.message}`);
  }
}

/* ==================== PCM WAV Encoder ==================== */
function encodeWav(chunks, sampleRate) {
  let totalLen = 0;
  for (const c of chunks) totalLen += c.length;
  const merged = new Float32Array(totalLen);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.length;
  }

  const buffer = new ArrayBuffer(44 + merged.length * 2);
  const view = new DataView(buffer);
  const writeStr = (off, str) => {
    for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i));
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + merged.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, merged.length * 2, true);

  let idx = 44;
  for (let i = 0; i < merged.length; i++) {
    const s = Math.max(-1, Math.min(1, merged[i]));
    view.setInt16(idx, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    idx += 2;
  }
  return new Blob([view], { type: "audio/wav" });
}

/* ==================== Live Recording + Scrolling Spectrogram ==================== */
function drawScrollingSpectrogram() {
  if (!state.recording || !state.analyser) return;
  const canvas = $("live-spectrogram");
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;

  const bins = state.analyser.frequencyBinCount;
  const freqData = new Uint8Array(bins);
  state.analyser.getByteFrequencyData(freqData);

  const shift = 3;
  ctx.drawImage(canvas, shift, 0, w - shift, h, 0, 0, w - shift, h);

  const maxHz = 8000;
  const nyquist = state.sampleRate / 2;
  const usableBins = Math.max(16, Math.min(bins, Math.floor((maxHz / nyquist) * bins)));

  for (let y = 0; y < h; y++) {
    const normY = 1 - y / h;
    const binIdx = Math.min(usableBins - 1, Math.floor(Math.pow(normY, 1.65) * usableBins));
    const val = freqData[binIdx];
    const [r, g, b] = COLORMAP[val];
    ctx.fillStyle = `rgb(${r},${g},${b})`;
    ctx.fillRect(w - shift, y, shift, 1);
  }

  state.rafId = requestAnimationFrame(drawScrollingSpectrogram);
}

async function startRecording() {
  showError(null);
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    const audioCtx = new AudioCtx();
    const source = audioCtx.createMediaStreamSource(stream);
    const analyser = audioCtx.createAnalyser();
    analyser.fftSize = 1024;
    analyser.smoothingTimeConstant = 0.25;

    const processor = audioCtx.createScriptProcessor(4096, 1, 1);
    state.pcmChunks = [];
    processor.onaudioprocess = (evt) => {
      if (!state.recording) return;
      const input = evt.inputBuffer.getChannelData(0);
      state.pcmChunks.push(new Float32Array(input));
    };

    source.connect(analyser);
    analyser.connect(processor);
    processor.connect(audioCtx.destination);

    state.audioCtx = audioCtx;
    state.mediaStream = stream;
    state.analyser = analyser;
    state.processor = processor;
    state.sampleRate = audioCtx.sampleRate;
    state.recording = true;
    state.startTime = Date.now();

    const canvas = $("live-spectrogram");
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#07090e";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    $("live-overlay").classList.add("hidden");
    $("record-btn").classList.add("recording");
    $("record-status").textContent = "Recording... click again to analyse";

    state.timerInterval = setInterval(() => {
      const sec = (Date.now() - state.startTime) / 1000;
      const mm = String(Math.floor(sec / 60)).padStart(2, "0");
      const ss = String(Math.floor(sec % 60)).padStart(2, "0");
      $("record-timer").textContent = `${mm}:${ss}`;
      if (sec >= 8.0) stopRecording();
    }, 150);

    drawScrollingSpectrogram();
  } catch (err) {
    showError(`Could not access microphone: ${err.message}. You can also upload an audio file or test a corpus clip.`);
  }
}

async function stopRecording() {
  if (!state.recording) return;
  state.recording = false;
  clearInterval(state.timerInterval);
  cancelAnimationFrame(state.rafId);

  $("record-btn").classList.remove("recording");
  $("record-status").textContent = "Running CNN inference...";

  if (state.processor) state.processor.disconnect();
  if (state.analyser) state.analyser.disconnect();
  if (state.mediaStream) state.mediaStream.getTracks().forEach((t) => t.stop());
  if (state.audioCtx) await state.audioCtx.close();

  const wavBlob = encodeWav(state.pcmChunks, state.sampleRate);
  await sendAudioForPrediction(wavBlob, "recording.wav");
}

$("record-btn").addEventListener("click", () => {
  if (state.recording) stopRecording();
  else startRecording();
});

$("audio-upload").addEventListener("change", async (evt) => {
  const file = evt.target.files?.[0];
  if (!file) return;
  showError(null);
  $("record-status").textContent = `Analysing ${file.name}...`;
  await sendAudioForPrediction(file, file.name);
  evt.target.value = "";
});

$("sample-btn").addEventListener("click", async () => {
  showError(null);
  $("record-status").textContent = "Testing corpus clip...";
  try {
    const res = await fetch("/api/sample-predict");
    const payload = await res.json();
    if (!res.ok) throw new Error(payload.detail || "Prediction failed");
    $("audio-meta-bar").classList.remove("hidden");
    $("audio-playback").classList.add("hidden");
    const sb = $("sample-meta-badge");
    const info = payload.sample_info;
    sb.textContent = `Corpus clip: ${info.filename} (${info.corpus} · ${info.speaker_id}) — Ground truth: ${info.true_label}`;
    sb.classList.remove("hidden");
    renderPredictionResult(payload);
    $("record-status").textContent = "Analysis complete";
  } catch (err) {
    showError(err.message);
    $("record-status").textContent = "Ready to record";
  }
});

async function sendAudioForPrediction(blob, filename) {
  try {
    const url = URL.createObjectURL(blob);
    const player = $("audio-playback");
    player.src = url;
    player.classList.remove("hidden");
    $("sample-meta-badge").classList.add("hidden");
    $("audio-meta-bar").classList.remove("hidden");

    const form = new FormData();
    form.append("audio", blob, filename);

    const res = await fetch("/api/predict", { method: "POST", body: form });
    const payload = await res.json();
    if (!res.ok) throw new Error(payload.detail || "Failed to classify audio");

    renderPredictionResult(payload);
    $("record-status").textContent = "Analysis complete";
  } catch (err) {
    showError(err.message);
    $("record-status").textContent = "Ready to record";
  }
}

/* ==================== Render Predictions & Signal Plots ==================== */
function renderPredictionResult(data) {
  $("results-section").classList.remove("hidden");
  const f0Text = data.f0?.f0_mean_hz ? `Mean F0: ${data.f0.f0_mean_hz} Hz` : "F0: unvoiced";
  $("signal-summary").textContent = `Duration: ${data.duration_sec} s · Window: ${data.window_sec} s @ ${data.sample_rate / 1000} kHz · ${f0Text}`;

  const grid = $("predictions-grid");
  grid.innerHTML = "";

  data.predictions.forEach((pred) => {
    const card = document.createElement("div");
    card.className = "pred-card";
    const barsHtml = pred.scores
      .map(
        (s) => `
        <div class="prob-row">
          <span>${s.label}</span>
          <div class="prob-bar-track">
            <div class="prob-bar-fill" style="width:${s.percent}%; background:${s.color};"></div>
          </div>
          <span class="prob-pct">${s.percent.toFixed(1)}%</span>
        </div>
      `
      )
      .join("");

    card.innerHTML = `
      <div class="pred-card-head">
        <span class="pred-model-name">${pred.display_name}</span>
        <span class="pred-uar-pill">UAR ${pred.uar_pct != null ? pred.uar_pct.toFixed(1) + "%" : "--"}</span>
      </div>
      <div class="pred-winner">
        <span class="pred-winner-label" style="color:${pred.top_color};">${pred.top_label}</span>
        <span class="pred-winner-conf">${pred.confidence_pct.toFixed(1)}%</span>
      </div>
      <div>${barsHtml}</div>
    `;
    grid.appendChild(card);
  });

  drawWaveformAndF0(data.waveform, data.f0);
  drawLogMelSpectrogram(data.spectrogram);
}

function drawWaveformAndF0(wf, f0) {
  const canvas = $("waveform-canvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.fillStyle = "#07090e";
  ctx.fillRect(0, 0, w, h);

  ctx.strokeStyle = "rgba(255,255,255,0.1)";
  ctx.beginPath();
  ctx.moveTo(0, h / 2);
  ctx.lineTo(w, h / 2);
  ctx.stroke();

  const amps = wf.amplitudes || [];
  ctx.strokeStyle = "rgba(161,161,170,0.68)";
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  for (let i = 0; i < amps.length; i++) {
    const x = (i / Math.max(1, amps.length - 1)) * w;
    const y = h / 2 - amps[i] * (h * 0.42);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  const f0Vals = f0?.f0_hz || [];
  ctx.strokeStyle = "#fafafa";
  ctx.lineWidth = 2.2;
  let drawing = false;
  ctx.beginPath();
  for (let i = 0; i < f0Vals.length; i++) {
    const val = f0Vals[i];
    if (val == null) {
      drawing = false;
      continue;
    }
    const x = (i / Math.max(1, f0Vals.length - 1)) * w;
    const norm = Math.max(0, Math.min(1, (val - 65) / (450 - 65)));
    const y = h - 12 - norm * (h - 24);
    if (!drawing) {
      ctx.moveTo(x, y);
      drawing = true;
    } else {
      ctx.lineTo(x, y);
    }
  }
  ctx.stroke();

  $("f0-badge").textContent = f0?.f0_mean_hz
    ? `Mean F0: ${f0.f0_mean_hz} Hz (±${f0.f0_std_hz} Hz)`
    : "F0: unvoiced";
}

function drawLogMelSpectrogram(spec) {
  const canvas = $("mel-canvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  const values = spec.values || [];
  const nMels = spec.n_mels || values.length;
  const nFrames = spec.n_frames || (values[0] ? values[0].length : 0);
  const minDb = spec.min_db;
  const maxDb = spec.max_db;
  const span = Math.max(1e-3, maxDb - minDb);

  const cellW = w / Math.max(1, nFrames);
  const cellH = h / Math.max(1, nMels);

  for (let m = 0; m < nMels; m++) {
    const row = values[m];
    const y = h - (m + 1) * cellH;
    for (let t = 0; t < nFrames; t++) {
      const norm = Math.max(0, Math.min(1, (row[t] - minDb) / span));
      const [r, g, b] = COLORMAP[Math.round(norm * 255)];
      ctx.fillStyle = `rgb(${r},${g},${b})`;
      ctx.fillRect(t * cellW, y, Math.ceil(cellW + 0.5), Math.ceil(cellH + 0.5));
    }
  }
  const cleanMin = Math.round(minDb) || 0;
  const cleanMax = Math.round(maxDb) || 0;
  $("spec-range-badge").textContent = `${cleanMin} dB → ${cleanMax} dB`;
}

/* ==================== Unified Results & About Tab ==================== */
function formatParams(params) {
  const totalM = (params.total / 1e6).toFixed(2);
  if (params.trainable === params.total) {
    return `${totalM}M`;
  }
  const trainM = (params.trainable / 1e6).toFixed(2);
  return `${totalM}M <span class="muted">(${trainM}M fine-tuned)</span>`;
}

function renderResultsTab(metrics) {
  const cross = metrics.cross_dialect;
  const hasCross = Boolean(cross && cross.models);

  const entries = Object.entries(metrics.models).sort(
    (a, b) => b[1].oof_metrics.uar_pct - a[1].oof_metrics.uar_pct
  );

  let rows = "";
  entries.forEach(([key, info]) => {
    const uar = info.oof_metrics.uar_pct;
    const isBest = key === metrics.best_model;
    const crossInfo = hasCross ? cross.models[key] : null;
    rows += `
      <tr class="${isBest ? "best-row" : ""}">
        <td><strong>${info.display_name}</strong>${isBest ? " ★" : ""}<br><span class="muted">${info.subtitle}</span></td>
        <td>${formatParams(info.params)}</td>
        <td><strong>${uar.toFixed(1)}%</strong> <span class="muted">(± ${info.fold_uar_std_pct.toFixed(1)}%)</span></td>
        ${hasCross ? `<td><strong>${crossInfo ? crossInfo.uar_pct.toFixed(1) + "%" : "--"}</strong></td>` : ""}
      </tr>
    `;
  });

  $("stats-table-container").innerHTML = `
    <table>
      <thead>
        <tr>
          <th>CNN Architecture</th>
          <th>Parameters</th>
          <th>PT-BR UAR (4-fold unseen)</th>
          ${hasCross ? "<th>PT-PT UAR (zero-shot)</th>" : ""}
        </tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>
  `;

  const enNames = {
    anger: "Anger",
    happiness: "Happiness",
    sadness: "Sadness",
    neutral: "Neutral",
  };
  const shortHeaders = {
    scratch_cnn: "Scratch",
    transfer_resnet18: "ResNet-18",
    dilated_cnn: "Dilated",
  };

  let recallHtml = "<h3>Per-Class Recall · PT-BR (emoUERJ)</h3><table><thead><tr><th>Emotion</th>";
  entries.forEach(([k, m]) => {
    recallHtml += `<th>${shortHeaders[k] || m.display_name}</th>`;
  });
  recallHtml += "</tr></thead><tbody>";

  metrics.class_names.forEach((cls) => {
    recallHtml += `<tr><td><strong>${enNames[cls] || cls}</strong></td>`;
    entries.forEach(([, m]) => {
      const val = m.oof_metrics.per_class_recall[cls];
      recallHtml += `<td>${val != null ? val.toFixed(1) + "%" : "--"}</td>`;
    });
    recallHtml += "</tr>";
  });
  recallHtml += "</tbody></table>";
  $("per-class-recall-box").innerHTML = recallHtml;

  if (hasCross) {
    let crossHtml = "<h3>Cross-Dialect Breakdown · PT-BR → PT-PT</h3><table><thead><tr><th>Model</th><th>Overall</th><th>Sentences</th><th>Pseudo</th></tr></thead><tbody>";
    entries.forEach(([key, info]) => {
      const cm = cross.models[key];
      if (!cm) return;
      crossHtml += `
        <tr>
          <td><strong>${shortHeaders[key] || info.display_name}</strong></td>
          <td><strong>${cm.uar_pct.toFixed(1)}%</strong></td>
          <td>${cm.sentences_uar_pct.toFixed(1)}%</td>
          <td>${cm.pseudosentences_uar_pct.toFixed(1)}%</td>
        </tr>
      `;
    });
    crossHtml += `</tbody></table><p class="note">Evaluated zero-shot on ${cross.total_clips} European Portuguese clips (${cross.sentences_clips} real sentences + ${cross.pseudosentences_clips} meaningless pseudosentences, chance 25.0%). Matching accuracy on pseudosentences confirms prosody-driven classification.</p>`;
    $("cross-dialect-box").innerHTML = crossHtml;
  } else {
    $("cross-dialect-box").classList.add("hidden");
  }

  renderConfusionMatrices(metrics);
}

function renderConfusionMatrices(metrics) {
  const cmGrid = $("cm-grid");
  cmGrid.innerHTML = "";
  const cacheBust = `?v=${Date.now()}`;
  const showPtPt = state.activeCmView === "ptpt" && metrics.cross_dialect && metrics.cross_dialect.models;

  const entries = Object.entries(metrics.models).sort(
    (a, b) => b[1].oof_metrics.uar_pct - a[1].oof_metrics.uar_pct
  );

  entries.forEach(([key, info]) => {
    const src = showPtPt ? metrics.cross_dialect.models[key] : info;
    const uar = showPtPt ? src.uar_pct : info.oof_metrics.uar_pct;
    const plotName = src.confusion_plot;

    const card = document.createElement("div");
    card.className = "cm-card";
    card.innerHTML = `
      <div><strong>${info.display_name}</strong> · UAR ${uar.toFixed(1)}%</div>
      <img src="/api/plots/${encodeURIComponent(plotName)}${cacheBust}" alt="Confusion matrix for ${info.display_name}" />
    `;
    cmGrid.appendChild(card);
  });
}

loadAppMetadata();
