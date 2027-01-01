"use strict";
const $ = (id) => document.getElementById(id);
const fmt = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v)) ? "—" : Number(v).toFixed(d);

/* ------------------------------------------------------------ header info */
async function loadHeader() {
  try {
    const [model, system] = await Promise.all([
      fetch("/api/model").then(r => r.json()),
      fetch("/api/system").then(r => r.json()),
    ]);
    $("engineBadge").textContent =
      `engine: ${model.model_id} · ${model.precision} · ${model.device} · ${model.parameters_millions}M params · ${model.weight_mb} MB weights`;
    $("systemChips").innerHTML = [
      ["model", model.model_id], ["precision", model.precision],
      ["device", model.device], ["torch", system.torch || "—"],
      ["threads", system.torch_threads ?? "—"], ["RAM", system.ram_total_gb ? system.ram_total_gb + " GB" : "—"],
      ["KV cache", model.kv_cache_kb_per_token + " KB/token"],
    ].map(([k, v]) => `<span class="chip">${k} <b>${v}</b></span>`).join("");
  } catch (e) {
    $("systemChips").innerHTML = `<span class="chip">API unreachable: ${e.message}</span>`;
  }
}

/* --------------------------------------------------------------- controls */
for (const [input, out, digits] of [["maxTokens", "maxTokensOut", 0],
                                    ["temperature", "tempOut", 2],
                                    ["topP", "topPOut", 2]]) {
  $(input).addEventListener("input", () => { $(out).textContent = fmt($(input).value, digits); });
}

/* -------------------------------------------------------------- streaming */
let stepTimes = [];
function drawSpark() {
  const canvas = $("spark"), ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  if (!stepTimes.length) return;
  const max = Math.max(...stepTimes) * 1.15;
  const bw = Math.max(2, w / Math.max(stepTimes.length, 24));
  stepTimes.forEach((ms, i) => {
    const bh = Math.max(2, (ms / max) * (h - 18));
    ctx.fillStyle = i === 0 ? "#4cc2ff" : "#ff8a3d";
    ctx.fillRect(i * bw + 1, h - bh, bw - 2, bh);
  });
  ctx.fillStyle = "#93a1bb"; ctx.font = "11px system-ui";
  ctx.fillText(`max ${fmt(Math.max(...stepTimes), 0)} ms`, 6, 12);
}

async function generate() {
  const btn = $("generateBtn");
  btn.disabled = true; btn.textContent = "Generating…";
  stepTimes = []; drawSpark();
  const prompt = $("prompt").value;
  const out = $("output");
  out.innerHTML = `<span class="prompt-echo"></span><span class="gen"></span><span class="cursor"></span>`;
  out.querySelector(".prompt-echo").textContent = prompt;
  const genEl = out.querySelector(".gen");
  let tokens = 0, firstAt = null;
  try {
    const resp = await fetch("/api/generate/stream", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt,
        max_new_tokens: Number($("maxTokens").value),
        temperature: Number($("temperature").value),
        top_p: Number($("topP").value),
        use_cache: $("useCache").checked,
      }),
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const reader = resp.body.getReader(), decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n"); buffer = lines.pop();
      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const event = JSON.parse(line.slice(6));
        if (event.type === "token") {
          tokens++;
          genEl.textContent += event.text;
          stepTimes.push(event.step_ms); drawSpark();
          if (firstAt === null) { firstAt = event.elapsed_ms; $("statTtft").textContent = fmt(firstAt, 0); }
          const span = (event.elapsed_ms - firstAt) / 1000;
          $("liveTps").textContent = span > 0 ? fmt((tokens - 1) / span, 1) : "0.0";
          $("statTokens").textContent = tokens;
        } else if (event.type === "done") {
          $("statTtft").textContent = fmt(event.ttft_ms, 0);
          $("statTps").textContent = fmt(event.decode_tokens_per_sec, 1);
          $("liveTps").textContent = fmt(event.decode_tokens_per_sec, 1);
          $("statTotal").textContent = fmt(event.total_ms, 0);
          $("statTokens").textContent = event.generated_tokens;
          $("statCache").textContent = event.use_cache ? "on" : "off";
          const decodeSteps = stepTimes.slice(1);
          $("statPerToken").textContent = decodeSteps.length
            ? fmt(decodeSteps.reduce((a, b) => a + b, 0) / decodeSteps.length, 1) : "—";
        } else if (event.type === "error") {
          genEl.textContent += `\n[error: ${event.message}]`;
        }
      }
    }
  } catch (e) {
    genEl.textContent += `\n[request failed: ${e.message}]`;
  } finally {
    out.querySelector(".cursor")?.remove();
    btn.disabled = false; btn.textContent = "Generate ▸";
  }
}
$("generateBtn").addEventListener("click", generate);

/* ----------------------------------------------------------------- charts */
function barChart(canvasId, labels, series) {
  // series: [{name, color, values:[...]}] grouped bars, value labels on top
  const canvas = $(canvasId);
  const dpr = window.devicePixelRatio || 1;
  const cssW = canvas.clientWidth || canvas.parentElement.clientWidth - 28;
  const cssH = 240;
  canvas.width = cssW * dpr; canvas.height = cssH * dpr;
  canvas.style.height = cssH + "px";
  const ctx = canvas.getContext("2d"); ctx.scale(dpr, dpr);
  const padL = 8, padB = 46, padT = 26;
  const plotW = cssW - padL * 2, plotH = cssH - padB - padT;
  const max = Math.max(...series.flatMap(s => s.values.filter(v => v != null)), 1) * 1.18;
  ctx.strokeStyle = "#232c42"; ctx.beginPath();
  ctx.moveTo(padL, padT + plotH); ctx.lineTo(padL + plotW, padT + plotH); ctx.stroke();
  const groupW = plotW / labels.length;
  const barW = Math.min(44, (groupW * 0.72) / series.length);
  labels.forEach((label, i) => {
    series.forEach((s, j) => {
      const v = s.values[i]; if (v == null) return;
      const bh = (v / max) * plotH;
      const x = padL + i * groupW + groupW / 2 - (barW * series.length) / 2 + j * barW;
      ctx.fillStyle = s.color;
      ctx.beginPath(); ctx.roundRect(x, padT + plotH - bh, barW - 3, bh, [4, 4, 0, 0]); ctx.fill();
      ctx.fillStyle = "#e6ebf5"; ctx.font = "600 11px system-ui"; ctx.textAlign = "center";
      ctx.fillText(fmt(v, v < 10 ? 2 : v < 100 ? 1 : 0), x + barW / 2, padT + plotH - bh - 5);
    });
    ctx.fillStyle = "#93a1bb"; ctx.font = "11px system-ui"; ctx.textAlign = "center";
    const words = String(label).split(" ");
    let line = "", lines = [];
    for (const word of words) {
      if ((line + " " + word).trim().length > 16) { lines.push(line.trim()); line = word; }
      else line += " " + word;
    }
    lines.push(line.trim());
    lines.slice(0, 3).forEach((ln, k) =>
      ctx.fillText(ln, padL + i * groupW + groupW / 2, padT + plotH + 15 + k * 13));
  });
  if (series.length > 1) {
    let x = padL;
    ctx.textAlign = "left"; ctx.font = "11.5px system-ui";
    for (const s of series) {
      ctx.fillStyle = s.color; ctx.fillRect(x, 4, 11, 11);
      ctx.fillStyle = "#c6d0e4"; ctx.fillText(s.name, x + 15, 14);
      x += 15 + ctx.measureText(s.name).width + 18;
    }
  }
}

const COLORS = ["#ff8a3d", "#4cc2ff", "#3ddc97", "#c792ff", "#ffd23d", "#ff6b6b"];
const shortName = (c) => c.name.replace(" · KV cache on", " +KV").replace(" · KV cache off", " no-KV");

function renderBenchmark(report) {
  const sys = report.system || {};
  $("benchMeta").textContent =
    `${report.model_id} on ${report.device} · ${report.mode} mode · generated ${report.generated_at} · ` +
    `${sys.platform || ""} · torch ${sys.torch || "?"} · ${sys.torch_threads || "?"} threads · ` +
    `benchmark wall time ${report.benchmark_wall_seconds}s. ` +
    `Method: ${report.methodology.decoding}, ${report.methodology.runs_per_configuration} runs/config, ` +
    `${report.methodology.max_new_tokens} new tokens, warm-up excluded.`;

  const configs = report.configurations.filter(c => !c.error);
  barChart("chartTps", configs.map(shortName),
    [{ name: "decode tok/s", color: COLORS[0], values: configs.map(c => c.decode_tokens_per_sec.mean) }]);
  barChart("chartTtft", configs.map(shortName),
    [{ name: "TTFT ms", color: COLORS[1], values: configs.map(c => c.ttft_ms.mean) }]);
  const byPrecision = configs.filter(c => c.use_cache);
  barChart("chartMem", byPrecision.map(c => shortName(c).replace(" +KV", "")),
    [{ name: "weight MB", color: COLORS[2], values: byPrecision.map(c => c.weight_mb) }]);
  barChart("chartPpl", byPrecision.map(c => shortName(c).replace(" +KV", "")),
    [{ name: "perplexity", color: COLORS[3], values: byPrecision.map(c => c.perplexity) }]);

  const batch = report.batching || [];
  barChart("chartBatch", batch.map(b => "batch " + b.batch_size), [
    { name: "aggregate tok/s", color: COLORS[0], values: batch.map(b => b.aggregate_tokens_per_sec.mean) },
    { name: "per-sequence tok/s", color: COLORS[1], values: batch.map(b => b.per_sequence_tokens_per_sec.mean) },
  ]);

  const ctxRows = report.context_scaling || [];
  const ctxLens = [...new Set(ctxRows.map(r => r.prompt_tokens))];
  barChart("chartCtx", ctxLens.map(n => n + " tok prompt"), [
    { name: "KV cache on", color: COLORS[2],
      values: ctxLens.map(n => ctxRows.find(r => r.prompt_tokens === n && r.use_cache)?.per_token_ms.mean) },
    { name: "KV cache off", color: COLORS[5],
      values: ctxLens.map(n => ctxRows.find(r => r.prompt_tokens === n && !r.use_cache)?.per_token_ms.mean) },
  ]);

  const triple = (s) => s ? `${fmt(s.mean)} · ${fmt(s.p50)} · ${fmt(s.p95)}` : "—";
  $("configTable").innerHTML =
    `<tr><th>Configuration</th><th>Decode tok/s</th><th>TTFT ms</th><th>ms/token</th>
     <th>Weights MB</th><th>RSS MB</th><th>Perplexity</th><th>Load ms</th></tr>` +
    report.configurations.map(c => c.error
      ? `<tr><td>${c.name}</td><td colspan="7">failed: ${c.error}</td></tr>`
      : `<tr><td>${c.name}</td><td>${triple(c.decode_tokens_per_sec)}</td><td>${triple(c.ttft_ms)}</td>
         <td>${triple(c.per_token_ms)}</td><td>${fmt(c.weight_mb)}</td><td>${fmt(c.rss_after_load_mb, 0)}</td>
         <td>${fmt(c.perplexity, 2)}</td><td>${fmt(c.load_ms, 0)}</td></tr>`).join("");

  $("batchTable").innerHTML =
    `<tr><th>Batch size</th><th>Aggregate tok/s</th><th>Per-sequence tok/s</th>
     <th>TTFT ms</th><th>ms/step</th><th>Total ms</th></tr>` +
    batch.map(b => `<tr><td>${b.batch_size}</td><td>${triple(b.aggregate_tokens_per_sec)}</td>
      <td>${triple(b.per_sequence_tokens_per_sec)}</td><td>${triple(b.ttft_ms)}</td>
      <td>${triple(b.per_step_ms)}</td><td>${triple(b.total_ms)}</td></tr>`).join("");

  $("ctxTable").innerHTML =
    `<tr><th>Prompt tokens</th><th>KV cache</th><th>Cache size MB</th><th>TTFT ms</th>
     <th>ms/token</th><th>Decode tok/s</th></tr>` +
    ctxRows.map(r => `<tr><td>${r.prompt_tokens}</td><td>${r.use_cache ? "on" : "off"}</td>
      <td>${fmt(r.kv_cache_mb_at_prompt, 2)}</td><td>${triple(r.ttft_ms)}</td>
      <td>${triple(r.per_token_ms)}</td><td>${triple(r.decode_tokens_per_sec)}</td></tr>`).join("");
}

async function loadBenchmark() {
  try {
    const resp = await fetch("/api/benchmark/results");
    if (!resp.ok) throw new Error((await resp.json()).detail || resp.status);
    renderBenchmark(await resp.json());
  } catch (e) {
    $("benchMeta").textContent = "No saved benchmark yet — " + e.message;
  }
}
$("reloadBench").addEventListener("click", loadBenchmark);
$("runBench").addEventListener("click", async () => {
  const btn = $("runBench");
  btn.disabled = true; btn.textContent = "Running… (CPU benchmark, be patient)";
  try {
    const resp = await fetch("/api/benchmark/run", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ quick: true }),
    });
    if (!resp.ok) throw new Error((await resp.json()).detail || resp.status);
    renderBenchmark(await resp.json());
  } catch (e) {
    $("benchMeta").textContent = "Benchmark failed: " + e.message;
  } finally {
    btn.disabled = false; btn.textContent = "Run quick benchmark";
  }
});

loadHeader();
loadBenchmark();
