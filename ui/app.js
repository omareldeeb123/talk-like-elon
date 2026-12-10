// Talk Like Elon UI - calls POST {API_URL}/chat and shows the answer and latency_ms.
const API = (window.API_URL || "").replace(/\/+$/, "");
const $ = (id) => document.getElementById(id);
$("api-url").textContent = API || "(not set - edit ui/config.js)";
$("temperature").addEventListener("input", (e) => ($("temp-out").textContent = e.target.value));

function showError(title, detail) {
  $("result").hidden = true;
  $("error").hidden = false;
  $("error").innerHTML = "";
  const h = document.createElement("strong");
  h.textContent = title;
  const p = document.createElement("p");
  p.textContent = detail;
  $("error").append(h, p);
}

async function checkHealth() {
  const pill = $("health");
  try {
    const r = await fetch(`${API}/health`, { signal: AbortSignal.timeout(15000) });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const h = await r.json();
    pill.textContent = `online · ${h.model} · ${h.quantization}`;
    pill.className = "pill ok";
  } catch (e) {
    pill.textContent = "API not reachable";
    pill.className = "pill bad";
  }
}

function formatApiError(status, body) {
  if (status === 422 && body && Array.isArray(body.detail)) {
    return body.detail.map((d) => `${(d.loc || []).slice(1).join(".") || "request"}: ${d.msg}`).join("\n");
  }
  if (body && body.detail) return typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
  return "The server returned an error without details.";
}

$("ask").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const question = $("question").value;
  const payload = {
    question,
    max_new_tokens: Number($("max_new_tokens").value),
    temperature: Number($("temperature").value),
  };
  const btn = $("send");
  btn.disabled = true;
  btn.textContent = "Thinking…";
  $("error").hidden = true;
  try {
    let r;
    try {
      r = await fetch(`${API}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: AbortSignal.timeout(300000),
      });
    } catch (e) {
      const why = e.name === "TimeoutError" ? "The request timed out after 5 minutes." : e.message;
      showError("API not reachable",
        `Could not reach ${API}/chat (${why}). Check that the Codespace is running, that port 8000 is public, and that ui/config.js has the right URL.`);
      $("health").textContent = "API not reachable";
      $("health").className = "pill bad";
      return;
    }
    let body = null;
    try { body = await r.json(); } catch (_) { /* non-JSON error page */ }
    if (!r.ok) {
      showError(`API error ${r.status}`, formatApiError(r.status, body));
      return;
    }
    $("shown-question").textContent = question;
    $("answer").textContent = body.answer;
    $("latency").textContent = body.latency_ms;
    $("settings").textContent = ` · max_new_tokens ${payload.max_new_tokens} · temperature ${payload.temperature}`;
    $("result").hidden = false;
  } finally {
    btn.disabled = false;
    btn.textContent = "Ask";
  }
});

checkHealth();
