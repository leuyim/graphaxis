(() => {
  "use strict";
  const gaxEditor = document.getElementById("gax-editor");
  const demoSelect = document.getElementById("demo-select");
  const deviceSelect = document.getElementById("device-select");
  const sizeSelect = document.getElementById("size-select");
  const patchInput = document.getElementById("patch-input");
  const statusBar = document.getElementById("status-bar");
  const hwBadge = document.getElementById("hw-badge");
  const previewImg = document.getElementById("preview-img");
  const previewText = document.getElementById("preview-text");

  let demos = {};
  let lastResult = null;
  let currentView = "rgb";
  let streamCtrl = null;

  const abortStream = () => {
    if (streamCtrl) {
      streamCtrl.abort();
      streamCtrl = null;
    }
  };

  const setBusy = (busy) => {
    ["btn-render", "btn-patch", "btn-run-edit", "btn-run-i2g"].forEach((id) => {
      const el = document.getElementById(id);
      if (el) el.disabled = busy;
    });
  };

  const setStatus = (msg) => {
    statusBar.textContent = msg;
  };

  const parseSize = () => {
    const parts = sizeSelect.value.split("x");
    return [parseInt(parts[0], 10), parseInt(parts[1], 10)];
  };

  const showView = (view) => {
    currentView = view;
    document.querySelectorAll(".vtab").forEach((b) => {
      b.classList.toggle("active", b.dataset.view === view);
    });
    if (!lastResult) return;
    if (view === "svg") {
      previewImg.hidden = true;
      previewText.hidden = false;
      previewText.textContent = lastResult.svg || "(SVG not generated)";
      return;
    }
    if (view === "audit") {
      previewImg.hidden = true;
      previewText.hidden = false;
      const summary = lastResult.llm_summary || "";
      const verdict = lastResult.verdict ? JSON.stringify(lastResult.verdict, null, 2) : "";
      previewText.textContent = summary + "\n\n" + verdict;
      return;
    }
    previewText.hidden = true;
    previewImg.hidden = false;
    const keyMap = {
      rgb: "rgb_png_b64",
      depth: "depth_png_b64",
      normals: "normals_png_b64",
      masks: "masks_png_b64",
    };
    const b64 = lastResult[keyMap[view]] || lastResult.rgb_png_b64;
    if (b64) {
      previewImg.src = "data:image/png;base64," + b64;
    }
  };

  const renderNow = async () => {
    abortStream();
    const [w, h] = parseSize();
    setStatus("Rendering...");
    setBusy(true);
    try {
      const resp = await fetch("/v1/graph/render", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          gax: gaxEditor.value,
          width: w,
          height: h,
          device: deviceSelect.value,
          include_channels: true,
          include_svg: true,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Render error");
      lastResult = data;
      showView(currentView);
      const a = data.audit;
      setStatus(
        `${a.width}x${a.height} | ${a.render_ms.toFixed(2)} ms | ${a.render_device} | visible=${a.nodes_visible}/${a.nodes_total} | score=${data.verdict.score}`
      );
    } catch (err) {
      setStatus("Error: " + err.message);
    } finally {
      setBusy(false);
    }
  };

  const streamLive = async () => {
    abortStream();
    streamCtrl = new AbortController();
    const [w, h] = parseSize();
    setStatus("Streaming node-by-node...");
    try {
      const resp = await fetch("/v1/graph/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ gax: gaxEditor.value, width: w, height: h, device: deviceSelect.value }),
        signal: streamCtrl.signal,
      });
      if (!resp.ok) throw new Error("Stream request failed");
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      previewText.hidden = true;
      previewImg.hidden = false;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const chunks = buf.split("\n\n");
        buf = chunks.pop() || "";
        for (const chunk of chunks) {
          if (chunk.startsWith("data: ")) {
            const raw = chunk.slice(6).trim();
            if (!raw || raw === "{}") continue;
            const frame = JSON.parse(raw);
            if (frame.error) throw new Error(frame.error);
            if (frame.rgb_png_b64) {
              previewImg.src = "data:image/png;base64," + frame.rgb_png_b64;
              setStatus(`Stream step ${frame.step}/${frame.total} (${frame.render_ms.toFixed(1)} ms)`);
            }
          }
        }
      }
      setStatus("Stream complete.");
    } catch (err) {
      if (err.name === "AbortError") {
        setStatus("Stream cancelled.");
      } else {
        setStatus("Stream error: " + err.message);
      }
    } finally {
      streamCtrl = null;
    }
  };

  const safeJson = async (resp) => {
    const txt = await resp.text();
    try {
      return JSON.parse(txt);
    } catch {
      return { detail: txt.slice(0, 200) || `HTTP ${resp.status}` };
    }
  };

  const applyPatchNow = async () => {
    const patch = patchInput.value.trim();
    if (!patch) return;
    const [w, h] = parseSize();
    setBusy(true);
    try {
      const resp = await fetch("/v1/graph/patch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          gax: gaxEditor.value,
          patch,
          width: w,
          height: h,
          device: deviceSelect.value,
          include_channels: true,
          include_svg: true,
        }),
      });
      const data = await safeJson(resp);
      if (!resp.ok) throw new Error(data.detail || "Patch failed");
      lastResult = data;
      gaxEditor.value = data.gax;
      patchInput.value = "";
      showView(currentView);
      setStatus(`Patched & re-rendered in ${data.audit.render_ms.toFixed(2)} ms`);
    } catch (err) {
      setStatus("Patch error: " + err.message);
    } finally {
      setBusy(false);
    }
  };

  const runEdit = async () => {
    const fileInput = document.getElementById("upload-img");
    if (!fileInput.files || !fileInput.files[0]) {
      setStatus("Select an image first.");
      return;
    }
    const fd = new FormData();
    fd.append("image", fileInput.files[0]);
    fd.append("ops_json", document.getElementById("edit-ops").value);
    setStatus("Editing image...");
    setBusy(true);
    try {
      const resp = await fetch("/v1/images/edits", { method: "POST", body: fd });
      const data = await safeJson(resp);
      if (!resp.ok) {
        setStatus("Edit error: " + (data.detail || "failed"));
        return;
      }
      lastResult = { rgb_png_b64: data.data[0].b64_json, llm_summary: JSON.stringify(data.graphaxis, null, 2) };
      showView("rgb");
      setStatus(`Edited in ${data.graphaxis.edit_ms} ms | untouched=${data.graphaxis.untouched_preserved_ratio}`);
    } catch (err) {
      setStatus("Edit error: " + err.message);
    } finally {
      setBusy(false);
    }
  };

  const runI2G = async () => {
    const fileInput = document.getElementById("upload-img");
    if (!fileInput.files || !fileInput.files[0]) {
      setStatus("Select an image first.");
      return;
    }
    const fd = new FormData();
    fd.append("image", fileInput.files[0]);
    fd.append("mode", "hybrid");
    fd.append("n_primitives", "48");
    setStatus("Decomposing image -> .gax...");
    setBusy(true);
    try {
      const resp = await fetch("/v1/graph/img2graph", { method: "POST", body: fd });
      const data = await safeJson(resp);
      if (!resp.ok) {
        setStatus("img2graph error: " + (data.detail || "failed"));
        return;
      }
      gaxEditor.value = data.gax;
      lastResult = { rgb_png_b64: data.preview_png_b64, llm_summary: `SSIM=${data.ssim} PSNR=${data.psnr} dE=${data.delta_e}` };
      showView("rgb");
      setStatus(`img2graph done in ${data.decompose_ms} ms | SSIM=${data.ssim}`);
    } catch (err) {
      setStatus("img2graph error: " + err.message);
    } finally {
      setBusy(false);
    }
  };

  document.querySelectorAll(".ptab").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll(".ptab").forEach((x) => x.classList.remove("active"));
      document.querySelectorAll(".pane").forEach((p) => p.classList.remove("active"));
      b.classList.add("active");
      document.getElementById(b.dataset.pane).classList.add("active");
    });
  });
  document.querySelectorAll(".vtab").forEach((b) => {
    b.addEventListener("click", () => showView(b.dataset.view));
  });
  document.getElementById("btn-render").addEventListener("click", renderNow);
  document.getElementById("btn-stream").addEventListener("click", streamLive);
  document.getElementById("btn-patch").addEventListener("click", applyPatchNow);
  document.getElementById("btn-run-edit").addEventListener("click", runEdit);
  document.getElementById("btn-run-i2g").addEventListener("click", runI2G);
  document.getElementById("btn-dl-png").addEventListener("click", () => {
    if (!lastResult || !lastResult.rgb_png_b64) return;
    const a = document.createElement("a");
    a.href = "data:image/png;base64," + lastResult.rgb_png_b64;
    a.download = "graphaxis.png";
    a.click();
  });
  document.getElementById("btn-dl-gax").addEventListener("click", () => {
    const blob = new Blob([gaxEditor.value], { type: "text/plain" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "scene.gax";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  demoSelect.addEventListener("change", () => {
    const key = demoSelect.value;
    if (demos[key]) {
      gaxEditor.value = demos[key].trim();
      renderNow();
    }
  });

  Promise.all([
    fetch("/v1/devices").then((r) => r.json()),
    fetch("/v1/demos").then((r) => r.json()),
  ]).then(([hw, d]) => {
    const gpus = (hw.gpus || []).filter((g) => g.device_type !== "Cpu");
    hwBadge.textContent = gpus.length ? gpus[0].name : `${hw.cpu_cores} CPU cores`;
    demos = d.demos || {};
    Object.keys(demos).forEach((k) => {
      const opt = document.createElement("option");
      opt.value = k;
      opt.textContent = k;
      demoSelect.appendChild(opt);
    });
    const first = Object.keys(demos)[0];
    if (first) {
      gaxEditor.value = demos[first].trim();
      renderNow();
    }
  }).catch((e) => setStatus("Init failed: " + e.message));
})();
