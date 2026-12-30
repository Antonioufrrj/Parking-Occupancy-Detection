(() => {
  const $ = (selector) => document.querySelector(selector);
  const canvas = $("#parking-canvas");
  const context = canvas.getContext("2d");
  const background = new Image();
  const state = {
    spots: [],
    rectangles: [],
    videoId: null,
    fps: 0,
    imageReady: false,
    selectedIndex: -1,
    clipboardRectangle: null,
    gesture: null,
    jobId: null,
    frameVersion: 0,
    pollTimer: null,
    busy: false,
  };

  const tabButtons = [...document.querySelectorAll('[role="tab"]')];

  function activateTab(selectedTab) {
    tabButtons.forEach((tab) => {
      const selected = tab === selectedTab;
      const panel = document.getElementById(tab.getAttribute("aria-controls"));
      tab.setAttribute("aria-selected", String(selected));
      tab.tabIndex = selected ? 0 : -1;
      panel.classList.toggle("hidden", !selected);
      panel.setAttribute("aria-hidden", String(!selected));
    });
  }

  tabButtons.forEach((tab, index) => {
    tab.addEventListener("click", () => activateTab(tab));
    tab.addEventListener("keydown", (event) => {
      if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
      event.preventDefault();
      const direction = event.key === "ArrowRight" ? 1 : -1;
      const nextTab = tabButtons[(index + direction + tabButtons.length) % tabButtons.length];
      activateTab(nextTab);
      nextTab.focus();
    });
  });

  async function api(url, options = {}) {
    const response = await fetch(url, options);
    const contentType = response.headers.get("content-type") || "";
    const body = contentType.includes("application/json")
      ? await response.json()
      : null;
    if (!response.ok) {
      throw new Error((body && body.error) || `Falha HTTP ${response.status}`);
    }
    return body;
  }

  let notificationTimer = null;
  function notify(message, error = false) {
    const element = $("#notification");
    element.textContent = message;
    element.classList.toggle("error", error);
    element.classList.remove("hidden");
    clearTimeout(notificationTimer);
    notificationTimer = setTimeout(() => element.classList.add("hidden"), 4500);
  }

  function rectanglesFromSpots(spots) {
    return spots.map((spot) => {
      const xs = spot.polygon.map((point) => point[0]);
      const ys = spot.polygon.map((point) => point[1]);
      return {
        id: spot.id,
        x1: Math.min(...xs),
        y1: Math.min(...ys),
        x2: Math.max(...xs),
        y2: Math.max(...ys),
      };
    });
  }

  function renderCanvas() {
    context.clearRect(0, 0, canvas.width, canvas.height);
    if (state.imageReady) {
      context.drawImage(background, 0, 0, canvas.width, canvas.height);
    }
    state.rectangles.forEach((box, index) => {
      const left = box.x1 * canvas.width;
      const top = box.y1 * canvas.height;
      const width = (box.x2 - box.x1) * canvas.width;
      const height = (box.y2 - box.y1) * canvas.height;
      context.fillStyle = "rgba(220, 38, 38, 0.18)";
      context.fillRect(left, top, width, height);
      context.strokeStyle = index === state.selectedIndex ? "#facc15" : "#dc2626";
      context.lineWidth = index === state.selectedIndex ? 3 : 2;
      context.strokeRect(left, top, width, height);
      const label = box.id || `V${String(index + 1).padStart(3, "0")}`;
      context.font = "bold 10px system-ui, sans-serif";
      const labelWidth = context.measureText(label).width + 6;
      if (width >= labelWidth + 4 && height >= 15) {
        const labelLeft = left + 2;
        const labelTop = top + 2;
        context.fillStyle = index === state.selectedIndex ? "#facc15" : "#dc2626";
        context.fillRect(labelLeft, labelTop, labelWidth, 13);
        context.fillStyle = "#fff";
        context.fillText(label, labelLeft + 3, labelTop + 10);
      }
      if (index === state.selectedIndex) {
        context.fillStyle = "#fff";
        context.fillRect(left + width - 6, top + height - 6, 12, 12);
        context.strokeStyle = "#dc2626";
        context.strokeRect(left + width - 6, top + height - 6, 12, 12);
      }
    });
  }

  function renderSpots() {
    const list = $("#spot-list");
    list.replaceChildren();
    state.spots.forEach((spot, index) => {
      const row = document.createElement("label");
      row.className = "spot-row";
      const indexText = document.createElement("span");
      indexText.textContent = `Vaga ${index + 1}`;
      const input = document.createElement("input");
      input.type = "text";
      input.maxLength = 40;
      input.value = spot.id;
      input.setAttribute("aria-label", `Identificador da vaga ${index + 1}`);
      input.addEventListener("change", async () => {
        const nextId = input.value.trim();
        if (!nextId || state.spots.some((item, i) => i !== index && item.id === nextId)) {
          notify("Informe um identificador não vazio e exclusivo.", true);
          input.value = spot.id;
          return;
        }
        const renamed = state.spots.map((item, i) =>
          i === index ? { ...item, id: nextId } : item,
        );
        try {
          await api("/api/layout", {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ spots: renamed }),
          });
          state.spots = renamed;
          state.rectangles = rectanglesFromSpots(state.spots);
          renderCanvas();
          renderSpots();
          updateStartButton();
        } catch (error) {
          notify(error.message, true);
          input.value = spot.id;
        }
      });
      row.append(indexText, input);
      list.append(row);
    });
    $("#spot-count").textContent = `${state.spots.length} vaga${state.spots.length === 1 ? "" : "s"}`;
  }

  function updateStartButton() {
    $("#start-job").disabled = state.busy || !state.videoId || !state.spots.length;
    $("#stop-job").disabled = !state.busy;
    ["video-source", "video-file", "load-video", "weights-path", "weights-file",
      "check-model", "confidence", "box-confidence", "frame-step", "class-ids", "undo-spots",
      "clear-spots", "save-layout", "download-layout", "layout-file", "copy-spot",
      "paste-spot", "show-vehicle-detections"].forEach((id) => {
      const element = document.getElementById(id);
      if (element) element.disabled = state.busy;
    });
    $("#copy-spot").disabled = state.busy || !state.imageReady ||
      state.selectedIndex < 0 || Boolean(state.gesture);
    $("#paste-spot").disabled = state.busy || !state.imageReady ||
      !state.clipboardRectangle || Boolean(state.gesture);
  }

  async function refreshLayout() {
    const result = await api("/api/layout");
    state.spots = result.spots;
    state.rectangles = rectanglesFromSpots(state.spots);
    renderSpots();
    renderCanvas();
    updateStartButton();
  }

  async function saveCanvasEdit(action, removedId = "") {
    const result = await api("/api/layout/edit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        action,
        removed_id: removedId,
        rectangles: state.rectangles,
      }),
    });
    state.spots = result.spots;
    state.rectangles = rectanglesFromSpots(state.spots);
    state.selectedIndex = -1;
    renderCanvas();
    renderSpots();
    updateStartButton();
  }

  function copySelectedSpot() {
    if (state.busy || state.gesture || state.selectedIndex < 0) return;
    const box = state.rectangles[state.selectedIndex];
    if (!box) return;
    state.clipboardRectangle = { ...box, id: "" };
    updateStartButton();
    notify("Vaga copiada. Use Colar vaga ou Ctrl+V para duplicá-la.");
  }

  async function pasteSpot() {
    const source = state.clipboardRectangle;
    if (!source || state.busy || state.gesture || !state.imageReady) return;

    const width = source.x2 - source.x1;
    const height = source.y2 - source.y1;
    const gap = 0.01;
    const positions = [
      { x1: source.x2 + gap, y1: source.y1 },
      { x1: source.x1 - width - gap, y1: source.y1 },
      { x1: source.x1, y1: source.y2 + gap },
      { x1: source.x1, y1: source.y1 - height - gap },
    ];
    const position = positions.find(({ x1, y1 }) =>
      x1 >= 0 && y1 >= 0 && x1 + width <= 1 && y1 + height <= 1 &&
      state.rectangles.every((box) =>
        x1 >= box.x2 || x1 + width <= box.x1 ||
        y1 >= box.y2 || y1 + height <= box.y1,
      ),
    );
    if (!position) {
      notify("Não há espaço para posicionar uma cópia desta vaga.", true);
      return;
    }

    const pasted = {
      id: "",
      x1: position.x1,
      y1: position.y1,
      x2: position.x1 + width,
      y2: position.y1 + height,
    };
    state.rectangles.push(pasted);
    const pastedIndex = state.rectangles.length - 1;
    state.selectedIndex = pastedIndex;
    renderCanvas();
    try {
      await saveCanvasEdit("draw");
      state.selectedIndex = pastedIndex;
      state.clipboardRectangle = { ...pasted };
      renderCanvas();
      updateStartButton();
    } catch (error) {
      notify(error.message, true);
      await refreshLayout();
    }
  }

  function normalizedPoint(event) {
    const bounds = canvas.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min(1, (event.clientX - bounds.left) / bounds.width)),
      y: Math.max(0, Math.min(1, (event.clientY - bounds.top) / bounds.height)),
    };
  }

  function rectangleAt(point) {
    for (let index = state.rectangles.length - 1; index >= 0; index -= 1) {
      const box = state.rectangles[index];
      if (point.x >= box.x1 && point.x <= box.x2 && point.y >= box.y1 && point.y <= box.y2) {
        return index;
      }
    }
    return -1;
  }

  canvas.addEventListener("pointerdown", (event) => {
    if (!state.imageReady || state.busy) return;
    const point = normalizedPoint(event);
    const index = rectangleAt(point);
    canvas.focus();
    if (index >= 0) {
      state.selectedIndex = index;
      const box = state.rectangles[index];
      const nearHandle = Math.abs(point.x - box.x2) < 0.025 && Math.abs(point.y - box.y2) < 0.025;
      state.gesture = {
        type: nearHandle ? "resize" : "move",
        index,
        start: point,
        original: { ...box },
      };
    } else {
      const box = { id: "", x1: point.x, y1: point.y, x2: point.x, y2: point.y };
      state.rectangles.push(box);
      state.selectedIndex = state.rectangles.length - 1;
      state.gesture = { type: "draw", index: state.selectedIndex, start: point, original: { ...box } };
    }
    updateStartButton();
    canvas.setPointerCapture(event.pointerId);
    renderCanvas();
  });

  canvas.addEventListener("pointermove", (event) => {
    if (!state.gesture) return;
    const point = normalizedPoint(event);
    const gesture = state.gesture;
    const box = state.rectangles[gesture.index];
    if (gesture.type === "draw") {
      box.x1 = Math.min(gesture.start.x, point.x);
      box.y1 = Math.min(gesture.start.y, point.y);
      box.x2 = Math.max(gesture.start.x, point.x);
      box.y2 = Math.max(gesture.start.y, point.y);
    } else if (gesture.type === "move") {
      const width = gesture.original.x2 - gesture.original.x1;
      const height = gesture.original.y2 - gesture.original.y1;
      box.x1 = Math.max(0, Math.min(1 - width, gesture.original.x1 + point.x - gesture.start.x));
      box.y1 = Math.max(0, Math.min(1 - height, gesture.original.y1 + point.y - gesture.start.y));
      box.x2 = box.x1 + width;
      box.y2 = box.y1 + height;
    } else {
      box.x2 = Math.max(box.x1 + 0.002, Math.min(1, point.x));
      box.y2 = Math.max(box.y1 + 0.002, Math.min(1, point.y));
    }
    renderCanvas();
  });

  async function finishGesture() {
    if (!state.gesture) return;
    const gesture = state.gesture;
    state.gesture = null;
    if (gesture.type !== "draw") {
      const box = state.rectangles[gesture.index];
      const changed = ["x1", "y1", "x2", "y2"].some((key) =>
        Math.abs(box[key] - gesture.original[key]) > 0.001,
      );
      if (!changed) {
        state.selectedIndex = gesture.index;
        renderCanvas();
        updateStartButton();
        return;
      }
    }
    if (gesture.type === "draw") {
      const box = state.rectangles[gesture.index];
      if (box.x2 - box.x1 < 0.003 || box.y2 - box.y1 < 0.003) {
        state.rectangles.splice(gesture.index, 1);
        state.selectedIndex = -1;
        renderCanvas();
        return;
      }
    }
    renderCanvas();
    try {
      await saveCanvasEdit(gesture.type);
    } catch (error) {
      notify(error.message, true);
      await refreshLayout();
    }
  }

  canvas.addEventListener("pointerup", finishGesture);
  canvas.addEventListener("pointercancel", finishGesture);
  canvas.addEventListener("keydown", async (event) => {
    if ((event.key === "Delete" || event.key === "Backspace") && state.selectedIndex >= 0) {
      event.preventDefault();
      const [removed] = state.rectangles.splice(state.selectedIndex, 1);
      try {
        await saveCanvasEdit("remove", removed.id);
      } catch (error) {
        notify(error.message, true);
        await refreshLayout();
      }
    }
  });

  $("#copy-spot").addEventListener("click", copySelectedSpot);
  $("#paste-spot").addEventListener("click", pasteSpot);
  document.addEventListener("keydown", (event) => {
    if (!(event.ctrlKey || event.metaKey)) return;
    if (
      event.target instanceof Element &&
      event.target.closest("input, textarea, select, [contenteditable='true']")
    ) return;

    const key = event.key.toLowerCase();
    if (key === "c" && state.selectedIndex >= 0) {
      event.preventDefault();
      copySelectedSpot();
    } else if (key === "v" && state.clipboardRectangle) {
      event.preventDefault();
      void pasteSpot();
    }
  });

  $("#video-source").addEventListener("change", (event) => {
    $("#video-file-control").classList.toggle("hidden", event.target.value !== "upload");
  });

  $("#load-video").addEventListener("click", async () => {
    const button = $("#load-video");
    button.disabled = true;
    try {
      let result;
      if ($("#video-source").value === "sample") {
        result = await api("/api/videos", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ source: "sample" }),
        });
        $("#video-info").textContent = "Vídeo de exemplo carregado.";
      } else {
        const file = $("#video-file").files[0];
        if (!file) throw new Error("Escolha um arquivo de vídeo.");
        const form = new FormData();
        form.append("video", file);
        result = await api("/api/videos", { method: "POST", body: form });
        $("#video-info").textContent = `${file.name} · ${result.width} × ${result.height}`;
      }
      state.videoId = result.video_id;
      state.fps = result.fps;
      state.jobId = null;
      state.frameVersion = 0;
      $("#processed-frame").classList.add("hidden");
      $("#processed-frame").removeAttribute("src");
      $("#monitor-preview").src = `${result.preview_url}?t=${Date.now()}`;
      $("#monitor-preview").classList.remove("hidden");
      $("#monitor-placeholder").classList.add("hidden");
      background.onload = () => {
        const scale = Math.min(1, 1400 / background.naturalWidth, 800 / background.naturalHeight);
        canvas.width = Math.max(1, Math.round(background.naturalWidth * scale));
        canvas.height = Math.max(1, Math.round(background.naturalHeight * scale));
        state.imageReady = true;
        $("#canvas-placeholder").classList.add("hidden");
        renderCanvas();
        updateStartButton();
      };
      background.onerror = () => notify("Não foi possível carregar a pré-visualização.", true);
      background.src = `${result.preview_url}?t=${Date.now()}`;
      updateStartButton();
    } catch (error) {
      state.videoId = null;
      $("#monitor-preview").classList.add("hidden");
      $("#monitor-placeholder").classList.remove("hidden");
      updateStartButton();
      notify(error.message, true);
    } finally {
      button.disabled = state.busy;
    }
  });

  $("#check-model").addEventListener("click", async () => {
    const button = $("#check-model");
    button.disabled = true;
    $("#model-status").textContent = "Carregando e verificando o modelo...";
    try {
      const file = $("#weights-file").files[0];
      let result;
      if (file) {
        const form = new FormData();
        form.append("weights", file);
        result = await api("/api/models/check", { method: "POST", body: form });
      } else {
        result = await api("/api/models/check", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ weights_path: $("#weights-path").value }),
        });
      }
      $("#model-status").textContent = `Modelo de detecção carregado: ${result.class_count} classes (tarefa ${result.task}).`;
      notify("Modelo verificado com sucesso.");
    } catch (error) {
      $("#model-status").textContent = `Falha ao carregar o modelo: ${error.message}`;
      notify(error.message, true);
    } finally {
      button.disabled = state.busy;
    }
  });

  $("#save-layout").addEventListener("click", async () => {
    try {
      await api("/api/layout", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ spots: state.spots }),
      });
      notify(`${state.spots.length} vagas salvas.`);
    } catch (error) {
      notify(error.message, true);
    }
  });

  $("#download-layout").addEventListener("click", async () => {
    try {
      const response = await fetch("/api/layout/download");
      if (!response.ok) throw new Error("Não foi possível baixar o mapa.");
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "parking_layout.json";
      link.click();
      URL.revokeObjectURL(url);
    } catch (error) {
      notify(error.message, true);
    }
  });

  $("#layout-file").addEventListener("change", async (event) => {
    const file = event.target.files[0];
    if (!file) return;
    try {
      const payload = JSON.parse(await file.text());
      const result = await api("/api/layout", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      state.spots = result.spots;
      state.rectangles = rectanglesFromSpots(state.spots);
      renderSpots();
      renderCanvas();
      updateStartButton();
      notify("Configuração importada.");
    } catch (error) {
      notify(`Configuração JSON inválida: ${error.message}`, true);
    } finally {
      event.target.value = "";
    }
  });

  $("#undo-spots").addEventListener("click", async () => {
    if (!state.spots.length) return;
    try {
      await saveCanvasEdit("undo");
    } catch (error) {
      notify(error.message, true);
    }
  });

  $("#clear-spots").addEventListener("click", async () => {
    if (!state.spots.length || !window.confirm("Limpar todas as vagas do mapa?")) return;
    try {
      await saveCanvasEdit("clear");
    } catch (error) {
      notify(error.message, true);
    }
  });

  function updateMetrics(metrics = {}) {
    $("#metric-total").textContent = metrics.total ?? 0;
    $("#metric-occupied").textContent = metrics.occupied ?? 0;
    $("#metric-free").textContent = metrics.free ?? 0;
    $("#metric-unknown").textContent = metrics.unknown ?? 0;
    $("#metric-rate").textContent =
      metrics.rate === null || metrics.rate === undefined
        ? "Indisponível"
        : `${(metrics.rate * 100).toFixed(1)}%`;
  }

  async function pollJob() {
    if (!state.jobId) return;
    try {
      const job = await api(`/api/jobs/${state.jobId}`);
      $("#job-status").textContent = `${job.message}${job.detections ? ` · ${job.detections} detecções` : ""}`;
      updateMetrics(job.metrics);
      if (job.frame_index !== null) {
        $("#frame-info").textContent = `Frame ${job.frame_index} · ${Number(job.timestamp_seconds).toFixed(1)} s`;
      }
      if (job.frame_version && job.frame_version !== state.frameVersion) {
        state.frameVersion = job.frame_version;
        const image = $("#processed-frame");
        image.src = `/api/jobs/${state.jobId}/frame?v=${job.frame_version}`;
        image.classList.remove("hidden");
        $("#monitor-preview").classList.add("hidden");
        $("#monitor-placeholder").classList.add("hidden");
      }
      if (job.error) notify(`Falha ao processar o vídeo: ${job.error}`, true);
      if (["completed", "stopped", "failed"].includes(job.status)) {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        state.busy = false;
        updateStartButton();
        if (job.status === "completed") notify("Vídeo processado até o fim.");
        return;
      }
    } catch (error) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
      state.busy = false;
      updateStartButton();
      notify(error.message, true);
    }
  }

  $("#start-job").addEventListener("click", async () => {
    if (!state.videoId || !state.spots.length) {
      notify("Carregue um vídeo e configure pelo menos uma vaga.", true);
      return;
    }
    state.busy = true;
    updateStartButton();
    $("#job-status").textContent = "Iniciando processamento...";
    $("#frame-info").textContent = "Aguardando o primeiro frame.";
    state.frameVersion = 0;
    updateMetrics({});
    try {
      const weightFile = $("#weights-file").files[0];
      const showVehicleDetections = $("#show-vehicle-detections");
      const showVehicleBoxes = !showVehicleDetections || showVehicleDetections.checked;
      let body;
      const headers = {};
      if (weightFile) {
        body = new FormData();
        body.append("weights", weightFile);
        body.append("video_id", state.videoId);
        body.append("frame_step", $("#frame-step").value);
        body.append("confidence_threshold", $("#confidence").value);
        body.append("box_confidence_threshold", $("#box-confidence").value);
        body.append("class_ids", $("#class-ids").value);
        body.append("show_vehicle_detections", String(showVehicleBoxes));
      } else {
        headers["Content-Type"] = "application/json";
        body = JSON.stringify({
          video_id: state.videoId,
          weights_path: $("#weights-path").value,
          frame_step: $("#frame-step").value,
          confidence_threshold: $("#confidence").value,
          box_confidence_threshold: $("#box-confidence").value,
          class_ids: $("#class-ids").value,
          show_vehicle_detections: showVehicleBoxes,
        });
      }
      const job = await api("/api/jobs", { method: "POST", headers, body });
      state.jobId = job.id;
      $("#job-status").textContent = job.message;
      state.pollTimer = setInterval(pollJob, 100);
      await pollJob();
    } catch (error) {
      state.busy = false;
      updateStartButton();
      $("#job-status").textContent = `Não foi possível iniciar: ${error.message}`;
      notify(error.message, true);
    }
  });

  $("#stop-job").addEventListener("click", async () => {
    if (!state.jobId) return;
    try {
      const job = await api(`/api/jobs/${state.jobId}/stop`, { method: "POST" });
      $("#job-status").textContent = job.message;
    } catch (error) {
      notify(error.message, true);
    }
  });

  refreshLayout().catch((error) => notify(error.message, true));
})();
