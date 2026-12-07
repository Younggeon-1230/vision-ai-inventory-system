// 창고 재고 실사 시스템 — 브라우저 쪽 로직
// - 웹캠 프레임을 서버(/frame)로 보낸다 (최신 프레임 우선, 동시에 하나만 전송)
// - 화면 위에서 드래그해 구역을 지정한다 (화면 좌표 → 원본 프레임 좌표로 변환)
// - /api/status를 주기적으로 읽어 재고율, 알림, 이벤트를 그린다
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const video = $("video"), still = $("still"), overlay = $("overlay"), ctx = overlay.getContext("2d");
  const FRAME_INTERVAL_MS = 100; // 약 10 FPS 전송
  const STATUS_INTERVAL_MS = 250;
  const CAPTURE_MAX_WIDTH = 1280; // 전송 이미지 최대 폭 (작을수록 전송·처리가 빠름)

  let source = null; // "camera" | "image"
  let stream = null;
  let sending = false;
  let drawing = false, dragStart = null, dragRect = null, zoneMode = false;
  let status = null;
  let lastAlertActive = false;
  let inputsSynced = false;
  const captureCanvas = document.createElement("canvas");

  // ------------------------------------------------------------ helpers
  function setMessage(text, isError = false) {
    $("message").textContent = text || "";
    $("message").classList.toggle("error", isError);
  }

  async function api(path, options = {}) {
    const res = await fetch(path, options);
    const data = await res.json().catch(() => ({}));
    if (!res.ok || data.ok === false) throw new Error(data.error || `요청 실패 (${res.status})`);
    return data;
  }

  // 서버로 보내는 프레임 크기 (구역·선 좌표는 이 크기 기준)
  function captureSize() {
    const vw = video.videoWidth, vh = video.videoHeight;
    if (!vw || !vh) return [0, 0];
    const scale = Math.min(1, CAPTURE_MAX_WIDTH / vw);
    return [Math.round(vw * scale), Math.round(vh * scale)];
  }

  function mediaSize() {
    if (source === "camera") return captureSize();
    if (source === "image") return [still.naturalWidth, still.naturalHeight];
    return [0, 0];
  }

  // object-fit: contain 으로 그려진 실제 영상 영역 (화면 좌표)
  function contentBox() {
    const [mw, mh] = mediaSize();
    const W = overlay.clientWidth, H = overlay.clientHeight;
    if (!mw || !mh) return null;
    const scale = Math.min(W / mw, H / mh);
    const w = mw * scale, h = mh * scale;
    return { x: (W - w) / 2, y: (H - h) / 2, scale };
  }

  const toFrame = (px, py, box) => [(px - box.x) / box.scale, (py - box.y) / box.scale];
  const toScreen = (fx, fy, box) => [box.x + fx * box.scale, box.y + fy * box.scale];

  // 카메라 화면 틀을 영상(사진) 비율에 맞춘다 → 위아래 빈 여백이 생기지 않게
  function fitStage() {
    const [w, h] = mediaSize();
    if (w && h) $("stage").style.aspectRatio = `${w} / ${h}`;
  }

  function updateButtons() {
    const hasMedia = !!source;
    $("btnZone").disabled = !hasMedia;
    $("btnMeasure").disabled = !(hasMedia && status && status.zone);
    $("stagePlaceholder").classList.toggle("hidden", hasMedia);
  }

  // ------------------------------------------------------------ camera
  async function startCamera() {
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
    } catch (err) {
      setMessage(`카메라를 열 수 없습니다: ${err.message}`, true);
      return;
    }
    video.srcObject = stream;
    await video.play();
    source = "camera";
    fitStage();
    still.classList.add("hidden");
    video.classList.remove("hidden");
    $("btnCamera").textContent = "카메라 끄기";
    updateButtons();
    setMessage("카메라가 켜졌습니다. [구역 지정]을 눌러 재고 영역을 드래그하세요.");
    sendLoop();
  }

  function stopCamera() {
    if (stream) stream.getTracks().forEach((t) => t.stop());
    stream = null;
    source = null;
    video.srcObject = null;
    $("btnCamera").textContent = "카메라 켜기";
    updateButtons();
  }

  async function sendLoop() {
    while (source === "camera") {
      const started = performance.now();
      if (!sending && video.videoWidth) {
        sending = true;
        [captureCanvas.width, captureCanvas.height] = captureSize();
        captureCanvas.getContext("2d").drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
        const blob = await new Promise((r) => captureCanvas.toBlob(r, "image/jpeg", 0.75));
        fetch("/frame", { method: "POST", headers: { "Content-Type": "image/jpeg" }, body: blob })
          .catch(() => {})
          .finally(() => { sending = false; });
      }
      const wait = Math.max(0, FRAME_INTERVAL_MS - (performance.now() - started));
      await new Promise((r) => setTimeout(r, wait));
    }
  }

  // ------------------------------------------------------------ upload
  async function uploadImage(file) {
    if (source === "camera") stopCamera();
    still.src = URL.createObjectURL(file);
    await still.decode();
    source = "image";
    fitStage();
    video.classList.add("hidden");
    still.classList.remove("hidden");
    updateButtons();
    const form = new FormData();
    form.append("image", file);
    try {
      const data = await api("/api/upload", { method: "POST", body: form });
      setMessage(data.measured ? `사진 실사 완료: ${data.level.toFixed(0)}%` : "사진을 불러왔습니다. 구역을 지정하세요.");
    } catch (err) {
      setMessage(err.message, true);
    }
  }

  // ------------------------------------------------------------ zone drag
  function setZoneMode(on) {
    zoneMode = on;
    overlay.classList.toggle("drawing", on);
    $("btnZone").classList.toggle("active", on);
    $("dragHint").classList.toggle("hidden", !on);
  }

  function pointer(e) {
    const r = overlay.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  }

  overlay.addEventListener("pointerdown", (e) => {
    if (!zoneMode) return;
    drawing = true;
    dragStart = pointer(e);
    dragRect = null;
    overlay.setPointerCapture(e.pointerId);
  });
  overlay.addEventListener("pointermove", (e) => {
    if (!drawing) return;
    const [x, y] = pointer(e);
    dragRect = { x: Math.min(x, dragStart[0]), y: Math.min(y, dragStart[1]), w: Math.abs(x - dragStart[0]), h: Math.abs(y - dragStart[1]) };
    draw();
  });
  overlay.addEventListener("pointerup", async () => {
    if (!drawing) return;
    drawing = false;
    const box = contentBox();
    if (!dragRect || !box || dragRect.w < 8 || dragRect.h < 8) { dragRect = null; return; }
    const [x1, y1] = toFrame(dragRect.x, dragRect.y, box);
    const [x2, y2] = toFrame(dragRect.x + dragRect.w, dragRect.y + dragRect.h, box);
    const body = {
      name: $("inName").value, prompt: $("inPrompt").value,
      alert_threshold: Number($("inThreshold").value),
      x: Math.round(x1), y: Math.round(y1), w: Math.round(x2 - x1), h: Math.round(y2 - y1),
    };
    setZoneMode(false);
    setMessage("구역 저장 후 초기 실사 중...");
    try {
      const data = await api("/api/zone", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      status = data.status;
      setMessage(`구역 지정 완료 · 현재 재고 ${status.level?.toFixed(0) ?? "--"}%`);
      render();
    } catch (err) {
      setMessage(err.message, true);
    } finally {
      dragRect = null;
    }
  });

  // ------------------------------------------------------------ drawing
  function draw() {
    overlay.width = overlay.clientWidth;
    overlay.height = overlay.clientHeight;
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    const box = contentBox();

    if (box && status && status.zone && status.frame_size) {
      const z = status.zone;
      const [sx, sy] = toScreen(z.x, z.y, box);
      const sw = z.w * box.scale, sh = z.h * box.scale;
      const low = status.alert && status.alert.active;
      // 알림 기준선
      const ty = sy + sh * (1 - z.alert_threshold / 100);
      ctx.setLineDash([6, 5]);
      ctx.strokeStyle = "#B7791F";
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(sx, ty); ctx.lineTo(sx + sw, ty); ctx.stroke();
      ctx.setLineDash([]);
      // 구역
      ctx.strokeStyle = "#2B5C8A";
      ctx.lineWidth = 2.5;
      ctx.strokeRect(sx, sy, sw, sh);
      // 재고 윗면
      if (status.top_y != null) {
        const [, ly] = toScreen(0, status.top_y, box);
        ctx.fillStyle = low ? "rgba(183,121,31,.18)" : "rgba(43,92,138,.16)";
        ctx.fillRect(sx, ly, sw, sy + sh - ly);
        ctx.strokeStyle = low ? "#B7791F" : "#F39C12";
        ctx.lineWidth = 3;
        ctx.beginPath(); ctx.moveTo(sx, ly); ctx.lineTo(sx + sw, ly); ctx.stroke();
      }
      // 라벨
      const label = `${z.name} ${status.level != null ? status.level.toFixed(0) + "%" : "--"}`;
      ctx.font = "bold 15px 'Noto Sans KR', sans-serif";
      const tw = ctx.measureText(label).width + 14;
      ctx.fillStyle = low ? "#B7791F" : "#2B5C8A";
      ctx.fillRect(sx, Math.max(0, sy - 26), tw, 24);
      ctx.fillStyle = "#fff";
      ctx.fillText(label, sx + 7, Math.max(17, sy - 9));
    }

    if (dragRect) {
      ctx.setLineDash([8, 6]);
      ctx.strokeStyle = "#1F2A37";
      ctx.lineWidth = 2;
      ctx.strokeRect(dragRect.x, dragRect.y, dragRect.w, dragRect.h);
      ctx.setLineDash([]);
    }
  }

  const STATE_TEXT = { no_zone: "구역 없음", idle: "감시 중", moving: "움직임 감지 · 대기", measuring: "실사 중" };
  const KIND_TEXT = { increase: "입고", decrease: "반출", alert: "알림", alert_cleared: "해제", motion: "움직임", measure: "실사", zone: "구역", restart_diff: "비교", shutdown: "종료", error: "오류", setting: "설정" };

  function render() {
    if (!status) return;
    // 모델 배지
    const seg = status.segmenter || {};
    const segBadge = $("segBadge");
    const segName = seg.active === "sam3" ? "SAM 3" : "배경차이(GPU 불필요)";
    segBadge.className = "badge" + (seg.status === "loading" ? " busy" : seg.status === "fallback" || seg.status === "error" ? " warn" : "");
    segBadge.textContent = seg.status === "loading" ? "SAM 3 불러오는 중" : seg.status === "fallback" ? "SAM 3 실패 → 배경차이" : segName;
    segBadge.title = seg.error || "";

    const stateBadge = $("stateBadge");
    stateBadge.textContent = STATE_TEXT[status.state] || status.state;
    stateBadge.className = "badge" + (status.state === "no_zone" ? " muted" : status.state === "idle" ? "" : " busy");
    $("motionText").textContent = status.zone ? `변화 ${status.motion.toFixed(1)} · Optical Flow ${status.flow.toFixed(1)}px` : "";

    // 재고 게이지
    const z = status.zone;
    if (z && !inputsSynced) {
      $("inName").value = z.name; $("inPrompt").value = z.prompt; $("inThreshold").value = z.alert_threshold;
      inputsSynced = true;
    }
    const level = status.level;
    const low = status.alert && status.alert.active;
    $("zoneName").textContent = z ? `${z.name} · 프롬프트 "${z.prompt}"` : "";
    $("levelText").textContent = level != null ? `${level.toFixed(0)}%` : "--%";
    $("levelText").classList.toggle("low", !!low);
    $("levelSub").textContent = z ? `알림 기준 ${z.alert_threshold}% 미만 · 인식 ${status.instances}개` : "구역을 지정하면 측정을 시작합니다";
    $("lastMeasured").textContent = status.last_measured_at ? `마지막 실사 ${status.last_measured_at.slice(11)}` : "";
    $("gaugeFill").style.height = `${level ?? 0}%`;
    $("gaugeFill").classList.toggle("low", !!low);
    $("gaugeLine").style.bottom = z ? `${z.alert_threshold}%` : "-10px";

    // 알림 배너 (새로 뜰 때 짧은 소리)
    $("alertBanner").classList.toggle("hidden", !low);
    $("alertText").textContent = low ? status.alert.message : "";
    if (low && !lastAlertActive) beep();
    lastAlertActive = !!low;

    // 이벤트
    $("events").innerHTML = (status.events || []).map((e) =>
      `<li><time>${e.created_at.slice(11)}</time><span class="ev-${e.kind}">[${KIND_TEXT[e.kind] || e.kind}] ${escapeHtml(e.message)}</span></li>`
    ).join("");

    renderHistory(status.history || [], z);
    renderCompare(status.restart_compare);
    if (status.last_error) setMessage(status.last_error, true);
    updateButtons();
    draw();
  }

  function renderHistory(points, zone) {
    const svg = $("history");
    if (!points.length) { svg.innerHTML = ""; return; }
    const n = points.length;
    const xy = points.map((p, i) => `${n === 1 ? 150 : (i / (n - 1)) * 296 + 2},${68 - (p.level / 100) * 66}`).join(" ");
    const ty = zone ? 68 - (zone.alert_threshold / 100) * 66 : -10;
    svg.innerHTML =
      `<line x1="0" x2="300" y1="${ty}" y2="${ty}" stroke="#B7791F" stroke-dasharray="4 4" stroke-width="1"/>` +
      `<polyline points="${xy}" fill="none" stroke="#2B5C8A" stroke-width="2"/>` +
      `<circle cx="${xy.split(" ").pop().split(",")[0]}" cy="${xy.split(" ").pop().split(",")[1]}" r="3" fill="#2B5C8A"/>`;
  }

  function renderCompare(cmp) {
    const panel = $("comparePanel");
    if (!cmp || !cmp.changed) { panel.classList.add("hidden"); return; }
    panel.classList.remove("hidden");
    const sign = cmp.diff > 0 ? "+" : "";
    $("compareText").textContent =
      `서버가 꺼져 있던 동안 재고가 ${cmp.before.level.toFixed(0)}% → ${cmp.after.level.toFixed(0)}% (${sign}${cmp.diff.toFixed(0)}%p) 변했습니다. 기록되지 않은 입출고가 있었는지 확인하세요.`;
    if (cmp.before.image) $("cmpBefore").src = `/snapshots/${cmp.before.image}`;
    if (cmp.after.image) $("cmpAfter").src = `/snapshots/${cmp.after.image}`;
    $("cmpBeforeCap").textContent = `서버 종료 시 · ${cmp.before.at.replace("T", " ")} · ${cmp.before.level.toFixed(0)}%`;
    $("cmpAfterCap").textContent = `재시작 후 · ${cmp.after.at.replace("T", " ")} · ${cmp.after.level.toFixed(0)}%`;
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  let audioCtx = null;
  function beep() {
    try {
      audioCtx = audioCtx || new AudioContext();
      const o = audioCtx.createOscillator(), g = audioCtx.createGain();
      o.frequency.value = 880;
      g.gain.setValueAtTime(0.12, audioCtx.currentTime);
      g.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.4);
      o.connect(g).connect(audioCtx.destination);
      o.start(); o.stop(audioCtx.currentTime + 0.4);
    } catch (_) { /* 소리는 선택 사항 */ }
  }

  async function pollStatus() {
    try {
      const res = await fetch("/api/status");
      status = await res.json();
      render();
    } catch (_) { /* 서버 재시작 중 */ }
    setTimeout(pollStatus, STATUS_INTERVAL_MS);
  }

  // ------------------------------------------------------------ buttons
  $("btnCamera").addEventListener("click", () => (source === "camera" ? stopCamera() : startCamera()));
  $("btnZone").addEventListener("click", () => setZoneMode(!zoneMode));
  $("btnMeasure").addEventListener("click", async () => {
    setMessage("실사 중...");
    try {
      const data = await api("/api/measure", { method: "POST" });
      setMessage(`실사 완료: ${data.level.toFixed(0)}% (${data.elapsed_ms} ms)`);
    } catch (err) { setMessage(err.message, true); }
  });
  $("fileInput").addEventListener("change", (e) => { if (e.target.files[0]) uploadImage(e.target.files[0]); e.target.value = ""; });
  $("btnThreshold").addEventListener("click", async () => {
    try {
      await api("/api/zone/threshold", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ alert_threshold: Number($("inThreshold").value) }) });
      setMessage(`알림 기준을 ${$("inThreshold").value}% 미만으로 바꿨습니다.`);
    } catch (err) { setMessage(err.message, true); }
  });
  $("btnDismiss").addEventListener("click", () => api("/api/restart-compare/dismiss", { method: "POST" }).catch(() => {}));
  window.addEventListener("resize", draw);
  video.addEventListener("resize", fitStage); // 카메라 해상도가 바뀔 때

  updateButtons();
  pollStatus();
})();
