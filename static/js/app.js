// 창고 재고 실사 시스템 — 브라우저 쪽 로직
// - 웹캠 프레임을 서버(/frame)로 보낸다 (최신 프레임 우선, 동시에 하나만 전송)
// - [+ 구역 추가] 후 화면을 드래그해 품목별 구역을 지정한다 (화면 좌표 → 전송 프레임 좌표)
// - /api/status를 주기적으로 읽어 구역 카드, 알림, 실사 로그를 그린다
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const video = $("video"), still = $("still"), overlay = $("overlay"), ctx = overlay.getContext("2d");
  const FRAME_INTERVAL_MS = 100; // 약 10 FPS 전송
  const STATUS_INTERVAL_MS = 250;
  const CAPTURE_MAX_WIDTH = 1280; // 전송 이미지 최대 폭 (작을수록 전송·처리가 빠름)
  const ZONE_COLORS = ["#2B5C8A", "#2F7D6D", "#6A4C93", "#B5651D", "#3B7EA1", "#8E3B5E"];
  const AMBER = "#C27C0E";
  // direction: up = 쌓기(아래→위), right = 꽂기(왼쪽부터), left = 꽂기(오른쪽부터)
  // capacity: 가득 찼을 때 수량 ([장부 시작] 창의 기본값)
  const PRESETS = [
    { name: "A4 용지", prompt: "book", direction: "up", capacity: 10 },
    { name: "복사용지 박스", prompt: "box", direction: "up", capacity: 5 },
    { name: "종이컵", prompt: "paper cup", direction: "up", capacity: "" },
    { name: "노트", prompt: "notebook", direction: "up", capacity: "" },
    { name: "파일철", prompt: "binder", direction: "right", capacity: 10 },
  ];
  const AMBER_RED = "#B42318";
  const DIR_TEXT = { up: "쌓기 ↑", right: "꽂기 →", left: "꽂기 ←" };
  const DIR_HINT = {
    up: "재고가 쌓이는 영역을 드래그하세요. 아래쪽 경계 = 0%, 위쪽 경계 = 100%",
    right: "물건을 세워 꽂는 영역을 드래그하세요. 왼쪽 끝 = 0%, 오른쪽 끝 = 100%",
    left: "물건을 세워 꽂는 영역을 드래그하세요. 오른쪽 끝 = 0%, 왼쪽 끝 = 100%",
  };

  let source = null; // "camera" | "video"(녹화 파일) | "image"
  let stream = null;
  let sending = false;
  let drawing = false, dragStart = null, dragRect = null, zoneMode = false;
  let relocateId = null; // 위치를 다시 지정할 구역 (null이면 새 구역 추가)
  let zoneDrag = null; // 등록된 구역을 끌어 조정하는 중: { id, mode, orig, cur, sx, sy, saving }
  let hoverZoneId = null; // 마우스가 올라가 있는 구역 (손잡이 표시용)
  let candidates = null; // AI 추천 후보 (null = 후보 창 닫힘, [] = 찾지 못함)
  let detecting = false; // 자동 인식 실행 중
  let registering = false; // 후보 등록 중
  let fillTimer = null, refreshSeq = 0; // "현재 재고 가정" 입력 후 재계산 (디바운스, 늦게 온 응답 버리기)
  let videoSerial = 0, autoDetectedFor = 0, videoPlayed = false; // 영상마다 자동 인식은 한 번만, 재생 후 멈췄을 때만
  const CAND_COLORS = ["#E5484D", "#2E9E5B", "#E5822E", "#A34BC8", "#1F9FCB", "#8A8A1A"];
  let status = null;
  let eventFilter = "all";
  let lastEventId = null; // 새 이벤트 토스트용
  let knownAlerts = new Set();
  const cards = new Map(); // zone id → 카드 DOM
  const captureCanvas = document.createElement("canvas");

  // ------------------------------------------------------------ helpers
  function setMessage(text, isError = false) {
    $("message").textContent = text || "";
    $("message").classList.toggle("error", isError);
  }

  async function api(path, options = {}) {
    if (options.json !== undefined) {
      options.headers = { "Content-Type": "application/json" };
      options.body = JSON.stringify(options.json);
      delete options.json;
    }
    const res = await fetch(path, options);
    const data = await res.json().catch(() => ({}));
    if (!res.ok || data.ok === false) throw new Error(data.error || `요청 실패 (${res.status})`);
    return data;
  }

  const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const timeOf = (iso) => (iso ? iso.slice(11, 19) : "--:--:--");
  const pct = (v) => (v == null ? "--" : `${Math.round(v)}`);

  function zoneColor(zoneId) {
    const ids = (status?.zones || []).map((z) => z.id);
    const i = ids.indexOf(zoneId);
    return ZONE_COLORS[(i < 0 ? zoneId : i) % ZONE_COLORS.length];
  }

  // 서버로 보내는 프레임 크기 (구역·선 좌표는 이 크기 기준)
  function captureSize() {
    const vw = video.videoWidth, vh = video.videoHeight;
    if (!vw || !vh) return [0, 0];
    const scale = Math.min(1, CAPTURE_MAX_WIDTH / vw);
    return [Math.round(vw * scale), Math.round(vh * scale)];
  }

  function mediaSize() {
    if (source === "camera" || source === "video") return captureSize();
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

  function updateButtons() {
    const hasMedia = !!source;
    const zones = status?.zones || [];
    $("btnZone").disabled = !hasMedia || zones.length >= (status?.max_zones || 6) || candActive();
    $("btnAutoDetect").disabled = !(hasMedia && sam3Ready() && !zoneMode && !candActive());
    $("btnMeasure").disabled = !(hasMedia && zones.length);
    $("stagePlaceholder").classList.toggle("hidden", hasMedia);
    $("liveTag").classList.toggle("hidden", source !== "camera" && source !== "video");
    $("liveTag").lastChild.textContent = source === "video" ? "VIDEO" : "LIVE";
    $("videoControls").classList.toggle("hidden", source !== "video");
  }

  // ------------------------------------------------------------ camera
  async function startCamera() {
    if (source) stopCamera();
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
    } catch (err) {
      setMessage(`카메라를 열 수 없습니다: ${err.message}`, true);
      return;
    }
    video.srcObject = stream;
    await video.play();
    source = "camera";
    still.classList.add("hidden");
    video.classList.remove("hidden");
    $("btnCamera").textContent = "카메라 끄기";
    $("btnCamera").classList.remove("primary");
    updateButtons();
    setMessage((status?.zones || []).length ? "카메라 연결됨 · 감시를 시작합니다" : "카메라 연결됨 · [+ 구역 추가]로 품목 영역을 지정하세요");
    sendLoop();
  }

  function stopCamera() {
    if (stream) stream.getTracks().forEach((t) => t.stop());
    stream = null;
    source = null;
    video.srcObject = null;
    if (video.src) { video.pause(); URL.revokeObjectURL(video.src); video.removeAttribute("src"); video.load(); }
    $("btnCamera").textContent = "카메라 켜기";
    $("btnCamera").classList.add("primary");
    setZoneMode(false);
    updateButtons();
  }

  async function sendLoop() {
    while (source === "camera" || source === "video") {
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
    if (source === "camera" || source === "video") stopCamera();
    still.src = URL.createObjectURL(file);
    await still.decode();
    source = "image";
    video.classList.add("hidden");
    still.classList.remove("hidden");
    updateButtons();
    const form = new FormData();
    form.append("image", file);
    try {
      const data = await api("/api/upload", { method: "POST", body: form });
      setMessage(data.measured ? `사진 실사 완료 · ${data.results.map((r) => `${r.name} ${pct(r.level)}%`).join(", ")}` : "사진을 불러왔습니다 · 구역을 추가하세요");
    } catch (err) {
      setMessage(err.message, true);
    }
  }

  // ------------------------------------------------------------ video file (녹화 영상으로 시연)
  // 휴대폰으로 찍은 영상을 웹캠 대신 재생한다. 재생 중인 화면을 웹캠과 똑같이 서버로 보낸다.
  // 첫 화면에서 멈춘 상태로 불러오므로, 구역을 먼저 지정한 뒤 [재생]을 누르면 된다.
  async function loadVideo(file) {
    videoSerial += 1;
    videoPlayed = false;
    if (candidates !== null || detecting) { candidates = null; syncCand(); }
    if (source) stopCamera();
    video.srcObject = null;
    video.src = URL.createObjectURL(file);
    video.loop = false;
    try {
      await new Promise((ok, fail) => { video.onloadeddata = ok; video.onerror = () => fail(new Error("이 브라우저에서 재생할 수 없는 형식입니다 (H.264 MP4로 변환하세요)")); });
    } catch (err) { setMessage(err.message, true); return; }
    video.pause();
    video.currentTime = 0;
    source = "video";
    $("videoSeek").max = video.duration || 0;
    updateVideoTime();
    still.classList.add("hidden");
    video.classList.remove("hidden");
    $("btnCamera").textContent = "카메라 켜기";
    $("btnCamera").classList.add("primary");
    updatePlayButton();
    updateButtons();
    setMessage(`동영상 불러옴 · ${file.name} · ${(status?.zones || []).length ? "[재생]을 누르세요" : "구역을 먼저 지정한 뒤 [재생]을 누르세요"}`);
    sendLoop();
  }

  function updatePlayButton() {
    $("btnPlay").textContent = video.paused ? "▶ 재생" : "❚❚ 일시정지";
  }

  $("videoInput").addEventListener("change", (e) => { if (e.target.files[0]) loadVideo(e.target.files[0]); e.target.value = ""; });
  $("btnPlay").addEventListener("click", () => (video.paused ? video.play() : video.pause()));
  $("btnRewind").addEventListener("click", () => { video.pause(); video.currentTime = 0; });
  video.addEventListener("play", () => {
    updatePlayButton();
    videoPlayed = true;
    if (candidates !== null && !detecting && !registering) { candidates = null; syncCand(); } // 화면이 바뀌므로 후보를 지운다
  });
  video.addEventListener("pause", () => { updatePlayButton(); maybeAutoDetect(); });
  video.addEventListener("ended", () => { updatePlayButton(); if (source === "video") setMessage("동영상 재생이 끝났습니다."); });
  // 진행 막대: 드래그하는 동안에는 timeupdate가 막대를 되돌리지 않는다. 재생 상태는 건드리지 않는다.
  let seeking = false;
  function updateVideoTime() {
    if (source !== "video" || !video.duration) return;
    const f = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
    const t = seeking ? Number($("videoSeek").value) : video.currentTime;
    if (!seeking) $("videoSeek").value = video.currentTime;
    $("videoTime").textContent = `${f(t)} / ${f(video.duration)}`;
  }
  video.addEventListener("timeupdate", updateVideoTime);
  video.addEventListener("seeked", updateVideoTime);
  $("videoSeek").addEventListener("pointerdown", () => { seeking = true; });
  $("videoSeek").addEventListener("input", () => {
    seeking = true;
    video.currentTime = Number($("videoSeek").value);
    updateVideoTime();
  });
  const endSeek = () => { seeking = false; updateVideoTime(); };
  $("videoSeek").addEventListener("change", endSeek);
  $("videoSeek").addEventListener("pointerup", endSeek);
  $("videoSeek").addEventListener("pointercancel", endSeek);

  // ------------------------------------------------------------ 자동 품목 인식 (SAM 3)
  const candActive = () => candidates !== null || detecting;
  const sam3Ready = () => status?.segmenter?.active === "sam3" && status.segmenter.status !== "loading";

  function syncStageAlerts() {
    $("stageAlerts").classList.toggle("hidden", zoneMode || candActive());
  }

  function syncCand() {
    $("scanLine").classList.toggle("hidden", !detecting);
    $("scanBadge").classList.toggle("hidden", !detecting);
    const show = candidates !== null && !detecting;
    $("candPanel").classList.toggle("hidden", !show);
    $("zonesPanel").classList.toggle("cand-mode", show);
    if (!show) clearTimeout(fillTimer);
    if (show) renderCandidates();
    hoverZoneId = null;
    overlay.style.cursor = "";
    syncStageAlerts();
    updateButtons();
  }

  function renderCandidates() {
    const list = candidates || [];
    $("candEmpty").classList.toggle("hidden", list.length > 0);
    $("candRegister").classList.toggle("hidden", list.length === 0);
    $("candList").innerHTML = list.map((c, i) => `
      <div class="cand-row${c.checked === false ? " off" : ""}" data-i="${i}">
        <label class="cand-check"><input type="checkbox" class="c-on"${c.checked === false ? "" : " checked"}>
          <i style="background:${CAND_COLORS[i % CAND_COLORS.length]}"></i>${escapeHtml(c.name)}<small>점수 ${Number(c.score).toFixed(2)} · ${c.instances}개 인식</small></label>
        <div class="cand-grid">
          <label>품목 이름<input class="c-name" value="${escapeHtml(c.name)}"></label>
          <label>인식 프롬프트 (영어)<input class="c-prompt" value="${escapeHtml(c.prompt)}"></label>
          <label>측정 방향<select class="c-dir">
            ${Object.entries(DIR_TEXT).map(([v, t]) => `<option value="${v}"${v === c.direction ? " selected" : ""}>${t}</option>`).join("")}
          </select></label>
          <label>알림 기준 (% 미만)<input class="c-thr" type="number" min="1" max="99" value="${escapeHtml(c.threshold)}"></label>
          <label title="지금 재고가 구역의 몇 %를 차지한다고 볼지. 꽉 찬 품목은 100 (여유 공간 없음)">현재 재고 가정 (%)<input class="c-fill" type="number" min="30" max="100" value="${escapeHtml(c.assumed_fill)}"></label>
        </div>
      </div>`).join("");
  }

  $("candList").addEventListener("input", (e) => {
    const row = e.target.closest(".cand-row");
    const c = row && candidates?.[Number(row.dataset.i)];
    if (!c) return;
    if (e.target.classList.contains("c-on")) { c.checked = e.target.checked; row.classList.toggle("off", !e.target.checked); }
    else if (e.target.classList.contains("c-name")) c.name = e.target.value;
    else if (e.target.classList.contains("c-prompt")) c.prompt = e.target.value;
    else if (e.target.classList.contains("c-dir")) c.direction = e.target.value;
    else if (e.target.classList.contains("c-thr")) c.threshold = e.target.value;
    else if (e.target.classList.contains("c-fill")) {
      c.assumed_fill = e.target.value;
      clearTimeout(fillTimer);
      fillTimer = setTimeout(refreshCandidates, 500); // 값을 다 입력한 뒤 후보 구역만 다시 계산한다
    }
  });

  // 후보마다의 "현재 재고 가정" → {품목(카탈로그) 이름: 값}. 범위 밖이면 null.
  function fillsOf(list) {
    const fills = {};
    for (const c of list) {
      const v = Number(c.assumed_fill);
      if (c.assumed_fill === "" || !(v >= 30 && v <= 100)) return null;
      fills[c.catalogName] = v;
    }
    return fills;
  }

  // 현재 재고 가정을 바꿨을 때: 사용자가 고친 값(이름·프롬프트·방향·기준·체크)은 두고 위치·크기만 새로 받는다.
  async function refreshCandidates() {
    if (!candidates || detecting || registering) return;
    const fills = fillsOf(candidates);
    if (!fills) { setMessage("현재 재고 가정은 30~100% 사이로 입력하세요.", true); return; }
    const mine = ++refreshSeq;
    $("candBusy").classList.remove("hidden");
    try {
      const data = await api("/api/auto-detect", { method: "POST", json: { fills } });
      if (mine !== refreshSeq || !candidates || registering) return; // 더 최근 요청이 있거나 창이 닫혔다
      const old = new Map(candidates.map((c) => [c.catalogName, c]));
      const next = data.candidates.map((n) => {
        const c = old.get(n.name);
        if (!c) return { ...n, checked: true, catalogName: n.name };
        Object.assign(c, { x: n.x, y: n.y, w: n.w, h: n.h, score: n.score, instances: n.instances });
        return c;
      });
      const same = next.length === candidates.length && next.every((c, i) => c === candidates[i]);
      candidates = next;
      if (!same) renderCandidates(); // 후보가 늘거나 줄었을 때만 목록을 다시 그린다 (입력 중 포커스 유지)
      setMessage("");
    } catch (err) {
      setMessage(err.message, true);
    } finally {
      if (mine === refreshSeq) $("candBusy").classList.add("hidden");
    }
  }

  async function runAutoDetect(fills = null) {
    if (!source || detecting || registering || zoneMode || zoneDrag) return;
    refreshSeq += 1; // 진행 중이던 재계산 응답은 버린다
    if (source === "video") autoDetectedFor = videoSerial;
    detecting = true;
    candidates = null;
    syncCand();
    setMessage("AI가 품목을 찾는 중...");
    try {
      const data = await api("/api/auto-detect", { method: "POST", json: fills ? { fills } : {} });
      candidates = data.candidates.map((c) => ({ ...c, checked: true, catalogName: c.name }));
      setMessage(candidates.length
        ? `AI가 품목 ${candidates.length}개를 찾았습니다 (${(data.elapsed_ms / 1000).toFixed(1)}초) · 확인 후 [모두 등록]을 누르세요`
        : "품목을 찾지 못했습니다.");
    } catch (err) {
      candidates = null;
      setMessage(err.message, true);
    } finally {
      detecting = false;
      syncCand();
    }
  }

  // 재생한 뒤 사용자가 멈췄고, 구역이 없고, 이 영상에서 아직 자동 인식을 안 했으면 한 번 실행한다.
  function maybeAutoDetect() {
    const ready = () => source === "video" && video.paused && !video.ended && !candActive() && !zoneMode && !zoneDrag
      && autoDetectedFor !== videoSerial && !(status?.zones || []).length && sam3Ready();
    if (!videoPlayed || video.currentTime < 0.1 || !ready()) return; // 처음 불러온 0초 화면·[처음으로]에서는 실행하지 않는다
    const serial = videoSerial;
    setTimeout(() => { if (serial === videoSerial && ready()) runAutoDetect(); }, 500); // 멈춘 화면이 서버에 올라갈 시간을 준다
  }

  async function registerCandidates() {
    if (registering || !candidates) return;
    const picks = candidates.filter((c) => c.checked !== false);
    if (!picks.length) { setMessage("등록할 후보를 선택하세요.", true); return; }
    registering = true;
    clearTimeout(fillTimer);
    refreshSeq += 1;
    $("candRegister").disabled = $("candRetry").disabled = $("candCancel").disabled = true;
    setMessage(`구역 ${picks.length}개 등록 후 초기 실사 중...`);
    let ok = 0;
    const failed = [];
    for (const c of picks) {
      try {
        await api("/api/zones", { method: "POST", json: {
          name: c.name.trim(), prompt: c.prompt.trim(), direction: c.direction, alert_threshold: Number(c.threshold),
          x: c.x, y: c.y, w: c.w, h: c.h,
        } });
        ok += 1;
      } catch (err) {
        failed.push({ c, text: `${c.name}: ${err.message}` });
      }
    }
    registering = false;
    $("candRegister").disabled = $("candRetry").disabled = $("candCancel").disabled = false;
    candidates = failed.length ? failed.map((f) => f.c) : null; // 실패한 후보만 남겨 고칠 수 있게 한다
    syncCand();
    try { await refreshStatus(); } catch (_) { /* 다음 갱신에서 반영 */ }
    if (failed.length) setMessage(`${ok}개 등록, ${failed.length}개 실패 · ${failed.map((f) => f.text).join(" / ")}`, true);
    else setMessage(`AI 추천 구역 ${ok}개를 등록했습니다 · 손잡이로 미세 조정할 수 있습니다`);
  }

  async function loadCatalog() {
    try {
      const data = await api("/api/catalog");
      const caps = Object.fromEntries(PRESETS.map((p) => [p.name, p.capacity]));
      PRESETS.splice(0, PRESETS.length, ...data.items.map((i) => ({ ...i, capacity: caps[i.name] ?? "" })));
      renderPresets();
    } catch (_) { /* 목록을 못 받으면 기본 프리셋을 그대로 쓴다 */ }
  }

  $("btnAutoDetect").addEventListener("click", () => runAutoDetect());
  $("candRetry").addEventListener("click", () => runAutoDetect(candidates && fillsOf(candidates))); // 재고 가정은 유지한 채 다시 찾는다
  $("candRegister").addEventListener("click", registerCandidates);
  const closeCandidates = () => { if (registering) return; candidates = null; syncCand(); setMessage(""); };
  $("candCancel").addEventListener("click", closeCandidates);
  $("candClose").addEventListener("click", closeCandidates);

  // ------------------------------------------------------------ zone add
  function renderPresets() {
    $("presets").innerHTML = PRESETS.map((p, i) => `<button type="button" class="preset" data-i="${i}">${p.name} · ${p.prompt}${p.direction === "up" ? "" : " · 꽂기"}</button>`).join("");
  }

  function suggestName() {
    const used = new Set((status?.zones || []).map((z) => z.name));
    return PRESETS.find((p) => !used.has(p.name)) || { name: `품목 ${used.size + 1}`, prompt: "box", direction: "up", capacity: "" };
  }

  function setZoneMode(on, relocate = null) {
    if (on && candActive()) return;
    zoneMode = on;
    if (on && zoneDrag && !zoneDrag.saving) zoneDrag = null;
    hoverZoneId = null;
    overlay.style.cursor = "";
    syncStageAlerts();
    relocateId = on ? relocate : null;
    overlay.classList.toggle("drawing", on);
    $("btnZone").classList.toggle("active", on && !relocateId);
    $("zoneForm").classList.toggle("hidden", !on || !!relocateId);
    $("relocateHint").classList.toggle("hidden", !relocateId);
    cards.forEach((c, id) => c.classList.toggle("relocating", id === relocateId));
    if (relocateId) {
      const z = (status?.zones || []).find((x) => x.id === relocateId);
      $("relocateName").textContent = z ? z.name : "";
      return;
    }
    if (on) {
      const s = suggestName();
      $("inName").value = s.name;
      $("inPrompt").value = s.prompt;
      $("inDirection").value = s.direction;
      markPreset();
    }
  }

  function markPreset() {
    document.querySelectorAll(".preset").forEach((b) => {
      const p = PRESETS[b.dataset.i];
      b.classList.toggle("on", p.name === $("inName").value && p.prompt === $("inPrompt").value && p.direction === $("inDirection").value);
    });
    $("zfHint").textContent = DIR_HINT[$("inDirection").value];
  }

  $("presets").addEventListener("click", (e) => {
    const b = e.target.closest(".preset");
    if (!b) return;
    const p = PRESETS[b.dataset.i];
    $("inName").value = p.name;
    $("inPrompt").value = p.prompt;
    $("inDirection").value = p.direction;
    markPreset();
  });
  $("inName").addEventListener("input", markPreset);
  $("inPrompt").addEventListener("input", markPreset);
  $("inDirection").addEventListener("change", markPreset);
  $("zoneForm").addEventListener("submit", (e) => e.preventDefault());
  $("zfCancel").addEventListener("click", () => setZoneMode(false));
  $("relocateCancel").addEventListener("click", () => setZoneMode(false));

  function pointer(e) {
    const r = overlay.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  }

  // ---- 등록된 구역을 끌어서 크기·위치 조정 (구역 추가·위치 재지정 모드가 아닐 때)
  const HANDLE = 9, EDGE_PX = 8, MIN_ZONE = 20;
  const CURSORS = { nw: "nwse-resize", se: "nwse-resize", ne: "nesw-resize", sw: "nesw-resize", e: "ew-resize", w: "ew-resize", n: "ns-resize", s: "ns-resize", move: "move" };

  // 마우스 위치(화면 좌표) 아래의 구역과 잡는 위치. 나중에 그려지는 구역이 우선한다.
  function hitTest(px, py) {
    const box = contentBox();
    if (zoneMode || candActive() || !box || !status || !status.frame_size) return null;
    const zones = status.zones || [];
    for (let i = zones.length - 1; i >= 0; i--) {
      const z = zones[i];
      const [sx, sy] = toScreen(z.x, z.y, box);
      const sw = z.w * box.scale, sh = z.h * box.scale;
      const mx = Math.min(EDGE_PX, sw / 3), my = Math.min(EDGE_PX, sh / 3);
      if (px < sx - mx || px > sx + sw + mx || py < sy - my || py > sy + sh + my) continue;
      const dl = Math.abs(px - sx), dr = Math.abs(px - (sx + sw)), dt = Math.abs(py - sy), db = Math.abs(py - (sy + sh));
      const L = dl <= mx && dl <= dr, R = dr <= mx && dr < dl, T = dt <= my && dt <= db, B = db <= my && db < dt;
      const mode = (T ? "n" : B ? "s" : "") + (L ? "w" : R ? "e" : "");
      return { id: z.id, mode: mode || "move" };
    }
    return null;
  }

  // 원래 사각형(프레임 좌표)을 모드에 맞게 dx, dy만큼 옮긴 새 사각형. 프레임 안·최소 크기를 지킨다.
  function applyDrag(o, mode, dx, dy) {
    const [W, H] = status.frame_size;
    const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
    if (mode === "move") return { x: clamp(o.x + dx, 0, W - o.w), y: clamp(o.y + dy, 0, H - o.h), w: o.w, h: o.h };
    let l = o.x, r = o.x + o.w, t = o.y, b = o.y + o.h;
    if (mode.includes("w")) l = clamp(o.x + dx, 0, r - MIN_ZONE);
    if (mode.includes("e")) r = clamp(r + dx, l + MIN_ZONE, W);
    if (mode.includes("n")) t = clamp(o.y + dy, 0, b - MIN_ZONE);
    if (mode.includes("s")) b = clamp(b + dy, t + MIN_ZONE, H);
    return { x: l, y: t, w: r - l, h: b - t };
  }

  function drawHandles(sx, sy, sw, sh, color) {
    ctx.setLineDash([]);
    ctx.fillStyle = "#fff";
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    for (const hx of [sx, sx + sw / 2, sx + sw]) {
      for (const hy of [sy, sy + sh / 2, sy + sh]) {
        if (hx === sx + sw / 2 && hy === sy + sh / 2) continue;
        ctx.fillRect(hx - HANDLE / 2, hy - HANDLE / 2, HANDLE, HANDLE);
        ctx.strokeRect(hx - HANDLE / 2, hy - HANDLE / 2, HANDLE, HANDLE);
      }
    }
  }

  async function finishZoneDrag() {
    const d = zoneDrag;
    if (!d || d.saving) return;
    const rect = { x: Math.round(d.cur.x), y: Math.round(d.cur.y), w: Math.round(d.cur.w), h: Math.round(d.cur.h) };
    const changed = ["x", "y", "w", "h"].some((k) => Math.abs(rect[k] - d.orig[k]) >= 2);
    if (!changed) { zoneDrag = null; return; }
    d.saving = true;
    setMessage("구역 조정 저장 후 다시 실사 중...");
    try {
      const data = await api(`/api/zones/${d.id}/rect`, { method: "PUT", json: rect });
      setMessage(`'${data.zone.name}' 구역을 조정했습니다 · 현재 재고 ${pct(data.zone.level)}%`);
      await refreshStatus();
    } catch (err) {
      setMessage(err.message, true);
    } finally {
      zoneDrag = null;
    }
  }

  overlay.addEventListener("pointerdown", (e) => {
    if (!zoneMode) {
      if (e.button !== 0 || zoneDrag) return;
      const [px, py] = pointer(e);
      const hit = hitTest(px, py);
      const box = contentBox();
      const z = hit && (status.zones || []).find((q) => q.id === hit.id);
      if (!z || !box) return;
      const orig = { x: z.x, y: z.y, w: z.w, h: z.h };
      zoneDrag = { id: z.id, mode: hit.mode, orig, cur: { ...orig }, sx: px, sy: py, saving: false };
      overlay.style.cursor = CURSORS[hit.mode];
      overlay.setPointerCapture(e.pointerId);
      return;
    }
    drawing = true;
    dragStart = pointer(e);
    dragRect = null;
    overlay.setPointerCapture(e.pointerId);
  });
  overlay.addEventListener("pointermove", (e) => {
    if (zoneDrag) {
      if (zoneDrag.saving) return;
      const box = contentBox();
      if (!box || !status?.frame_size) return;
      const [px, py] = pointer(e);
      zoneDrag.cur = applyDrag(zoneDrag.orig, zoneDrag.mode, (px - zoneDrag.sx) / box.scale, (py - zoneDrag.sy) / box.scale);
      return;
    }
    if (!drawing) {
      if (zoneMode) return;
      const hit = hitTest(...pointer(e));
      hoverZoneId = hit ? hit.id : null;
      overlay.style.cursor = hit ? CURSORS[hit.mode] : "";
      return;
    }
    const [x, y] = pointer(e);
    dragRect = { x: Math.min(x, dragStart[0]), y: Math.min(y, dragStart[1]), w: Math.abs(x - dragStart[0]), h: Math.abs(y - dragStart[1]) };
  });
  overlay.addEventListener("pointerleave", () => {
    if (zoneDrag || zoneMode) return;
    hoverZoneId = null;
    overlay.style.cursor = "";
  });
  overlay.addEventListener("pointercancel", () => { if (zoneDrag && !zoneDrag.saving) zoneDrag = null; });
  overlay.addEventListener("pointerup", async () => {
    if (zoneDrag) { await finishZoneDrag(); return; }
    if (!drawing) return;
    drawing = false;
    const box = contentBox();
    if (!dragRect || !box || dragRect.w < 8 || dragRect.h < 8) { dragRect = null; return; }
    const [x1, y1] = toFrame(dragRect.x, dragRect.y, box);
    const [x2, y2] = toFrame(dragRect.x + dragRect.w, dragRect.y + dragRect.h, box);
    const rect = { x: Math.round(x1), y: Math.round(y1), w: Math.round(x2 - x1), h: Math.round(y2 - y1) };
    if (relocateId) {
      const id = relocateId;
      setMessage("구역 위치 저장 후 다시 실사 중...");
      try {
        const data = await api(`/api/zones/${id}/rect`, { method: "PUT", json: rect });
        setZoneMode(false);
        setMessage(`'${data.zone.name}' 구역 위치를 다시 잡았습니다 · 현재 재고 ${pct(data.zone.level)}%`);
        await refreshStatus();
      } catch (err) {
        setMessage(err.message, true);
      } finally {
        dragRect = null;
      }
      return;
    }
    const body = {
      name: $("inName").value.trim(), prompt: $("inPrompt").value.trim(),
      alert_threshold: Number($("inThreshold").value),
      direction: $("inDirection").value,
      ...rect,
    };
    setMessage(`'${body.name}' 구역 저장 후 초기 실사 중...`);
    try {
      const data = await api("/api/zones", { method: "POST", json: body });
      setZoneMode(false);
      setMessage(`'${data.zone.name}' 구역 추가 · 현재 재고 ${pct(data.zone.level)}%`);
      await refreshStatus();
    } catch (err) {
      setMessage(err.message, true);
    } finally {
      dragRect = null;
    }
  });

  // ------------------------------------------------------------ overlay drawing (매 프레임)
  function roundRect(x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  function hexA(hex, a) {
    const n = parseInt(hex.slice(1), 16);
    return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`;
  }

  function draw(now) {
    const W = overlay.clientWidth, H = overlay.clientHeight;
    if (overlay.width !== W || overlay.height !== H) { overlay.width = W; overlay.height = H; }
    ctx.clearRect(0, 0, W, H);
    const box = contentBox();

    if (box && status && status.frame_size) {
      for (const z of status.zones) {
        ctx.globalAlpha = z.id === relocateId || z.id === zoneDrag?.id ? 0.35 : 1;
        const mismatch = z.ledger && z.ledger.state === "mismatch";
        const color = mismatch ? AMBER_RED : z.alert_active ? AMBER : zoneColor(z.id);
        const [sx, sy] = toScreen(z.x, z.y, box);
        const sw = z.w * box.scale, sh = z.h * box.scale;

        const dir = z.direction || "up";
        // 재고가 찬 부분 + 재고 끝선 (쌓기: 가로선, 꽂기: 세로선)
        ctx.fillStyle = hexA(color, 0.2);
        ctx.strokeStyle = color;
        ctx.lineWidth = 3;
        if (dir === "up" && z.top_y != null) {
          const [, ly] = toScreen(0, z.top_y, box);
          ctx.fillRect(sx, ly, sw, sy + sh - ly);
          ctx.beginPath(); ctx.moveTo(sx, ly); ctx.lineTo(sx + sw, ly); ctx.stroke();
        } else if (dir !== "up" && z.edge_x != null) {
          const [ex] = toScreen(z.edge_x, 0, box);
          if (dir === "right") ctx.fillRect(sx, sy, ex - sx, sh);
          else ctx.fillRect(ex, sy, sx + sw - ex, sh);
          ctx.beginPath(); ctx.moveTo(ex, sy); ctx.lineTo(ex, sy + sh); ctx.stroke();
        }
        // 알림 기준선
        ctx.setLineDash([6, 5]);
        ctx.strokeStyle = AMBER;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        if (dir === "up") {
          const ty = sy + sh * (1 - z.alert_threshold / 100);
          ctx.moveTo(sx, ty); ctx.lineTo(sx + sw, ty);
        } else {
          const tx = dir === "right" ? sx + sw * (z.alert_threshold / 100) : sx + sw * (1 - z.alert_threshold / 100);
          ctx.moveTo(tx, sy); ctx.lineTo(tx, sy + sh);
        }
        ctx.stroke();

        // 구역 테두리 (움직임 중이면 점선이 흐른다)
        if (z.state === "moving") {
          ctx.setLineDash([10, 6]);
          ctx.lineDashOffset = -now / 40;
        } else {
          ctx.setLineDash([]);
        }
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.5;
        ctx.strokeRect(sx, sy, sw, sh);
        ctx.setLineDash([]);
        ctx.lineDashOffset = 0;

        // 실사 중: 스캔 라인
        if (z.state === "measuring" && dir !== "up") {
          const t = (now / 900) % 1;
          const x = dir === "right" ? sx + sw * t : sx + sw * (1 - t);
          ctx.fillStyle = hexA("#9CC3E6", 0.35);
          ctx.fillRect(dir === "right" ? Math.max(sx, x - 24) : x, sy, Math.min(24, dir === "right" ? x - sx : sx + sw - x), sh);
          ctx.fillStyle = "#CFE3F5";
          ctx.fillRect(x - 1, sy, 2, sh);
        } else if (z.state === "measuring") {
          const t = (now / 900) % 1;
          const y = sy + sh * t;
          const g = ctx.createLinearGradient(0, y - 24, 0, y);
          g.addColorStop(0, hexA("#9CC3E6", 0));
          g.addColorStop(1, hexA("#9CC3E6", 0.55));
          ctx.fillStyle = g;
          ctx.fillRect(sx, Math.max(sy, y - 24), sw, Math.min(24, y - sy));
          ctx.fillStyle = "#CFE3F5";
          ctx.fillRect(sx, y - 1, sw, 2);
        }

        // 라벨
        const qty = z.ledger && z.ledger.observed_qty != null ? ` · 약 ${z.ledger.observed_qty}개` : "";
        const label = `${mismatch ? "⚠ " : ""}${z.name}  ${pct(z.level)}%${qty}  ${dir === "up" ? "↑" : dir === "right" ? "→" : "←"}`;
        ctx.font = "700 14px Pretendard, 'Noto Sans KR', sans-serif";
        const tw = ctx.measureText(label).width + 18;
        const ly = sy - 30 < 0 ? sy + 4 : sy - 30;
        ctx.fillStyle = color;
        roundRect(sx, ly, tw, 26, 6);
        ctx.fill();
        ctx.fillStyle = "#fff";
        ctx.fillText(label, sx + 9, ly + 18);
        if (!zoneMode && !zoneDrag && z.id === hoverZoneId) drawHandles(sx, sy, sw, sh, color);
      }
      ctx.globalAlpha = 1;

      (candidates || []).forEach((c, i) => {
        if (c.checked === false) return;
        const color = CAND_COLORS[i % CAND_COLORS.length];
        const [cx, cy] = toScreen(c.x, c.y, box);
        const cw = c.w * box.scale, ch = c.h * box.scale;
        ctx.fillStyle = hexA(color, 0.14);
        ctx.fillRect(cx, cy, cw, ch);
        ctx.setLineDash([9, 6]);
        ctx.lineDashOffset = -now / 50;
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.5;
        ctx.strokeRect(cx, cy, cw, ch);
        ctx.setLineDash([]);
        ctx.lineDashOffset = 0;
        const label = `후보 · ${c.name} ${c.prompt} ${Number(c.score).toFixed(2)}`;
        ctx.font = "700 13px Pretendard, 'Noto Sans KR', sans-serif";
        const tw = ctx.measureText(label).width + 16;
        const ly = cy - 28 < 0 ? cy + 4 : cy - 28;
        ctx.fillStyle = color;
        roundRect(cx, ly, tw, 24, 6);
        ctx.fill();
        ctx.fillStyle = "#fff";
        ctx.fillText(label, cx + 8, ly + 17);
      });

      if (zoneDrag) {
        const c = zoneDrag.cur;
        const [px, py] = toScreen(c.x, c.y, box);
        const pw = c.w * box.scale, ph = c.h * box.scale;
        const zc = zoneColor(zoneDrag.id);
        ctx.fillStyle = hexA(zc, 0.15);
        ctx.fillRect(px, py, pw, ph);
        ctx.setLineDash([8, 6]);
        ctx.strokeStyle = "#fff";
        ctx.lineWidth = 2;
        ctx.strokeRect(px, py, pw, ph);
        drawHandles(px, py, pw, ph, zc);
      }
    }

    if (dragRect) {
      ctx.fillStyle = "rgba(156,195,230,.15)";
      ctx.fillRect(dragRect.x, dragRect.y, dragRect.w, dragRect.h);
      ctx.setLineDash([8, 6]);
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 2;
      ctx.strokeRect(dragRect.x, dragRect.y, dragRect.w, dragRect.h);
      ctx.setLineDash([]);
    }
    requestAnimationFrame(draw);
  }

  // ------------------------------------------------------------ status rendering
  const STATE_TEXT = { no_zone: "구역 없음", idle: "감시 중", moving: "움직임 감지", measuring: "실사 중" };
  const KIND_TEXT = {
    increase: "입고", decrease: "반출", alert: "부족", alert_cleared: "해제", motion: "움직임", measure: "실사",
    zone: "구역", zone_removed: "삭제", restart_diff: "재시작 차이", shutdown: "종료", error: "오류", setting: "설정",
    ledger: "전표", mismatch: "불일치", mismatch_cleared: "일치", diagnostic: "진단",
  };
  const FILTERS = {
    all: null,
    flow: ["increase", "decrease", "measure", "restart_diff"],
    ledger: ["ledger", "mismatch", "mismatch_cleared"],
    alert: ["alert", "alert_cleared", "mismatch", "mismatch_cleared", "restart_diff", "error"],
  };

  function render() {
    if (!status) return;
    const zones = status.zones || [];

    // 상단 배지
    const seg = status.segmenter || {};
    const segBadge = $("segBadge");
    segBadge.className = "chip" + (seg.status === "loading" ? " busy" : seg.status === "fallback" || seg.status === "error" ? " warn" : "");
    segBadge.textContent = seg.status === "loading" ? "SAM 3 불러오는 중…" : seg.status === "fallback" ? "SAM 3 실패 → 배경차이" : seg.active === "sam3" ? "SAM 3" : "배경차이 모드";
    segBadge.title = seg.error || "";
    const st = $("stateBadge");
    st.className = "chip" + (status.state === "no_zone" ? " muted" : status.state === "idle" ? "" : " busy");
    st.querySelector("b").textContent = STATE_TEXT[status.state] || status.state;

    // KPI
    $("kpiZones").textContent = zones.length;
    $("kpiZonesMax").textContent = `/ ${status.max_zones || 6}`;
    $("kpiAlerts").textContent = status.alerts.length;
    $("kpiAlertCard").classList.toggle("alerting", status.alerts.length > 0);
    $("kpiIn").textContent = status.today?.increase ?? 0;
    $("kpiOut").textContent = status.today?.decrease ?? 0;
    const mismatches = status.mismatches || [];
    const pending = zones.filter((z) => z.ledger && z.ledger.state === "pending").length;
    $("kpiMismatch").textContent = mismatches.length;
    $("kpiMismatchCard").classList.toggle("mismatching", mismatches.length > 0);
    $("kpiPending").textContent = pending ? `확인 중 ${pending}` : "";

    // 움직임 수치 (가장 많이 움직인 구역)
    const top = zones.reduce((a, z) => (!a || z.motion > a.motion ? z : a), null);
    $("motionText").textContent = top ? `변화량 ${top.motion.toFixed(1)} · Optical Flow ${top.flow.toFixed(1)}px` : "";

    renderZoneCards(zones);
    renderAlerts(status.alerts, mismatches);
    renderEvents(status.events || [], status.events_important || []);
    renderCompare(status.restart_compare || []);
    updateButtons();
  }

  function renderZoneCards(zones) {
    const list = $("zoneList");
    $("zoneEmpty").classList.toggle("hidden", zones.length > 0);
    $("zonesMeta").textContent = zones.length ? `${zones.length}개 품목` : "";
    $("btnClearZones").classList.toggle("hidden", !zones.length);
    const alive = new Set(zones.map((z) => z.id));
    for (const [id, card] of cards) if (!alive.has(id)) { card.remove(); cards.delete(id); }

    zones.forEach((z, i) => {
      let card = cards.get(z.id);
      if (!card) {
        card = $("zoneCardTpl").content.firstElementChild.cloneNode(true);
        card.dataset.id = z.id;
        bindCard(card, z.id);
        cards.set(z.id, card);
      }
      if (list.children[i] !== card) list.insertBefore(card, list.children[i] || null);
      updateCard(card, z);
    });
  }

  function bindCard(card, zoneId) {
    card.querySelector(".zc-measure").addEventListener("click", async () => {
      try {
        const data = await api("/api/measure", { method: "POST", json: { zone_id: zoneId } });
        const r = data.results[0];
        setMessage(`${r.name} 실사 완료 · ${pct(r.level)}% (${r.elapsed_ms} ms)`);
      } catch (err) { setMessage(err.message, true); }
    });
    const input = card.querySelector(".zc-thr input");
    const apply = async () => {
      try {
        await api(`/api/zones/${zoneId}`, { method: "PATCH", json: { alert_threshold: Number(input.value) } });
        setMessage(`알림 기준을 ${input.value}% 미만으로 바꿨습니다.`);
        input.blur();
      } catch (err) { setMessage(err.message, true); }
    };
    input.addEventListener("change", apply);
    input.addEventListener("keydown", (e) => { if (e.key === "Enter") input.blur(); });
    const ledger = async (kind) => {
      const qtyInput = card.querySelector(".zl-qty");
      const name = card.querySelector(".zc-name").textContent;
      try {
        const data = await api(`/api/zones/${zoneId}/ledger`, { method: "POST", json: { kind, qty: Number(qtyInput.value) } });
        const L = data.zone.ledger;
        setMessage(`${name} · ${{ in: "입고 전표", out: "출고 전표", set: "장부 설정", adjust: "재고 조정" }[kind]} 완료 · 장부 ${L.book_qty}개`);
        await refreshStatus();
      } catch (err) { setMessage(err.message, true); }
    };
    card.querySelector(".zl-in").addEventListener("click", () => ledger("in"));
    card.querySelector(".zl-out").addEventListener("click", () => ledger("out"));
    card.querySelector(".zl-adjust").addEventListener("click", () => ledger("adjust"));

    // ---- [장부 시작]: 최대 수량·초기 장부 수량·허용 오차를 한 번에 입력
    const zone = () => (status?.zones || []).find((x) => x.id === zoneId);
    const form = card.querySelector(".zl-start");
    const cap = form.querySelector(".zs-cap");
    const book = form.querySelector(".zs-book");
    const tol = form.querySelector(".zs-tol");
    const hint = form.querySelector(".zs-hint");
    const calcBook = () => {
      const z = zone();
      const c = Number(cap.value);
      return z && z.level != null && c > 0 ? Math.round((z.level / 100) * c) : 0;
    };
    const updateHint = () => {
      const z = zone();
      if (!z || z.level == null) { hint.textContent = "아직 실사 결과가 없습니다 · 초기 장부 수량을 직접 입력하세요"; return; }
      hint.textContent = z.level <= 0
        ? "현재 재고 없음 → 0개로 시작"
        : `현재 재고율 ${pct(z.level)}% → 실사 약 ${calcBook()}개`;
    };
    const openForm = () => {
      const z = zone();
      const preset = PRESETS.find((p) => p.name === z?.name && p.capacity);
      cap.value = preset ? preset.capacity : 10;
      tol.value = 1;
      book.value = calcBook();
      book.dataset.edited = "";
      updateHint();
      form.classList.remove("hidden");
      card.dataset.starting = "1";
      cap.focus();
    };
    const closeForm = () => { form.classList.add("hidden"); delete card.dataset.starting; };
    card.querySelector(".zl-startbtn").addEventListener("click", () => (form.classList.contains("hidden") ? openForm() : closeForm()));
    card.querySelector(".zs-cancel").addEventListener("click", closeForm);
    cap.addEventListener("input", () => { if (!book.dataset.edited) book.value = calcBook(); updateHint(); });
    book.addEventListener("input", () => { book.dataset.edited = "1"; });
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const name = card.querySelector(".zc-name").textContent;
      try {
        const data = await api(`/api/zones/${zoneId}/ledger/start`, {
          method: "POST",
          json: { capacity: Number(cap.value), book_qty: Number(book.value), tolerance: Number(tol.value) },
        });
        closeForm();
        setMessage(`${name} · 장부 시작 · 최대 ${data.zone.capacity}개 · 기초 재고 ${data.zone.ledger.book_qty}개`);
        await refreshStatus();
      } catch (err) { setMessage(err.message, true); }
    });
    card.querySelector(".zc-ledgerset").addEventListener("click", async () => {
      const z = zone();
      if (z && z.ledger && !["off", "unset"].includes(z.ledger.state)) {
        if (!confirm(`'${z.name}' 구역의 장부를 끌까요? 재고율 감시는 계속되고, 전표 기록은 남습니다.`)) return;
        try {
          await api(`/api/zones/${zoneId}`, { method: "PATCH", json: { capacity: null } });
          setMessage(`${z.name} · 장부를 껐습니다.`);
          await refreshStatus();
        } catch (err) { setMessage(err.message, true); }
      } else if (form.classList.contains("hidden")) openForm();
      else closeForm();
    });
    card.querySelector(".zc-move").addEventListener("click", () => {
      if (!source) { setMessage("카메라나 동영상을 먼저 켜세요.", true); return; }
      setZoneMode(relocateId !== zoneId, zoneId);
    });
    card.querySelector(".zc-delete").addEventListener("click", async () => {
      const name = card.querySelector(".zc-name").textContent;
      if (!confirm(`'${name}' 구역을 삭제할까요? 기록은 남고 감시만 멈춥니다.`)) return;
      try {
        await api(`/api/zones/${zoneId}`, { method: "DELETE" });
        setMessage(`'${name}' 구역을 삭제했습니다.`);
        await refreshStatus();
      } catch (err) { setMessage(err.message, true); }
    });
  }

  function updateCard(card, z) {
    const color = zoneColor(z.id);
    card.style.setProperty("--zc", color);
    card.classList.toggle("low", z.alert_active);
    card.querySelector(".zc-name").textContent = z.name;
    card.querySelector(".zc-prompt").textContent = `"${z.prompt}" · ${DIR_TEXT[z.direction || "up"]}`;
    const pill = card.querySelector(".zc-pill");
    const [pillText, pillCls] = z.state === "measuring" ? ["실사 중", "measuring"] : z.state === "moving" ? ["움직임 감지", "moving"]
      : z.alert_active ? ["재고 부족", "low"] : z.level == null ? ["대기", "moving"] : ["정상", ""];
    pill.textContent = pillText;
    pill.className = `zc-pill ${pillCls}`;
    card.querySelector(".zc-level").textContent = `${pct(z.level)}%`;
    card.querySelector(".zc-fill").style.width = `${Math.max(0, Math.min(100, z.level ?? 0))}%`;
    card.querySelector(".zc-tick").style.left = `calc(${z.alert_threshold}% - 1px)`;
    const meta = card.querySelector(".zc-meta");
    meta.textContent = timeOf(z.last_measured_at);
    meta.title = `마지막 실사 ${timeOf(z.last_measured_at)} · SAM 인식 ${z.instances}개`;
    const input = card.querySelector(".zc-thr input");
    if (document.activeElement !== input) input.value = z.alert_threshold;
    renderSpark(card.querySelector(".zc-spark"), z.history || [], z, z.alert_active ? AMBER : color);
    updateLedger(card, z);
  }

  const LEDGER_PILL = { waiting: "실사 대기", match: "일치", pending: "확인 중", mismatch: "불일치" };
  const CAUSE_TEXT = { txn: "전표 처리 후 실물 재고 변화 미확인", loss: "원인 추정: 미등록 반출", gain: "원인 추정: 미등록 입고" };

  function updateLedger(card, z) {
    const box = card.querySelector(".zc-ledger");
    const L = z.ledger || { state: "off" };
    const off = L.state === "off" || L.state === "unset";  // 장부가 꺼진 구역 (capacity 또는 장부 수량 없음)
    box.className = `zc-ledger ${off ? "off" : L.state}`;
    card.querySelector(".zl-offrow").classList.toggle("hidden", !off);
    card.querySelector(".zl-row").classList.toggle("hidden", off);
    card.querySelector(".zl-actions").classList.toggle("hidden", off);
    if (off) return;
    card.querySelector(".zl-start").classList.add("hidden");
    delete card.dataset.starting;
    const obs = L.observed_qty == null ? "--" : L.observed_qty;
    const d = L.diff;
    const diff = d == null || d === 0 ? "" : `<em class="${d < 0 ? "neg" : "pos"}">(${d > 0 ? "+" : "−"}${Math.abs(d)})</em>`;
    let text = `장부 <b>${L.book_qty}</b>개 · 실사 약 <b>${obs}</b>개 ${diff}`;
    if ((L.state === "pending" || L.state === "mismatch") && L.cause) text += `<span class="zl-cause">${CAUSE_TEXT[L.cause]}</span>`;
    const t = card.querySelector(".zl-text");
    if (t.dataset.html !== text) { t.innerHTML = text; t.dataset.html = text; }
    const pill = card.querySelector(".zl-pill");
    const grace = status?.mismatch_grace_sec;
    pill.textContent = L.state === "pending" && L.pending_sec != null && grace
      ? `확인 중 ${Math.min(Math.floor(L.pending_sec), grace)}/${Math.round(grace)}초`
      : LEDGER_PILL[L.state] || L.state;
    pill.className = `zl-pill ${L.state}`;
  }

  function renderSpark(svg, points, z, color) {
    if (!points.length) { svg.innerHTML = ""; return; }
    const n = points.length;
    const xs = (i) => (n === 1 ? 60 : (i / (n - 1)) * 116 + 2);
    const ys = (v) => 32 - (v / 100) * 30;
    const line = points.map((p, i) => `${xs(i).toFixed(1)},${ys(p.level).toFixed(1)}`).join(" ");
    const last = points[n - 1];
    svg.innerHTML =
      `<polygon points="${xs(0)},33 ${line} ${xs(n - 1)},33" fill="${color}" fill-opacity=".1"/>` +
      `<line x1="0" x2="120" y1="${ys(z.alert_threshold)}" y2="${ys(z.alert_threshold)}" stroke="${AMBER}" stroke-dasharray="3 3" stroke-width="1"/>` +
      `<polyline points="${line}" fill="none" stroke="${color}" stroke-width="1.8" stroke-linejoin="round"/>` +
      `<circle cx="${xs(n - 1)}" cy="${ys(last.level)}" r="2.6" fill="${color}"/>`;
  }

  function renderAlerts(alerts, mismatches) {
    const zoneOf = (id) => (status?.zones || []).find((z) => z.id === id);
    const mismatchLine = (a) => {
      const z = zoneOf(a.zone_id);
      const d = z?.ledger?.diff;
      return `⚠ ${z ? z.name : "구역"} · 장부 불일치${d == null ? "" : ` (${d > 0 ? "+" : d < 0 ? "−" : ""}${Math.abs(d)}개)`}`;
    };
    const lowLine = (a) => {
      const z = zoneOf(a.zone_id);
      return `⚠ ${z ? z.name : "구역"} · 재고 부족${z ? ` (${z.alert_threshold}% 미만)` : ""}`;
    };
    const html =
      mismatches.map((a) => `<div class="stage-alert mismatch" title="${escapeHtml(a.message)}">${escapeHtml(mismatchLine(a))}</div>`).join("") +
      alerts.map((a) => `<div class="stage-alert" title="${escapeHtml(a.message)}">${escapeHtml(lowLine(a))}</div>`).join("");
    if ($("stageAlerts").dataset.html !== html) { $("stageAlerts").innerHTML = html; $("stageAlerts").dataset.html = html; }
    const now = new Set([...alerts.map((a) => `a${a.zone_id}`), ...mismatches.map((a) => `m${a.zone_id}`)]);
    if ([...now].some((id) => !knownAlerts.has(id))) beep();
    knownAlerts = now;
  }

  function renderEvents(events, important = []) {
    // 새 입고·반출·부족 이벤트는 카메라 화면 위 토스트로도 보여 준다
    if (lastEventId !== null) {
      events.filter((e) => e.id > lastEventId && ["increase", "decrease", "alert", "ledger", "mismatch"].includes(e.kind)).reverse().forEach(toast);
    }
    if (events.length) lastEventId = Math.max(lastEventId ?? 0, events[0].id);

    const kinds = FILTERS[eventFilter];
    const shown = kinds ? important.filter((e) => kinds.includes(e.kind)) : events; // 탭은 motion을 뺀 최근 기록에서 거른다
    const html = shown.length ? shown.map((e) => {
      const zone = e.zone_name ? `<span class="ev-zone"><i style="background:${zoneColor(e.zone_id)}"></i>${escapeHtml(e.zone_name)}</span>` : "";
      return `<li class="${e.kind}"><time>${timeOf(e.created_at)}</time><span class="ev-tag ${e.kind}">${KIND_TEXT[e.kind] || e.kind}</span>` +
        `<span class="ev-body">${zone}${escapeHtml(e.message)}</span></li>`;
    }).join("") : `<li class="none">기록이 없습니다</li>`;
    if ($("events").dataset.html !== html) { $("events").innerHTML = html; $("events").dataset.html = html; }
  }

  function toast(e) {
    const el = document.createElement("div");
    el.className = `toast ${e.kind}`;
    el.innerHTML = `<i class="t-dot" style="background:${zoneColor(e.zone_id)}"></i><b>${KIND_TEXT[e.kind]}</b><span>${escapeHtml(e.zone_name || "")} · ${escapeHtml(e.message)}</span>`;
    $("toasts").prepend(el);
    setTimeout(() => el.classList.add("fade"), 3600);
    setTimeout(() => el.remove(), 4100);
  }

  function renderCompare(items) {
    $("compareModal").classList.toggle("hidden", !items.length);
    if (!items.length) return;
    const key = items.map((c) => `${c.zone_id}:${c.after.image}`).join("|");
    if ($("compareList").dataset.key === key) return;
    $("compareList").dataset.key = key;
    $("compareList").innerHTML = items.map((c) => {
      const sign = c.diff > 0 ? "+" : "";
      return `<div class="compare-item">
        <p class="compare-text"><b>${escapeHtml(c.name)}</b> · 서버가 꺼져 있던 동안 재고가 ${pct(c.before.level)}% → ${pct(c.after.level)}% (<b>${sign}${Math.round(c.diff)}%p</b>) 변했습니다. 기록되지 않은 입출고가 있었는지 확인하세요.</p>
        <div class="compare-grid">
          <figure>${c.before.image ? `<img src="/snapshots/${encodeURIComponent(c.before.image)}" alt="서버 종료 시 화면">` : ""}<figcaption>서버 종료 시 · ${c.before.at.replace("T", " ")} · ${pct(c.before.level)}%</figcaption></figure>
          <figure>${c.after.image ? `<img src="/snapshots/${encodeURIComponent(c.after.image)}" alt="재시작 후 화면">` : ""}<figcaption>재시작 후 · ${c.after.at.replace("T", " ")} · ${pct(c.after.level)}%</figcaption></figure>
        </div></div>`;
    }).join("");
  }

  let audioCtx = null;
  function beep() {
    try {
      audioCtx = audioCtx || new AudioContext();
      [0, 0.18].forEach((delay) => {
        const o = audioCtx.createOscillator(), g = audioCtx.createGain();
        const t = audioCtx.currentTime + delay;
        o.frequency.value = 880;
        g.gain.setValueAtTime(0.1, t);
        g.gain.exponentialRampToValueAtTime(0.001, t + 0.15);
        o.connect(g).connect(audioCtx.destination);
        o.start(t); o.stop(t + 0.15);
      });
    } catch (_) { /* 소리는 선택 사항 */ }
  }

  async function refreshStatus() {
    const res = await fetch("/api/status");
    status = await res.json();
    render();
  }

  async function pollStatus() {
    try { await refreshStatus(); } catch (_) { /* 서버 재시작 중 */ }
    setTimeout(pollStatus, STATUS_INTERVAL_MS);
  }

  function tickClock() {
    const d = new Date();
    const two = (n) => String(n).padStart(2, "0");
    $("clock").textContent = `${d.getFullYear()}.${two(d.getMonth() + 1)}.${two(d.getDate())}  ${two(d.getHours())}:${two(d.getMinutes())}:${two(d.getSeconds())}`;
  }

  // ------------------------------------------------------------ buttons
  $("btnCamera").addEventListener("click", () => (source === "camera" ? stopCamera() : startCamera()));
  $("btnZone").addEventListener("click", () => setZoneMode(!zoneMode));
  $("btnMeasure").addEventListener("click", async () => {
    setMessage("전체 구역 실사 중...");
    try {
      const data = await api("/api/measure", { method: "POST", json: {} });
      setMessage(`전체 실사 완료 · ${data.results.map((r) => `${r.name} ${pct(r.level)}%`).join(" · ")}`);
    } catch (err) { setMessage(err.message, true); }
  });
  $("fileInput").addEventListener("change", (e) => { if (e.target.files[0]) uploadImage(e.target.files[0]); e.target.value = ""; });
  $("eventTabs").addEventListener("click", (e) => {
    const tab = e.target.closest(".tab");
    if (!tab) return;
    eventFilter = tab.dataset.filter;
    document.querySelectorAll("#eventTabs .tab").forEach((t) => t.classList.toggle("active", t === tab));
    delete $("events").dataset.html;
    render();
  });
  $("btnClearZones").addEventListener("click", async () => {
    const n = (status?.zones || []).length;
    if (!n || !confirm(`구역 ${n}개를 모두 삭제할까요? 기록은 남고 감시만 멈춥니다.`)) return;
    try {
      await api("/api/zones", { method: "DELETE" });
      setZoneMode(false);
      setMessage("모든 구역을 삭제했습니다. [+ 구역 추가]로 다시 지정하세요.");
      await refreshStatus();
    } catch (err) { setMessage(err.message, true); }
  });
  $("btnDismiss").addEventListener("click", () => api("/api/restart-compare/dismiss", { method: "POST" }).then(refreshStatus).catch(() => {}));
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    if (zoneDrag && !zoneDrag.saving) { zoneDrag = null; overlay.style.cursor = ""; return; }
    if (candidates !== null && !detecting && !registering) { candidates = null; syncCand(); return; }
    if (zoneMode) setZoneMode(false);
  });

  renderPresets();
  loadCatalog();
  updateButtons();
  tickClock();
  setInterval(tickClock, 1000);
  requestAnimationFrame(draw);
  pollStatus();
})();
