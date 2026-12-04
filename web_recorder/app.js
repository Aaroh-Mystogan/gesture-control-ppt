// Web recorder: instructions -> details -> camera check -> recording with random sign prompts
// -> save. Same overlay and readout as the desktop recorder (record_own.py); the recorded
// video itself is the raw, UN-mirrored camera stream (no overlay, no audio).
import {
  APP_VERSION, GESTURES, COMMANDS, HAND_EDGES, describeShape, GuessSmoother, InkCanvas,
  makeSchedule, scheduleLength, slug,
} from "./logic.js";
import { CLOUD_ENABLED, uploadSession, getCode, saveCode, checkCode } from "./cloud.js";

const TASKS_VER = "0.10.14";
const TASKS_URL = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${TASKS_VER}`;
const MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);   // lead / gap / tail / talk: test overrides
const num = (k, d) => (params.has(k) ? Number(params.get(k)) : d);
const video = $("video"), canvas = $("overlay"), ctx = canvas.getContext("2d");

let stream = null, landmarker = null, lmStatus = "not loaded", loopRunning = false;
let state = "idle";                 // idle | check | recording | stopping | done
let form = null, session = null, recorder = null, chunks = [];
let last = null;                    // newest hand: {lms, hand, d, guess, cls}
let lastVideoTime = -1, lastTs = 0;
const clsOf = {};                   // readout text -> class
const smoother = new GuessSmoother(7);
const ink = new InkCanvas();

// ---------------------------------------------------------------- screens
function show(id) {
  for (const s of ["s-intro", "s-form", "s-cam", "s-done"]) $(s).classList.toggle("hidden", s !== id);
  window.scrollTo(0, 0);
}
function setStatus(msg) { $("status").textContent = msg; }

// Photos of the signs: web_recorder/images/<key>.jpg (or .png/.jpeg/.webp), keys = next, prev,
// pen_on, write, pen_off. Any missing photo falls back to the emoji.
const IMG_KEYS = [...COMMANDS];
const imgSrc = {};
function findImages() {
  const exts = ["jpg", "jpeg", "png", "webp"];
  return Promise.all(IMG_KEYS.map((k) => new Promise((done) => {
    const tryExt = (i) => {
      if (i >= exts.length) return done();
      const im = new Image();
      im.onload = () => { imgSrc[k] = im.src; done(); };
      im.onerror = () => tryExt(i + 1);
      im.src = `images/${k}.${exts[i]}`;
    };
    tryExt(0);
  })));
}
function iconHtml(k) {
  if (imgSrc[k]) return `<img src="${imgSrc[k]}" alt="${GESTURES[k].word}">`;
  const g = GESTURES[k];
  return `<span class="icon" style="transform:rotate(${g.rot}deg)">${g.icon}</span>`;
}

function renderSigns() {
  const card = (k, word, how, extra = "") =>
    `<div class="sign ${extra}">${iconHtml(k)}<div class="word">${word}</div><div class="how">${how}</div></div>`;
  $("sign-cards").innerHTML = COMMANDS.map((k) => card(k, GESTURES[k].word, GESTURES[k].how)).join("");
}

// ---------------------------------------------------------------- intro + form
$("consent").addEventListener("change", (e) => { $("b-intro").disabled = !e.target.checked; });
$("b-intro").addEventListener("click", () => show("s-form"));
if (CLOUD_ENABLED && !getCode()) $("code-row").classList.remove("hidden");
$("b-form-back").addEventListener("click", () => show("s-intro"));
$("f-details").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fd = new FormData(e.target);
  const err = $("form-error");
  err.classList.add("hidden");
  if (CLOUD_ENABLED) {                       // check the access code BEFORE recording
    const code = $("f-code").value.trim() || getCode();
    if (!code) { err.textContent = "Enter the access code from the researchers."; err.classList.remove("hidden"); return; }
    const res = await checkCode(code);
    if (res === "wrong") { err.textContent = "That access code isn't right - check the link the researchers sent you."; err.classList.remove("hidden"); return; }
    saveCode(code);
    if (res === "offline") setStatus("Couldn't reach the upload server - you can still record and download the files.");
  }
  form = {
    name: $("f-name").value.trim(),
    location: fd.get("location"),
    place: $("f-place").value.trim(),
    device: fd.get("device"),
    hand: fd.get("hand"),
    lighting: $("f-light").value,
    mode: $("f-mode").value,
    reps: Math.max(1, Math.min(6, parseInt($("f-reps").value, 10) || 3)),
  };
  startCamera();
});

// ---------------------------------------------------------------- camera + MediaPipe
async function startCamera() {
  show("s-cam");
  setCamUi("check");
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setStatus("This browser can't use the camera here. Open the page over https (or localhost) in Chrome, Edge, Safari or Firefox.");
    return;
  }
  try {
    if (!stream) {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
        audio: false,
      });
    }
  } catch (err) {
    setStatus(`Camera not available (${err.name}). Allow camera access for this page and reload.`);
    return;
  }
  video.srcObject = stream;
  try { await video.play(); } catch { /* autoplay is muted; ignore */ }
  $("b-start").disabled = false;
  if (!landmarker && lmStatus !== "loading") loadLandmarker();
  if (!loopRunning) { loopRunning = true; requestAnimationFrame(loop); }
}

function stopCamera() {
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  video.srcObject = null;
}

async function loadLandmarker() {
  lmStatus = "loading";
  setStatus("Loading hand tracking...");
  try {
    if (window.__testLandmarker) { landmarker = window.__testLandmarker; }      // automated tests
    else {
      const { FilesetResolver, HandLandmarker } = await import(`${TASKS_URL}/vision_bundle.mjs`);
      const files = await FilesetResolver.forVisionTasks(`${TASKS_URL}/wasm`);
      const opts = (delegate) => ({
        baseOptions: { modelAssetPath: MODEL_URL, delegate },
        runningMode: "VIDEO", numHands: 1,
        minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5,
      });
      try { landmarker = await HandLandmarker.createFromOptions(files, opts("GPU")); }
      catch { landmarker = await HandLandmarker.createFromOptions(files, opts("CPU")); }
    }
    lmStatus = "ready";
    setStatus("Hand tracking ready.");
  } catch (err) {
    lmStatus = "failed";
    console.error(err);
    setStatus("Hand tracking couldn't load (no internet?). You can still record - the video is what matters.");
  }
}

function loop() {
  const now = performance.now();
  if (landmarker && video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const ts = Math.max(now, lastTs + 1);
    lastTs = ts;
    let res = null;
    try { res = landmarker.detectForVideo(video, ts); } catch (err) { console.warn(err); }
    onResult(res, now);
  }
  if (state === "recording") tickRecording(now);
  draw(now);
  if (stream) requestAnimationFrame(loop); else loopRunning = false;
}

function onResult(res, now) {
  const rec = state === "recording";
  if (rec) session.nDet += 1;
  if (!res || !res.landmarks || !res.landmarks.length) {
    last = null;
    smoother.reset();
    ink.update(now / 1000, null, null);
    return;
  }
  const lms = res.landmarks[0].map((p) => [p.x, p.y, p.z]);
  const hand = (res.handedness && res.handedness[0] && res.handedness[0][0] && res.handedness[0][0].categoryName) || "";
  const d = describeShape(lms);
  clsOf[d.guess] = d.cls;
  const guess = smoother.push(d.guess);
  last = { lms, hand, d, guess, cls: clsOf[guess] };
  const ev = ink.update(now / 1000, last.cls, [lms[8][0], lms[8][1]]);
  if (rec) {
    const t = (now - session.t0) / 1000;
    session.nHand += 1;
    session.landmarks.push([+t.toFixed(3), hand, lms.map((q) => q.map((v) => +v.toFixed(4)))]);
    if (ev) session.pen_events.push({ t: +t.toFixed(3), event: ev });
  }
}

// ---------------------------------------------------------------- drawing (same look as the desktop recorder)
function draw(now) {
  const w = video.videoWidth, h = video.videoHeight;
  if (!w || !h) return;
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  ctx.clearRect(0, 0, w, h);
  const s = w / 640;                                   // desktop drew at 640 px wide
  // red ink (raw coords; the whole canvas is mirrored by CSS, like the video)
  ctx.strokeStyle = ctx.fillStyle = "rgb(255,0,0)";
  ctx.lineWidth = 5 * s; ctx.lineCap = ctx.lineJoin = "round";
  for (const st of ink.strokes) {
    if (st.length === 1) { ctx.beginPath(); ctx.arc(st[0][0] * w, st[0][1] * h, 3.5 * s, 0, 7); ctx.fill(); continue; }
    ctx.beginPath();
    st.forEach(([x, y], i) => (i ? ctx.lineTo(x * w, y * h) : ctx.moveTo(x * w, y * h)));
    ctx.stroke();
  }
  // pen badge + hold bar
  $("pen-badge").textContent = ink.penOn ? "PEN ON" : "PEN OFF (OK sign to start)";
  $("pen-badge").classList.toggle("on", ink.penOn);
  const [kind, prog] = ink.holdProgress(now / 1000);
  $("hold").classList.toggle("hidden", !(prog > 0));
  $("hold").classList.toggle("fist", kind === "fist");
  $("hold-fill").style.width = `${Math.round(prog * 100)}%`;
  $("hold-text").textContent = kind === "ok" ? "hold OK sign: pen ON" : "hold fist: erase + pen OFF";

  const haveTracker = lmStatus === "ready";
  $("nohand").classList.toggle("hidden", !haveTracker || !!last);
  $("readout").classList.toggle("hidden", !last);
  if (!last) return;
  const pts = last.lms.map(([x, y]) => [x * w, y * h]);
  ctx.strokeStyle = "rgb(0,255,0)"; ctx.lineWidth = 2 * s;
  ctx.beginPath();
  for (const [a, b] of HAND_EDGES) { ctx.moveTo(...pts[a]); ctx.lineTo(...pts[b]); }
  ctx.stroke();
  pts.forEach(([x, y], i) => {
    ctx.fillStyle = i === 4 ? "rgb(255,0,255)" : "rgb(255,0,0)";
    ctx.beginPath(); ctx.arc(x, y, (i === 4 || i === 8 ? 7 : 4) * s, 0, 7); ctx.fill();
  });
  $("r-guess").textContent = last.guess;
  $("r-thumb").textContent = `thumb: ${last.d.thumb}  (${last.d.thumbAngle} deg)`;
  $("r-fingers").textContent = `fingers up: ${last.d.fingers.join(", ") || "none"}`;
}

// ---------------------------------------------------------------- recording
function setCamUi(mode) {
  const rec = mode === "recording";
  $("cam-help").classList.toggle("hidden", rec);
  $("b-cam-back").classList.toggle("hidden", rec);
  $("b-start").classList.toggle("hidden", rec);
  $("b-missed").classList.toggle("hidden", !rec || form.mode === "talk");
  $("b-stop").classList.toggle("hidden", !rec);
  $("rec").classList.toggle("hidden", !rec);
  if (!rec) { $("prompt").classList.add("hidden"); $("talk-hint").classList.add("hidden"); }
  state = mode;
}

function pickMime() {
  const opts = ["video/mp4;codecs=avc1.42E01E", "video/mp4", "video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"];
  return window.MediaRecorder ? opts.find((m) => MediaRecorder.isTypeSupported(m)) || "" : "";
}

function startRecording() {
  if (!window.MediaRecorder) { setStatus("This browser can't record video. Please use Chrome, Edge, Firefox or a recent Safari."); return; }
  const seed = Math.floor(Math.random() * 2 ** 31);
  const talk = form.mode === "talk";
  const schedule = talk ? [] : makeSchedule(COMMANDS, form.reps, seed, num("lead", 15), [num("gap", 8), num("gap2", 14)]);
  const duration = talk ? num("talk", 180) : scheduleLength(schedule, num("tail", 8));
  const started = new Date();
  const stamp = started.toISOString().slice(0, 19).replace(/[-:]/g, "").replace("T", "-");
  session = {
    id: `${stamp}_${slug(form.name)}`, seed, schedule, duration, started,
    events: [], pen_events: [], landmarks: [], cur: -1, lastPrompt: -1, nDet: 0, nHand: 0,
    t0: null, status: "recording", saved: { video: false, data: false },
  };
  const mime = pickMime();
  chunks = [];
  try { recorder = new MediaRecorder(stream, mime ? { mimeType: mime, videoBitsPerSecond: 4e6 } : { videoBitsPerSecond: 4e6 }); }
  catch { recorder = new MediaRecorder(stream); }
  recorder.ondataavailable = (e) => { if (e.data && e.data.size) chunks.push(e.data); };
  recorder.onstart = () => {
    session.t0 = performance.now();                    // video t = 0
    ink.reset(); smoother.reset();
    setCamUi("recording");
    $("talk-hint").textContent = talk ? "Talk naturally - please don't make any signs" : "Keep talking naturally...";
  };
  recorder.onstop = finishRecording;
  recorder.start(1000);
}

function logEvent(t, event, idx = -1) {
  const p = idx >= 0 ? session.schedule[idx] : null;
  session.events.push({ t: +t.toFixed(3), event, label: p ? p.label : "", prompt: idx });
}

function tickRecording(now) {
  if (session.t0 == null) return;
  const t = (now - session.t0) / 1000;
  const idx = session.schedule.findIndex((p) => p.on <= t && t < p.off);
  if (idx !== session.cur) {
    if (session.cur >= 0) logEvent(t, "prompt_off", session.cur);
    if (idx >= 0) { logEvent(t, "prompt_on", idx); session.lastPrompt = idx; }   // first frame it is visible
    session.cur = idx;
  }
  const pr = idx >= 0 ? session.schedule[idx] : null;
  $("prompt").classList.toggle("hidden", !pr);
  $("talk-hint").classList.toggle("hidden", !!pr);
  if (pr) {
    const g = GESTURES[pr.label];
    if ($("prompt-icon").dataset.k !== pr.label) { $("prompt-icon").innerHTML = iconHtml(pr.label); $("prompt-icon").dataset.k = pr.label; }
    $("prompt-word").textContent = g.word;
    $("prompt-how").textContent = g.how;
    $("prompt-bar").firstElementChild.style.width = `${Math.max(0, (pr.off - t) / (pr.off - pr.on)) * 100}%`;
  }
  const fmt = (x) => `${Math.floor(x / 60)}:${String(Math.floor(x % 60)).padStart(2, "0")}`;
  $("rec-time").textContent = fmt(t);
  $("rec-left").textContent = `${fmt(Math.max(0, session.duration - t))} left`;
  if (t >= session.duration) stopRecording("complete");
}

function stopRecording(status) {
  if (state !== "recording") return;
  const t = (performance.now() - session.t0) / 1000;
  if (session.cur >= 0) logEvent(t, "prompt_off", session.cur);
  session.cur = -1;
  session.status = status;
  session.durationActual = +t.toFixed(3);
  state = "stopping";
  recorder.stop();
}

$("b-start").addEventListener("click", startRecording);
$("b-stop").addEventListener("click", () => stopRecording("stopped_early"));
$("b-missed").addEventListener("click", () => {
  if (state !== "recording" || session.lastPrompt < 0) return;
  logEvent((performance.now() - session.t0) / 1000, "mark_bad", session.lastPrompt);
  setStatus(`Marked: ${GESTURES[session.schedule[session.lastPrompt].label].word} was missed - no problem, keep going.`);
});
$("b-cam-back").addEventListener("click", () => { stopCamera(); setCamUi("idle"); show("s-form"); });

// ---------------------------------------------------------------- finish + save
function buildData(videoMime) {
  const track = stream && stream.getVideoTracks()[0];
  const settings = track && track.getSettings ? track.getSettings() : {};
  const nBad = session.events.filter((e) => e.event === "mark_bad").length;
  return {
    meta: {
      session_id: session.id, app_version: APP_VERSION,
      participant_name: form.name, participant_id: slug(form.name),
      location: form.location, place: form.place, device: form.device, hand: form.hand,
      lighting: form.lighting, mode: form.mode, reps: form.reps, seed: session.seed,
      consent_confirmed: true,
      started: session.started.toISOString(),
      duration_s: session.durationActual, planned_duration_s: +session.duration.toFixed(3),
      status: session.status,
      n_prompts: session.events.filter((e) => e.event === "prompt_on").length, n_marked_bad: nBad,
      video_mime: videoMime, video_width: video.videoWidth, video_height: video.videoHeight,
      camera_label: track ? track.label : "", camera_settings: settings,
      user_agent: navigator.userAgent,
      screen: { w: screen.width, h: screen.height, dpr: window.devicePixelRatio },
      hand_tracking: lmStatus === "ready" ? `mediapipe tasks-vision ${TASKS_VER} (browser, preview rate)` : "unavailable",
      hand_detection_rate: session.nDet ? +(session.nHand / session.nDet).toFixed(3) : null,
      time_base: "seconds since recording start (= video time 0); prompt_on = first frame the prompt was visible",
      landmark_format: "[t, handedness, 21 x [x, y, z]] raw UN-mirrored normalised image coords; person's own right = image LEFT",
      gesture_classes: Object.fromEntries(COMMANDS.map((k) => [k, GESTURES[k].cls])),
    },
    schedule: session.schedule,
    events: session.events,
    pen_events: session.pen_events,
    landmarks: session.landmarks,
  };
}

async function finishRecording() {
  const videoMime = (recorder && recorder.mimeType) || (chunks[0] && chunks[0].type) || "video/webm";
  const ext = videoMime.includes("mp4") ? "mp4" : "webm";
  const blob = new Blob(chunks, { type: videoMime });
  const data = buildData(videoMime);
  session.result = { id: session.id, video: blob, videoName: `${session.id}.${ext}`, data, dataName: `${session.id}.json` };
  stopCamera();
  state = "done";
  show("s-done");
  const m = data.meta;
  $("done-summary").textContent =
    `${form.name}, ${Math.round(m.duration_s)} s recorded, ${m.n_prompts} signs shown` +
    (m.n_marked_bad ? ` (${m.n_marked_bad} marked missed)` : "") +
    (m.hand_detection_rate != null ? `, hand tracked in ${Math.round(m.hand_detection_rate * 100)}% of frames.` : ".") +
    (m.status === "stopped_early" ? " Stopped early - that's fine." : "");
  $("b-dl-video").classList.toggle("primary", !CLOUD_ENABLED);
  $("b-dl-data").classList.toggle("primary", !CLOUD_ENABLED);
  if (CLOUD_ENABLED) await doUpload();
}

function download(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  document.body.appendChild(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
}

$("b-dl-video").addEventListener("click", () => {
  const r = session.result; download(r.video, r.videoName); session.saved.video = true;
});
$("b-dl-data").addEventListener("click", () => {
  const r = session.result;
  download(new Blob([JSON.stringify(r.data)], { type: "application/json" }), r.dataName);
  session.saved.data = true;
});
async function doUpload() {
  const note = $("upload-note");
  note.className = "note";
  note.textContent = "Uploading to the researchers' Google Drive - please keep this page open...";
  $("upload-box").classList.remove("hidden");
  $("b-upload").classList.add("hidden");
  $("up-fill").style.width = "0%";
  const res = await uploadSession(session.result, (f) => {
    $("up-fill").style.width = `${Math.round(f * 100)}%`;
    note.textContent = `Uploading... ${Math.round(f * 100)}% - please keep this page open.`;
  });
  if (res.ok) {
    session.saved.video = session.saved.data = true;
    $("up-fill").style.width = "100%";
    note.className = "note ok";
    note.textContent = "Uploaded - thank you! You can close this page.";
  } else {
    note.className = "note bad";
    note.textContent = `Upload didn't finish (${res.reason}). Try "Upload again", or download both files and send them to the researchers.`;
    $("b-upload").classList.remove("hidden");
  }
}
$("b-upload").addEventListener("click", doUpload);
$("b-again").addEventListener("click", () => {
  if (session && !(session.saved.video && session.saved.data) &&
      !confirm("You haven't saved both files. Start a new session anyway?")) return;
  session = null; chunks = [];
  show("s-form");
});
window.addEventListener("beforeunload", (e) => {
  if (state === "recording" || (state === "done" && session && !(session.saved.video && session.saved.data))) {
    e.preventDefault(); e.returnValue = "";
  }
});

renderSigns();
findImages().then(renderSigns);
show("s-intro");
window.__app = { get state() { return state; }, get session() { return session; }, ink, get last() { return last; }, stopRecording };
