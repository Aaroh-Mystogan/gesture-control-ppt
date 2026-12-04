// Cloud upload to Google Drive through a Google Apps Script web app (apps_script/Code.gs).
// Setup: apps_script/SETUP.md. Paste the web app URL below; leave it empty to switch uploads off
// (participants then download the files instead).
//
// The access code is NOT stored here (this file is public on GitHub). Share the site link with
// it: https://<you>.github.io/<repo>/?k=YOURCODE - the page remembers it in the browser, or the
// participant can type it on the last screen.

export const WEB_APP_URL = (typeof window !== "undefined" && window.__GR_CLOUD_URL) ||
  "https://script.google.com/macros/s/AKfycbwMgOI9w0PPZGe1OXxLXz2JGVUIdxHzOh57_0Wv44hHQzB93LgSd3w015xmLTyJegWjPg/exec";
export const CLOUD_ENABLED = /^https:\/\/|^http:\/\/(127\.0\.0\.1|localhost)[:/]/.test(WEB_APP_URL);   // localhost: tests

const CHUNK = (typeof window !== "undefined" && window.__GR_CHUNK) || 5 * 1024 * 1024;   // multiple of 256 KiB (Drive)
const RETRIES = 4;
const KEY = "gesture-recorder-code";

export function getCode() {
  const fromUrl = new URLSearchParams(location.search).get("k");
  if (fromUrl) saveCode(fromUrl);
  try { return fromUrl || localStorage.getItem(KEY) || ""; } catch { return fromUrl || ""; }
}
export function saveCode(code) { try { localStorage.setItem(KEY, code); } catch { /* storage blocked */ } }

async function call(body, url = WEB_APP_URL, fetchFn = fetch) {
  // text/plain keeps this a "simple" request (no CORS preflight, which Apps Script can't answer)
  const res = await fetchFn(url, {
    method: "POST", redirect: "follow",
    headers: { "Content-Type": "text/plain;charset=utf-8" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`server answered ${res.status}`);
  const out = await res.json();
  if (!out.ok) { const e = new Error(out.error || "upload refused"); e.fatal = true; throw e; }
  return out;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function withRetry(fn) {
  for (let k = 0; ; k++) {
    try { return await fn(); }
    catch (e) { if (e.fatal || k >= RETRIES) throw e; await sleep(1500 * 2 ** k); }
  }
}

function blobToBase64(blob) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result).split(",", 2)[1] || "");
    r.onerror = () => reject(r.error);
    r.readAsDataURL(blob);
  });
}

/** -> "ok" | "wrong" (server refused the code) | "offline" (couldn't reach the server) */
export async function checkCode(code, opts = {}) {
  try { await call({ action: "check", code }, opts.url || WEB_APP_URL, opts.fetch || fetch); return "ok"; }
  catch (e) { return e.fatal ? "wrong" : "offline"; }
}

/** session = {id, video: Blob, videoName, data, dataName}. onProgress(0..1).
 *  Returns {ok: true, where} or {ok: false, reason}. opts.url / opts.fetch: for tests. */
export async function uploadSession(session, onProgress = () => {}, code = getCode(), opts = {}) {
  const url = opts.url || WEB_APP_URL;
  if (!url) return { ok: false, reason: "Cloud upload is not set up yet." };
  if (!code) return { ok: false, reason: "Enter the access code." };
  const c = (body) => call({ ...body, code }, url, opts.fetch || fetch);
  try {
    const video = session.video, total = video.size;
    const dataText = JSON.stringify(session.data);
    const weight = total + dataText.length;           // progress over both files
    const st = await withRetry(() => c({ action: "start", sessionId: session.id, mime: video.type, size: total }));
    let offset = 0;
    while (offset < total) {
      const piece = video.slice(offset, Math.min(offset + CHUNK, total));
      const b64 = await blobToBase64(piece);
      const res = await withRetry(() => c({ action: "chunk", uploadUrl: st.uploadUrl, start: offset, total, b64 }));
      if (res.done) { offset = total; break; }
      // Drive says how much it has; normally offset + piece.size
      offset = res.received > 0 ? res.received : offset + piece.size;
      onProgress(offset / weight);
    }
    onProgress(total / weight);
    await withRetry(() => c({ action: "data", sessionId: session.id, json: dataText }));
    onProgress(1);
    return { ok: true, where: `Google Drive folder ${session.id}` };
  } catch (err) {
    return { ok: false, reason: err.message || String(err) };
  }
}
