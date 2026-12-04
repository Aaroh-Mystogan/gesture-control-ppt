/**
 * Gesture Recorder - upload endpoint (Google Apps Script web app).
 *
 * Receives recordings from the website (web_recorder/) and saves them into a Google Drive
 * folder you own: one sub-folder per session with video.mp4 / video.webm + session.json.
 * The website never gets access to your Drive: it only talks to this script, and the script
 * checks a shared access code. Setup steps: web_recorder/apps_script/SETUP.md
 *
 * Protocol (POST, body = JSON sent as text/plain to avoid CORS preflight):
 *   {action:"check", code}                                   -> {ok}
 *   {action:"start", code, sessionId, mime, size}            -> {ok, uploadUrl, folderId}
 *   {action:"chunk", code, uploadUrl, start, total, b64}     -> {ok, done, received | fileId}
 *   {action:"data",  code, sessionId, json}                  -> {ok, fileId}
 * The video goes to Drive with a resumable upload: the browser sends 5 MB pieces here and
 * this script forwards each piece to Drive (server to server), so large videos work.
 */

const CONFIG = {
  FOLDER_ID: '1Q3CgkntIkNJc1ynnjcPf4IjOBbbmx-gk',   // "Gesture Recordings" in aaroh.verma@gmail.com (set 2026-11-28)
  ACCESS_CODE: 'Gesture-Recordings',                      // share this code with your participants
  MAX_VIDEO_MB: 600,
};

const DRIVE_UPLOAD = 'https://www.googleapis.com/upload/drive/v3/files';

function doGet() {
  return json_({ ok: true, service: 'gesture-recorder upload', configured: CONFIG.FOLDER_ID.indexOf('PASTE') !== 0 });
}

function doPost(e) {
  try {
    const req = JSON.parse(e.postData.contents);
    if (String(req.code || '') !== CONFIG.ACCESS_CODE) return json_({ ok: false, error: 'Wrong access code' });
    switch (req.action) {
      case 'check': return json_({ ok: true });
      case 'start': return json_(start_(req));
      case 'chunk': return json_(chunk_(req));
      case 'data': return json_(data_(req));
      default: return json_({ ok: false, error: 'Unknown action' });
    }
  } catch (err) {
    return json_({ ok: false, error: String((err && err.message) || err) });
  }
}

function json_(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj)).setMimeType(ContentService.MimeType.JSON);
}

function sessionId_(s) {
  // website format: 20261128-150600_alex-smith
  if (!/^\d{8}-\d{6}_[a-z0-9-]{1,40}$/.test(String(s || ''))) throw new Error('Bad session id');
  return s;
}

function sessionFolder_(id) {
  const root = DriveApp.getFolderById(CONFIG.FOLDER_ID);
  const existing = root.getFoldersByName(id);
  return existing.hasNext() ? existing.next() : root.createFolder(id);
}

function start_(req) {
  const id = sessionId_(req.sessionId);
  const size = Number(req.size);
  if (!(size > 0)) throw new Error('Empty video');
  if (size > CONFIG.MAX_VIDEO_MB * 1024 * 1024) throw new Error('Video is larger than ' + CONFIG.MAX_VIDEO_MB + ' MB');
  const mime = /^video\/mp4/.test(String(req.mime || '')) ? 'video/mp4' : 'video/webm';
  const folder = sessionFolder_(id);
  const res = UrlFetchApp.fetch(DRIVE_UPLOAD + '?uploadType=resumable&supportsAllDrives=true', {
    method: 'post',
    contentType: 'application/json; charset=UTF-8',
    payload: JSON.stringify({ name: mime === 'video/mp4' ? 'video.mp4' : 'video.webm', parents: [folder.getId()], mimeType: mime }),
    headers: {
      Authorization: 'Bearer ' + ScriptApp.getOAuthToken(),
      'X-Upload-Content-Type': mime,
      'X-Upload-Content-Length': String(size),
    },
    muteHttpExceptions: true,
  });
  if (res.getResponseCode() !== 200) {
    throw new Error('Drive refused the upload (' + res.getResponseCode() + '): ' + res.getContentText().slice(0, 200));
  }
  const h = res.getAllHeaders();
  const uploadUrl = h.Location || h.location;
  if (!uploadUrl) throw new Error('Drive did not return an upload URL');
  return { ok: true, uploadUrl: uploadUrl, folderId: folder.getId() };
}

function chunk_(req) {
  const url = String(req.uploadUrl || '');
  if (url.indexOf(DRIVE_UPLOAD + '?') !== 0) throw new Error('Bad upload URL');
  const bytes = Utilities.base64Decode(String(req.b64 || ''));
  const start = Number(req.start), total = Number(req.total);
  const end = start + bytes.length - 1;
  const res = UrlFetchApp.fetch(url, {
    method: 'put',
    contentType: 'application/octet-stream',
    payload: bytes,
    headers: { 'Content-Range': 'bytes ' + start + '-' + end + '/' + total },
    muteHttpExceptions: true,
    followRedirects: false,          // Drive answers 308 = "piece received, send the next one"
  });
  const code = res.getResponseCode();
  if (code === 308) {
    const h = res.getAllHeaders();
    const m = /bytes=0-(\d+)/.exec(String(h.Range || h.range || ''));
    return { ok: true, done: false, received: m ? Number(m[1]) + 1 : 0 };
  }
  if (code === 200 || code === 201) {
    return { ok: true, done: true, fileId: JSON.parse(res.getContentText()).id };
  }
  throw new Error('Drive upload failed (' + code + '): ' + res.getContentText().slice(0, 200));
}

function data_(req) {
  const id = sessionId_(req.sessionId);
  const text = String(req.json || '');
  JSON.parse(text);                                  // must be valid JSON
  const folder = sessionFolder_(id);
  const old = folder.getFilesByName('session.json');
  while (old.hasNext()) old.next().setTrashed(true);  // re-upload replaces it
  const file = folder.createFile('session.json', text, 'application/json');
  return { ok: true, fileId: file.getId() };
}
