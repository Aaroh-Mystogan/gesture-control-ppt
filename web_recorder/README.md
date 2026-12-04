# Web recorder

A website version of `record_own.py` so friends can record themselves anywhere, on a laptop or
a phone. Static files only (no server code): `index.html`, `style.css`, `app.js`, `logic.js`,
`cloud.js`.

## What it does
1. **Instructions + consent check**: what will happen, the five signs, tips. Continue is only
   possible after ticking "I have signed the consent form".
2. **Details**: name, inside / outside, place name, laptop / phone, signing hand
   (+ optional lighting, session type, repeats per sign).
3. **Camera check**: live preview (mirrored, selfie view) with the MediaPipe hand landmarks and
   the same rule-based readout and pen workflow as the desktop recorder (OK sign held 2 s = pen
   on, index up = red ink, fist held 2 s = erase + pen off). Thumbs up / down read as "none".
4. **Recording**: talk freely; the five signs (next, previous, pen on, write, pen off) are
   prompted in random order, each `reps` times (default 3), 15 s lead-in and 8-14 s of talking
   between prompts, as in `record_own.make_schedule`. "Talking only" mode records 3 min of
   negatives with no prompts. "I missed that sign" logs a `mark_bad` event.
5. **Save**: uploads to the researchers' Google Drive automatically (when set up), with
   download buttons as a backup.

The recorded video is the raw, **un-mirrored** camera stream: no overlay, **no audio**.

## Files produced per session
- `<session_id>.mp4` or `.webm` (Chrome/Safari usually give mp4, Firefox webm)
- `<session_id>.json`:
  - `meta`: name, participant_id (slug of the name), location, place, device, hand, lighting,
    mode, reps, seed, status (complete / stopped_early), duration, video mime / size, camera
    label and settings, browser, hand detection rate, gesture -> class mapping
  - `schedule`: planned prompts `{label, on, off}`
  - `events`: `{t, event, label, prompt}` with `prompt_on` / `prompt_off` / `mark_bad`
    (t = seconds since recording start = video time 0; `prompt_on` = first frame it was visible)
  - `pen_events`: pen_on / pen_off_erase from the preview's rule-based pen logic
  - `landmarks`: `[t, handedness, 21 x [x, y, z]]` from the browser's MediaPipe, raw
    un-mirrored normalised coordinates (person's own right = image left). Preview rate only:
    re-run the Python pipeline on the video for training / testing.

Labels match the project classes: next -> `thumb_right`, prev -> `thumb_left`,
pen_on -> `ok`, write -> `write`, pen_off -> `fist`.
Train / test split, room hold-out and participant checks are done later on our side
(as in `record_own.check_split`), not on the website.

## Run it
The camera only works on **https** or **localhost**.
- Local test: `cd web_recorder` then `python -m http.server 8000`, open http://localhost:8000
- For friends: host the folder on any static https host (GitHub Pages, Netlify, Vercel,
  Cloudflare Pages). No build step.
Needs internet: MediaPipe's tasks-vision 0.10.14 and the hand model load from jsDelivr /
Google storage. Without them the page still records, just without landmarks.

## Cloud upload (Google Drive)
`cloud.js` uploads the video (in 5 MB pieces, with retries) and the JSON to a Google Apps Script
web app (`apps_script/Code.gs`), which saves them into your Drive folder:
`<folder>/<session_id>/video.mp4|webm + session.json`. Setup: `apps_script/SETUP.md`.
- Turned on by setting `WEB_APP_URL` in `cloud.js` (empty = uploads off, downloads only).
- The access code is not in the code: share the link as `.../?k=CODE`, or participants type it
  on the details form. It is checked before recording starts.
- Downloads stay available as a backup on the last screen.
- On your computer: `python import_web_sessions.py --src "G:\My Drive\Gesture recordings"`
  converts uploaded sessions into `recordings/` (same format as the desktop recorder).

## Keep in sync with the desktop recorder
`logic.js` copies `record_own.py`'s gesture set, prompt timings, `describe_shape`,
`GuessSmoother`, `InkCanvas` and schedule logic. A parity test on 3,000 random hands gave
identical readouts (0 mismatches) on 2026-11-28. If the desktop rules change, change both.
Test-only URL parameters: `lead`, `gap`, `gap2`, `tail`, `talk` (seconds) shorten the session.
