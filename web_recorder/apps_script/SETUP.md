# Connecting the website to Google Drive (about 10 minutes, once)

Recordings uploaded from the website land in a Google Drive folder you own, one sub-folder per
session (`video.mp4` or `video.webm` + `session.json`). Participants can upload but can't see the
folder.

## 1. Make the Drive folder
1. Go to drive.google.com and create a folder, e.g. **Gesture recordings**.
2. Open it and copy the ID from the address bar:
   `https://drive.google.com/drive/folders/`**`1AbCdEf...`** <- this part.
3. Keep it private (don't share it publicly). Share it only with your teammates.

## 2. Create the upload script
1. Go to **script.google.com** -> **New project**. Rename it "Gesture recorder upload".
2. Delete what's in `Code.gs` and paste the whole of [`Code.gs`](Code.gs) from this folder.
3. At the top, fill in:
   - `FOLDER_ID: '...'` -> the folder ID from step 1
   - `ACCESS_CODE: '...'` -> a code you'll give your friends (e.g. `slides2026`); avoid spaces
4. Click the gear (**Project Settings**) -> tick **Show "appsscript.json" manifest file in editor**.
   Back in the editor, open `appsscript.json` and replace its content with
   [`appsscript.json`](appsscript.json) from this folder.
5. Save (Ctrl+S).

## 3. Deploy it as a web app
1. **Deploy** -> **New deployment** -> gear next to "Select type" -> **Web app**.
2. Description: `v1`. **Execute as: Me**. **Who has access: Anyone**.
3. **Deploy** -> **Authorize access** -> choose your Google account.
   Google warns that the app isn't verified (it's your own script): click **Advanced** ->
   **Go to Gesture recorder upload (unsafe)** -> **Allow**. It asks for Drive access because it
   writes the recordings into your folder.
4. Copy the **Web app URL** (it ends in `/exec`).
5. Check it: open that URL in a browser. You should see
   `{"ok":true,"service":"gesture-recorder upload","configured":true}`.
   (`"configured":false` means the folder ID wasn't filled in.)

## 4. Connect the website
Send the `/exec` URL to the project team, or paste it into `cloud.js`:
```js
export const WEB_APP_URL = "https://script.google.com/macros/s/.../exec";
```
and push to GitHub. GitHub Pages updates the site within a minute or two.

## 5. Share the link with your friends
Put the access code in the link so nobody has to type it:
```
https://aaroh-mystogan.github.io/gesture-recorder/?k=YOUR_ACCESS_CODE
```
Without `?k=...` the page asks for the code before recording. A wrong code is refused before
anything is recorded.

## 6. Get the recordings onto your computer
- Install **Google Drive for desktop** - the folder appears in File Explorer, e.g.
  `G:\My Drive\Gesture recordings`, and new sessions sync automatically.
- Then, in the project folder:
  ```
  python import_web_sessions.py --src "G:\My Drive\Gesture recordings"
  ```
  It converts each new session into `recordings\<session_id>\` (same files as the desktop
  recorder) and skips sessions it already imported. `--dry-run` lists without copying.
- Files downloaded from the website (`<id>.mp4` + `<id>.json`) can be imported the same way:
  `--src "C:\Users\<you>\Downloads"`.

## Changing the script later
Edit `Code.gs`, then **Deploy -> Manage deployments -> (pencil) -> Version: New version ->
Deploy**. The URL stays the same. To change the access code, edit `ACCESS_CODE` and redeploy
the same way, then send friends the new link.

## Limits worth knowing
- Videos are sent in 5 MB pieces, so a 4-minute recording (~100 MB) takes ~20 requests;
  Google's free quota (about 20,000 per day) is far more than you need.
- If a phone's connection drops, each piece is retried; if it still fails, the page offers
  "Upload again" and the download buttons.
