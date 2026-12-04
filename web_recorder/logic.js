// Pure logic shared by the web recorder (no DOM). Mirrors record_own.py so the website
// shows exactly what the desktop recorder shows. Keep the two in sync.

export const APP_VERSION = "web-recorder 1.0 (2026-11-28)";

// THE project gesture set (user decisions 2026-11-27/28): sideways thumbs + pen workflow.
// key -> big prompt word, how to do it, class name the models use, icon + CSS rotation.
// Directions are the participant's OWN right/left. The preview is mirrored, so "your right"
// is also the right side of the screen for them. In the raw (un-mirrored) video, the
// person's own right is IMAGE LEFT.
export const GESTURES = {
  next:    { word: "NEXT",            how: "Make a fist with your THUMB pointing sideways to YOUR RIGHT - hold it", cls: "thumb_right", icon: "👍", rot: 90 },
  prev:    { word: "PREVIOUS",        how: "Make a fist with your THUMB pointing sideways to YOUR LEFT - hold it",  cls: "thumb_left",  icon: "👍", rot: -90 },
  pen_on:  { word: "PEN ON",          how: "OK sign (thumb + index make a circle) - hold it",                       cls: "ok",          icon: "👌", rot: 0 },
  write:   { word: "WRITE",           how: "Index finger up, other fingers down - trace a line in the air",         cls: "write",       icon: "☝️", rot: 0 },
  pen_off: { word: "PEN OFF + ERASE", how: "Close your hand into a fist - hold it",                                 cls: "fist",        icon: "✊", rot: 0 },
};
export const COMMANDS = ["next", "prev", "pen_on", "write", "pen_off"];
export const PEN_HOLD_S = 2.0;                                     // hold OK sign / fist this long
export const PROMPT_S = { write: 5.0, pen_on: 4.0, pen_off: 4.0 }; // seconds on screen
export const DEFAULT_PROMPT_S = 3.0;

export const HAND_EDGES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10],
  [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17],
  [17, 18], [18, 19], [19, 20]];
const FINGERS = { index: [6, 8], middle: [10, 12], ring: [14, 16], pinky: [18, 20] }; // [pip, tip]

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

/** Rough rule-based readout of one hand, same rules as record_own.describe_shape.
 * lms: 21 points [x, y, (z)] in RAW (un-mirrored) normalised image coordinates.
 * Thumbs up / thumbs down are reported as "none" (no action).
 * This is for the participant's / researcher's eyes only - it is NOT the pose model. */
export function describeShape(lms) {
  const p = lms.map((q) => [q[0], q[1]]);
  const wrist = p[0];
  const size = dist(p[9], wrist) + 1e-6;                          // wrist -> middle MCP
  // a finger is up when its tip is clearly farther from the wrist than its middle joint
  const ext = Object.entries(FINGERS)
    .filter(([, [pip, tip]]) => dist(p[tip], wrist) > 1.2 * dist(p[pip], wrist))
    .map(([f]) => f);
  const v = [p[4][0] - p[2][0], p[4][1] - p[2][1]];               // thumb MCP -> tip
  const thumbOut = dist(p[4], p[5]) > 0.5 * size &&
    Math.min(dist(p[4], p[6]), dist(p[4], p[10])) > 0.4 * size;
  const ang = (Math.atan2(-v[1], v[0]) * 180) / Math.PI;          // 0 = image right, 90 = up
  let thumb;
  if (!thumbOut) thumb = "tucked";
  else if (Math.abs(ang) <= 50) thumb = "YOUR LEFT";              // image right
  else if (Math.abs(ang) >= 130) thumb = "YOUR RIGHT";            // image left
  else if (ang > 0) thumb = "up";
  else thumb = "down";
  const pinch = dist(p[4], p[8]) < 0.35 * size;
  const has = (f) => ext.includes(f);
  let guess, cls;
  if (pinch && has("middle") && has("ring") && has("pinky")) { guess = "OK sign -> PEN ON"; cls = "ok"; }
  else if (!ext.length && thumb === "YOUR RIGHT") { guess = "thumb right -> NEXT"; cls = "thumb_right"; }
  else if (!ext.length && thumb === "YOUR LEFT") { guess = "thumb left -> PREVIOUS"; cls = "thumb_left"; }
  else if (!ext.length && (thumb === "up" || thumb === "down")) { guess = `none (thumbs ${thumb})`; cls = "none"; }
  else if (!ext.length) { guess = "fist -> PEN OFF + ERASE"; cls = "fist"; }
  else if (ext.length === 1 && ext[0] === "index") { guess = "index up -> WRITE"; cls = "write"; }
  else if (ext.length === 4) { guess = "none (open hand)"; cls = "none"; }
  else { guess = "none (other)"; cls = "none"; }
  return { fingers: ext, thumb, guess, cls, thumbAngle: Math.round(ang) };
}

/** Majority vote over the last n readouts (ties -> most recent), like GuessSmoother. */
export class GuessSmoother {
  constructor(n = 7) { this.n = n; this.buf = []; }
  push(g) {
    this.buf = [...this.buf, g].slice(-this.n);
    let best = null, bestKey = null;
    for (const c of new Set(this.buf)) {
      const key = [this.buf.filter((x) => x === c).length, -[...this.buf].reverse().indexOf(c)];
      if (!bestKey || key[0] > bestKey[0] || (key[0] === bestKey[0] && key[1] > bestKey[1])) { best = c; bestKey = key; }
    }
    return best;
  }
  reset() { this.buf = []; }
}

/** Pen workflow, like PowerPoint pen ink (same as record_own.InkCanvas):
 *  pen starts OFF; OK sign held holdS -> pen ON; while ON every 'index up' period adds a red
 *  stroke that STAYS; fist held holdS while ON -> erase all ink AND pen OFF.
 *  Points are RAW normalised coordinates (the canvas is mirrored for display). */
export class InkCanvas {
  constructor(holdS = PEN_HOLD_S) { this.holdS = holdS; this.reset(); }
  reset() { this.penOn = false; this.strokes = []; this.penDown = false; this.hold = null; this.erases = 0; this.events = []; }
  update(t, cls, tip) {
    if (this.penOn && cls === "write" && tip) {
      if (!this.penDown) { this.strokes.push([]); this.penDown = true; }
      this.strokes[this.strokes.length - 1].push(tip);
    } else this.penDown = false;
    const kind = cls === "ok" && !this.penOn ? "ok" : cls === "fist" && this.penOn ? "fist" : null;
    if (!kind) { this.hold = null; return null; }
    if (!this.hold || this.hold.kind !== kind) { this.hold = { kind, since: t }; return null; }
    if (t - this.hold.since >= this.holdS) {
      this.hold = null;
      if (kind === "ok") { this.penOn = true; this.events.push([t, "pen_on"]); return "pen_on"; }
      this.strokes = []; this.penOn = false; this.erases += 1; this.events.push([t, "pen_off_erase"]);
      return "pen_off_erase";
    }
    return null;
  }
  holdProgress(t) {
    if (!this.hold) return [null, 0];
    return [this.hold.kind, Math.min(1, (t - this.hold.since) / this.holdS)];
  }
}

/** Small seeded RNG (mulberry32) so a session's script can be regenerated from its seed. */
export function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Prompts in session time: [{label, on, off}]. Every gesture `reps` times in random order,
 * no gesture twice in a row when avoidable, `gap` seconds of plain talking between prompts
 * (same idea as record_own.make_schedule). */
export function makeSchedule(gestures, reps, seed, leadIn = 15, gap = [8, 14]) {
  const r = rng(seed);
  let labels = gestures.flatMap((g) => Array(reps).fill(g));
  for (let k = 0; k < 200; k++) {
    for (let i = labels.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [labels[i], labels[j]] = [labels[j], labels[i]]; }
    if (labels.every((a, i) => i === 0 || a !== labels[i - 1])) break;
  }
  const out = [];
  let t = leadIn;
  for (const lab of labels) {
    const dur = PROMPT_S[lab] ?? DEFAULT_PROMPT_S;
    out.push({ label: lab, on: +t.toFixed(3), off: +(t + dur).toFixed(3) });
    t += dur + gap[0] + r() * (gap[1] - gap[0]);
  }
  return out;
}

export const scheduleLength = (s, tail = 8) => (s.length ? s[s.length - 1].off + tail : tail);

export function slug(s) {
  return (s || "").normalize("NFKD").replace(/[^\w\s-]/g, "").trim().toLowerCase().replace(/[\s_-]+/g, "-").slice(0, 40) || "anon";
}
