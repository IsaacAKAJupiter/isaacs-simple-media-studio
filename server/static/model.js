// Shared state, server calls and the data that belongs to a section.
// Positions are source frames and source pixels throughout.

export const $ = (id) => document.getElementById(id);
export const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

export const CUTS = { sensitivity: 50, seconds: 0.3 };

export const S = {
  project: null,
  sections: [],
  activeId: null,
  model: 'tiny',
  models: [],
  tab: 'subject',
  exclude: false, // dots mark what to leave out
  output: false, // show the finished picture instead of the editor
  frame: 0, // the frame on screen
  tracks: new Map(),
  paths: new Map(), // section id -> { key, boxes, shape, size, error }
  cuts: null, // scene cuts being reviewed
  cutOptions: { ...CUTS },
  jobs: [],
};

export const active = () => S.sections.find((s) => s.id === S.activeId) || null;
export const trackOf = (sec) => (sec && S.tracks.get(sec.track)) || null;
export const seconds = (frame) => frame / S.project.fps;

export function clock(frame) {
  const t = Math.max(0, seconds(frame));
  return `${Math.floor(t / 60)}:${(t % 60).toFixed(2).padStart(5, '0')}`;
}

let toastTimer;
export function toast(text) {
  $('toast').textContent = text;
  $('toast').classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $('toast').classList.remove('show'), 4000);
}

// --- Server ---

export async function request(method, path, body, options = {}) {
  const response = await fetch(`/api${path}`, {
    method,
    headers: { 'X-Studio': '1', 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
    ...options,
  }).catch((error) => {
    if (error.name === 'AbortError') throw error;
    throw new Error('Cannot reach the server. Is it still running?');
  });
  if (!response.ok) {
    const detail = (await response.json().catch(() => ({}))).detail;
    const error = new Error(typeof detail === 'string' ? detail : `The server refused this (${response.status}).`);
    error.status = response.status;
    throw error;
  }
  return response;
}
export const api = async (...args) => (await request(...args)).json();
export const here = (path = '') => `/projects/${S.project.id}${path}`;

// --- Sections ---

export const newId = () => Array.from(crypto.getRandomValues(new Uint8Array(6)), (b) => b.toString(16).padStart(2, '0')).join('');

const LOOK = {
  framing: 'crop', size: 'auto', custom: [1080, 1920], pad: 20, smooth: 0.25, fixed: true,
  mask: 'subject', opacity: 1, close: 7, expand: 12, feather: 5, format: 'mp4', transparent: false,
};
export const LOOK_KEYS = Object.keys(LOOK);

export function makeSection(first, count, name, from = null) {
  const base = from || { ...LOOK, format: S.project.format };
  const look = Object.fromEntries(LOOK_KEYS.map((k) => [k, structuredClone(base[k])]));
  return { id: newId(), name, first, count, track: null, marks: {}, adjust: [], keys: [], outline: [], ...look };
}

// Settings added since a project was saved get their defaults.
export const fillIn = (sec) => ({ ...structuredClone(LOOK), format: S.project.format, ...sec });

export function payload(sec) {
  const { marks, ...rest } = sec;
  return { ...rest, transparent: isClear(sec) };
}

export const isStill = () => Boolean(S.project && S.project.kind === 'image');
export const canBeClear = (sec) => !['mp4', 'jpg'].includes(sec.format);
export const isClear = (sec) => sec.transparent && canBeClear(sec);

export const lastFrame = (sec) => sec.first + sec.count - 1;
export const inside = (sec, frame) => frame >= sec.first && frame <= lastFrame(sec);
export const isTouched = (sec) =>
  Boolean(sec.track || sec.adjust.length || sec.keys.length || sec.outline.length || Object.keys(sec.marks).length);

export const canon = (m) => JSON.stringify([(m && m.points) || [], (m && m.box) || null]);
const EMPTY = canon(null);

export const latest = (track) => track.versions[track.versions.length - 1];

// Marks on a frame that the current tracking result does not include yet.
export function isPending(sec, frame) {
  const marks = canon(sec.marks[frame]);
  if (marks === EMPTY) return false;
  const track = trackOf(sec);
  return !track || marks !== canon(latest(track).marks[frame]);
}
export const pendingFrames = (sec) =>
  Object.keys(sec.marks).map(Number).filter((f) => inside(sec, f) && isPending(sec, f));

export function covers(track, sec) {
  const offset = sec.first - track.first;
  return offset >= 0 && track.frames - offset >= sec.count - 2;
}

export function status(sec) {
  const track = trackOf(sec);
  if (!track) {
    if (Object.keys(sec.marks).length) return ['ready to track', 'todo'];
    return sec.mask === 'subject' ? ['no subject', ''] : ['no tracking', ''];
  }
  if (!covers(track, sec)) return ['track again', 'todo'];
  if (pendingFrames(sec).length) return ['fix not applied', 'todo'];
  return ['tracked', 'ok'];
}

export function problems(sec) {
  const track = trackOf(sec);
  if (!track) return [];
  return latest(track).problems
    .map(([a, b, kind]) => ({ start: a + track.first, end: b + track.first, kind }))
    .filter((p) => p.end >= sec.first && p.start <= lastFrame(sec));
}

// Value of a list of [frame, ...values] rows at a frame, holding the ends.
export function between(rows, frame) {
  const sorted = [...rows].sort((a, b) => a[0] - b[0]);
  if (frame <= sorted[0][0]) return sorted[0].slice(1);
  for (let i = 1; i < sorted.length; i++) {
    const [a, b] = [sorted[i - 1], sorted[i]];
    if (frame <= b[0]) {
      const t = (frame - a[0]) / Math.max(1, b[0] - a[0]);
      return a.slice(1).map((v, k) => v + (b[k + 1] - v) * t);
    }
  }
  return sorted[sorted.length - 1].slice(1);
}

export function putRow(rows, row) {
  return [...rows.filter((r) => r[0] !== row[0]), row].sort((a, b) => a[0] - b[0]);
}

// Key rows of the active kind: nudges to the tracked path, or a hand-made path.
export const keyField = (sec) => (trackOf(sec) ? 'adjust' : 'keys');

// --- Masks for playback ---

const bundles = new Map(); // key -> { width, height, count, first, bits } or a Promise
const newest = new Map(); // track and purpose -> last finished bundle, shown while a new one loads

export function masksFor(sec, raw, onReady) {
  const track = trackOf(sec);
  if (!track) return null;
  const clean = raw ? '' : `?close=${sec.close}&expand=${sec.expand}`;
  const key = `${track.id}/${latest(track).number}${clean}`;
  const slot = `${track.id}/${raw}`;
  const known = bundles.get(key);
  if (known && !(known instanceof Promise)) return known;
  if (!known) {
    bundles.set(key, request('GET', here(`/tracks/${track.id}/masks${clean}`)).then(async (response) => {
      const [width, height, count] = response.headers.get('x-mask-size').split(',').map(Number);
      const bundle = { width, height, count, first: track.first, bits: new Uint8Array(await response.arrayBuffer()) };
      bundles.set(key, bundle);
      newest.set(slot, bundle);
      for (const old of bundles.keys()) { // each can be tens of megabytes
        if (bundles.size <= 4) break;
        if (old !== key && !(bundles.get(old) instanceof Promise)) bundles.delete(old);
      }
      onReady();
    }).catch((error) => {
      bundles.delete(key);
      toast(error.message);
    }));
  }
  return newest.get(slot) || null;
}

export function forgetMasks() {
  bundles.clear();
  newest.clear();
}
