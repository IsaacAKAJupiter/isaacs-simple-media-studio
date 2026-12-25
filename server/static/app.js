import {
  $, CUTS, S, LOOK_KEYS, active, api, between, canBeClear, canon, clamp, clock, covers, fillIn, forgetMasks, here,
  inside, isClear, isPending, isStill, isTouched, keyField, lastFrame, latest, makeSection, newId, payload, pendingFrames, problems, putRow, request, seconds,
  status, toast, trackOf,
} from './model.js';
import { HANDLES, boxAt, canvas, draw, fit, hud, live, pathOf, picture, preview, screenUnit, showsOutput, video } from './stage.js';
import { drawTimeline, resetView, sectionAt, setupTimeline } from './timeline.js';

// --- Small helpers for building the side panel ---

function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key.startsWith('on')) el.addEventListener(key.slice(2), value);
    else if (key in el && key !== 'list') el[key] = value;
    else el.setAttribute(key, value);
  }
  el.append(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
  return el;
}
const button = (text, onclick, className = '', props = {}) => h('button', { onclick, className, ...props }, text);
const card = (title, ...children) => h('div', { className: 'card' }, title && h('div', { className: 'card-title' }, title), ...children);
const row = (...children) => h('div', { className: 'row' }, ...children);
const hint = (text, extra = '') => h('div', { className: `hint ${extra}` }, text);

let nextControl = 0;
function slider(label, value, [min, max, step], format, onInput, onDone = commit) {
  const id = `c${nextControl++}`;
  const out = h('output', {}, format(value));
  const input = h('input', {
    id, type: 'range', min, max, step,
    oninput: () => { out.textContent = format(Number(input.value)); onInput(Number(input.value)); },
    onchange: () => { input.blur(); onDone(); },
  });
  input.value = value;
  return h('div', { className: 'slider' }, h('label', { htmlFor: id }, label), input, out);
}
function choice(label, value, options, onPick) {
  const id = `c${nextControl++}`;
  const select = h('select', { id, onchange: () => { select.blur(); onPick(select.value); } },
    options.map(([v, text]) => h('option', { value: v }, text)));
  select.value = value;
  return row(h('label', { htmlFor: id }, label), select);
}
const check = (label, checked, onPick) =>
  h('label', { className: 'check' }, h('input', { type: 'checkbox', checked, onchange: (e) => onPick(e.target.checked) }), label);
// Deleting asks once more on the same button.
function sure(text, action, className = 'btn-sm') {
  const b = button(text, () => {
    if (b.dataset.armed) { action(); return; }
    b.dataset.armed = '1';
    b.textContent = 'Really delete?';
    b.classList.add('btn-danger');
    setTimeout(() => { delete b.dataset.armed; b.textContent = text; b.classList.remove('btn-danger'); }, 3000);
  }, className);
  return b;
}
// A right-click menu. Items are [text, action, disabled].
let closeMenu = () => {};
function openMenu(e, items) {
  e.preventDefault();
  closeMenu();
  const back = document.activeElement;
  const menu = h('div', { className: 'menu', role: 'menu' }, items.map(([text, action, disabled]) =>
    button(text, () => { closeMenu(); action(); }, '', { disabled: Boolean(disabled), role: 'menuitem' })));
  document.body.append(menu);
  menu.style.left = `${Math.min(e.clientX, innerWidth - menu.offsetWidth - 8)}px`;
  menu.style.top = `${Math.min(e.clientY, innerHeight - menu.offsetHeight - 8)}px`;
  const outside = (event) => { if (!menu.contains(event.target)) closeMenu(); };
  closeMenu = () => {
    menu.remove();
    document.removeEventListener('pointerdown', outside, true);
    window.removeEventListener('blur', closeMenu);
    closeMenu = () => {};
    if (back && back.isConnected) back.focus({ preventScroll: true });
  };
  document.addEventListener('pointerdown', outside, true);
  window.addEventListener('blur', closeMenu);
  menu.addEventListener('contextmenu', (event) => event.preventDefault());
  menu.addEventListener('keydown', (event) => {
    event.stopPropagation();
    const enabled = [...menu.querySelectorAll('button:enabled')];
    const move = { ArrowDown: 1, ArrowUp: -1 }[event.key];
    if (move) {
      event.preventDefault();
      enabled[(enabled.indexOf(document.activeElement) + move + enabled.length) % enabled.length].focus();
    } else if (event.key === 'Escape' || event.key === 'Tab') { event.preventDefault(); closeMenu(); }
  });
  const first = menu.querySelector('button:enabled');
  if (first) first.focus({ preventScroll: true });
}

const px = (v) => `${Math.round(v)}px`;
const pct = (v) => `${Math.round(v * 100)}%`;

// --- Saving and undo ---

let history = [];
let saveTimer = null;

function snapshot() {
  return JSON.stringify({ sections: S.sections, activeId: S.activeId, model: S.model, cuts: S.cutOptions });
}
function saveNow(options) {
  clearTimeout(saveTimer);
  saveTimer = null;
  if (!S.project) return Promise.resolve();
  return request('PUT', here('/state'), JSON.parse(snapshot()), options).catch((e) => toast(`Not saved: ${e.message}`));
}
// Call after every finished change: saves it, makes it undoable and refreshes the page.
function commit() {
  dropStaleOutline();
  const now = snapshot();
  const last = history[history.length - 1];
  if (last !== now) {
    // Choosing another section or finishing tracking is saved, but is not a step to undo.
    const edits = (sections) => JSON.stringify(sections.map((s) => ({ ...s, track: null })));
    const same = last && edits(JSON.parse(last).sections) === edits(S.sections);
    if (same) history.pop();
    history.push(now);
    if (history.length > 100) history.shift();
    clearTimeout(saveTimer);
    saveTimer = setTimeout(saveNow, 400);
  }
  refresh();
}
function undo() {
  if (history.length < 2) return;
  history.pop();
  const old = JSON.parse(history[history.length - 1]);
  // Tracking results are not undone here: "Undo last fix" does that.
  const tracks = new Map(S.sections.map((s) => [s.id, s.track]));
  S.sections = old.sections.map((s) => ({ ...s, track: tracks.has(s.id) ? tracks.get(s.id) : s.track }));
  S.activeId = old.activeId;
  dropStaleOutline();
  history[history.length - 1] = snapshot();
  saveTimer = setTimeout(saveNow, 400);
  refresh();
}
window.addEventListener('pagehide', () => { if (saveTimer) saveNow({ keepalive: true }); });

function refresh() {
  if (!S.project) return;
  $('undoBtn').disabled = history.length < 2;
  updatePaths();
  if (isStill()) updateStill();
  else updatePreview();
  renderPanel();
  redraw();
}
function redraw() {
  if (!S.project) return;
  draw();
  hud();
  drawTimeline();
  $('timeReadout').textContent = `${clock(S.frame)} / ${clock(S.project.frames)}  #${S.frame}`;
}

// --- Playback ---

let target = 0;
let waiting = false;

function seek(frame) {
  if (isStill()) return;
  target = clamp(Math.round(frame), 0, S.project.frames - 1);
  if (video.seeking) { waiting = true; return; }
  video.currentTime = (target + 0.5) / S.project.fps; // the middle of the frame, away from rounding
}
video.addEventListener('seeked', () => {
  if (waiting) { waiting = false; seek(target); return; }
  if (video.paused) showFrame(Math.floor(video.currentTime * S.project.fps + 1e-4));
});
video.addEventListener('loadeddata', () => { if (S.project) refresh(); });
video.addEventListener('play', () => { $('playBtn').textContent = 'Pause'; watch(); });
video.addEventListener('pause', () => { $('playBtn').textContent = 'Play'; target = S.frame; renderPanel(); updatePreview(); });

function showFrame(frame) {
  const moved = frame !== S.frame;
  S.frame = clamp(frame, 0, S.project.frames - 1);
  if (video.paused) {
    target = S.frame;
    if (moved) { updatePreview(); renderPanel(); }
  }
  redraw();
}
function watch() {
  if (video.paused || !S.project) return;
  const next = (time) => {
    showFrame(Math.round(time * S.project.fps));
    const sec = active();
    if ($('loopCheck').checked && sec && S.frame >= lastFrame(sec)) seek(sec.first);
    watch();
  };
  if (video.requestVideoFrameCallback) video.requestVideoFrameCallback((_, info) => next(info.mediaTime));
  else requestAnimationFrame(() => next(video.currentTime - 0.5 / S.project.fps));
}
function togglePlay() {
  if (!S.project || isStill()) return;
  if (!video.paused) { video.pause(); return; }
  const sec = active();
  if ($('loopCheck').checked && sec && !inside(sec, S.frame)) seek(sec.first);
  video.play().catch(() => {});
}
function step(frames) {
  video.pause();
  seek((video.seeking ? target : S.frame) + frames);
}

// --- Crop paths and mark previews, worked out by the server ---

const pathTimers = new Map();
function updatePaths() {
  for (const sec of S.sections) {
    const track = trackOf(sec);
    const { name, opacity, close, expand, feather, mask, outline, ...matters } = payload(sec);
    const key = JSON.stringify([matters, track && latest(track).number]);
    const known = pathOf(sec);
    if (known && known.key === key) continue;
    S.paths.set(sec.id, { ...known, key });
    clearTimeout(pathTimers.get(sec.id));
    pathTimers.set(sec.id, setTimeout(async () => {
      let result;
      try {
        result = await api('POST', here('/boxes'), payload(sec));
      } catch (error) {
        result = { error: error.message };
      }
      const current = S.paths.get(sec.id);
      if (!current || current.key !== key) return; // changed again meanwhile
      S.paths.set(sec.id, { key, ...result });
      redraw();
      if (result.error) renderPanel();
    }, 60));
  }
}

let previewKey = '';
let previewStop = null;
let previewNote = '';
async function updatePreview() {
  if (isStill()) return;
  const sec = active();
  if (S.tab !== 'subject' || !sec || !video.paused || !inside(sec, S.frame) || !isPending(sec, S.frame)) {
    previewKey = '';
    previewNote = '';
    if (previewStop) previewStop.abort();
    return;
  }
  const frame = S.frame;
  const marks = sec.marks[frame];
  const track = trackOf(sec);
  const key = JSON.stringify([frame, marks, S.model, track && latest(track).number, track && track.id]);
  if (key === previewKey) return;
  previewKey = key;
  if (previewStop) previewStop.abort();
  previewStop = new AbortController();
  const note = (text) => { previewNote = text; const el = $('previewNote'); if (el) el.textContent = text; };
  note('Finding the outline…');
  try {
    const body = { frame, marks, model: track ? track.model : S.model, track: track && track.id };
    const response = await request('POST', here('/preview'), body, { signal: previewStop.signal });
    const picture = await createImageBitmap(await response.blob());
    if (key !== previewKey) return;
    preview.image = greyToAlpha(picture);
    preview.frame = frame;
    note('');
    draw();
  } catch (error) {
    if (error.name === 'AbortError' || key !== previewKey) return;
    preview.frame = -1;
    note(error.message);
    if (error.status === 409) previewKey = '';
    draw();
  } finally {
    checkLoaded();
  }
}
// An image has nothing to track over time, so its outline follows the marks by itself.
let stillTried = '';
const canStart = (marks) => Boolean(marks && (marks.box || marks.points.some((p) => p[2])));
function dropStaleOutline() {
  if (!isStill()) return;
  for (const sec of S.sections) if (sec.track && !canStart(sec.marks[0])) sec.track = null;
}
function updateStill() {
  const sec = active();
  if (!sec || !canStart(sec.marks[0])) { stillTried = ''; return; }
  const track = trackOf(sec);
  const wanted = `${S.model} ${canon(sec.marks[0])}`;
  if (track && wanted === `${track.model} ${canon(latest(track).marks[0])}`) return;
  if (busyWith(sec) || wanted === stillTried) return; // a failed attempt is not repeated until something changes
  stillTried = wanted;
  trackSection(sec);
}

function greyToAlpha(picture) {
  const c = new OffscreenCanvas(picture.width, picture.height);
  const cx = c.getContext('2d');
  cx.drawImage(picture, 0, 0);
  const image = cx.getImageData(0, 0, c.width, c.height);
  for (let i = 0; i < image.data.length; i += 4) image.data[i + 3] = image.data[i];
  cx.putImageData(image, 0, 0);
  return c;
}

// --- The model ---

const FAST = '_fast';
const MODELS = { tiny: 'Tiny (fastest)', small: 'Small', base_plus: 'Base+ (most careful)' };
const baseModel = (model) => model.replace(FAST, '');
const modelName = (model) => MODELS[baseModel(model)].replace(/ \(.*/, '') + (model.endsWith(FAST) ? ' Fast' : '');

let loadedTimer = null;
async function checkLoaded() {
  const loaded = await api('GET', '/loaded').catch(() => false);
  $('unloadBtn').hidden = !loaded;
  clearTimeout(loadedTimer);
  if (loaded) loadedTimer = setTimeout(checkLoaded, 10000); // it also unloads by itself
}
async function unloadModel() {
  try { await api('POST', '/unload'); toast('Model unloaded.'); } catch (error) { toast(error.message); }
  checkLoaded();
}

// --- Jobs ---

const handled = new Set();
let polling = null;
const isActive = (job) => job.status === 'queued' || job.status === 'running';

async function poll() {
  clearTimeout(polling);
  polling = null;
  if (!S.project) return;
  const id = S.project.id;
  try {
    const found = await api('GET', here('/jobs'));
    if (!S.project || S.project.id !== id) return;
    const wasBusy = S.jobs.some((j) => j.kind !== 'export' && isActive(j));
    S.jobs = found;
    for (const job of found) {
      if (isActive(job) || handled.has(job.id)) continue;
      handled.add(job.id);
      if (job.status === 'done') await finished(job);
    }
    renderJobs();
    if (wasBusy && !found.some((j) => j.kind !== 'export' && isActive(j))) { refresh(); checkLoaded(); }
    if (found.some(isActive)) polling = setTimeout(poll, 500);
  } catch (error) {
    toast(error.message);
    polling = setTimeout(poll, 3000);
  }
}
async function enqueue(path, body) {
  try {
    await api('POST', here(path), body);
    poll();
    return true;
  } catch (error) {
    toast(error.message);
    return false;
  }
}
async function finished(job) {
  if (job.kind === 'track' || job.kind === 'fix') {
    S.tracks.set(job.result.id, job.result);
    if (job.kind === 'track') {
      const sec = S.sections.find((s) => s.id === job.section);
      // Nudges and problems belong to the old path; a new subject starts clean.
      if (sec) { sec.track = job.result.id; if (!isStill()) sec.adjust = []; }
    }
    commit();
    if (isStill()) return;
    const count = latest(job.result).problems.length;
    toast(`${job.title}: done.${count ? ` ${count} spot${count > 1 ? 's' : ''} to check.` : ''}`);
  } else if (job.kind === 'export') {
    S.project.exports = await api('GET', here('/exports'));
    renderPanel();
    toast(`Exported ${job.result.name}`);
  } else if (job.kind === 'scenes') {
    S.project.scenes = true;
    await loadCuts();
  } else if (job.kind === 'proxy') loadView();
}
const dismissed = new Set();
function renderJobs() {
  $('jobs').replaceChildren(...S.jobs.filter((j) => (isActive(j) && !(isStill() && j.kind === 'track')) || (j.status === 'failed' && !dismissed.has(j.id))).map((job) => {
    if (job.status === 'failed') {
      return h('div', { className: 'job' }, row(h('strong', {}, `${job.title} failed`),
        button('Dismiss', () => { dismissed.add(job.id); renderJobs(); }, 'btn-sm')), hint(job.error, 'error'));
    }
    const part = job.total ? job.done / job.total : 0;
    const fill = h('div', { className: 'progress-fill' });
    fill.style.width = pct(part);
    const left = job.seconds_left === null ? '' : `, ${job.seconds_left > 90 ? `${Math.round(job.seconds_left / 60)} min` : `${Math.ceil(job.seconds_left)}s`} left`;
    return h('div', { className: 'job' },
      row(h('strong', {}, job.title), button('Cancel', () => request('POST', `/jobs/${job.id}/cancel`).then(poll, (e) => toast(e.message)), 'btn-sm')),
      hint(job.status === 'queued' ? 'Waiting' : `${job.message}${job.total ? ` ${pct(part)}` : ''}${left}`),
      h('div', { className: 'progress-track' }, fill));
  }));
}
const busyWith = (sec) => S.jobs.some((j) => isActive(j) && (j.kind === 'track' || j.kind === 'fix') && j.section === sec.id);

// --- Tracking ---

async function trackSection(sec) {
  const marks = Object.fromEntries(Object.entries(sec.marks).filter(([f]) => inside(sec, Number(f))));
  await saveNow();
  return enqueue('/tracks', { section: sec.id, name: sec.name, first: sec.first, count: sec.count, marks, model: S.model });
}
function applyFix(sec) {
  const track = trackOf(sec);
  return enqueue(`/tracks/${track.id}/fix`, { marks: Object.fromEntries(pendingFrames(sec).map((f) => [f, sec.marks[f]])) });
}
async function undoFix(sec) {
  try {
    const track = await api('POST', here(`/tracks/${sec.track}/undo`));
    S.tracks.set(track.id, track);
    for (const s of S.sections) if (s.track === track.id) s.marks = structuredClone(latest(track).marks);
    commit();
  } catch (error) { toast(error.message); }
}
function trackAll() {
  const ready = S.sections.filter((s) => !busyWith(s) && status(s)[1] === 'todo');
  if (!ready.length) { toast('Nothing to track. Click the subject in each section first.'); return; }
  ready.forEach((s) => (trackOf(s) && covers(trackOf(s), s) ? applyFix(s) : trackSection(s)));
}
function jumpToProblem() {
  const sec = active();
  const found = sec ? problems(sec) : [];
  if (!found.length) { toast('No problem spots in this section.'); return; }
  video.pause();
  seek((found.find((p) => p.start > S.frame) || found[0]).start);
}

// --- Marks on the subject ---

function setMarks(sec, change) {
  const marks = structuredClone(sec.marks[S.frame] || { points: [], box: null });
  change(marks);
  if (marks.points.length || marks.box) sec.marks[S.frame] = marks;
  else delete sec.marks[S.frame];
  commit();
}

// --- Framing ---

function setBox(sec, box) {
  const [x, y, w, height] = box;
  if (!trackOf(sec)) {
    sec.keys = putRow(sec.keys, [S.frame, x, y, w, height].map((v) => Math.round(v * 10) / 10));
    return;
  }
  const old = boxAt(sec, S.frame);
  const [dx, dy, fw, fh] = sec.adjust.length ? between(sec.adjust, S.frame) : [0, 0, 1, 1];
  const values = [dx + x + w / 2 - old[0] - old[2] / 2, dy + y + height / 2 - old[1] - old[3] / 2, (fw * w) / old[2], (fh * height) / old[3]];
  sec.adjust = putRow(sec.adjust, [S.frame, ...values.map((v) => Math.round(v * 1000) / 1000)]);
}
const lockedShape = (sec) => sec.framing === 'crop' && sec.size !== 'auto';

function dragBox(start, handle, dx, dy, locked) {
  const { width, height } = S.project;
  let [x, y, w, ht] = start;
  if (handle === 'move') return [clamp(x + dx, 0, width - w), clamp(y + dy, 0, height - ht), w, ht];
  const min = Math.max(24, width / 60);
  let [x2, y2] = [x + w, y + ht];
  if (handle.includes('w')) x = clamp(x + dx, 0, x2 - min);
  if (handle.includes('e')) x2 = clamp(x2 + dx, x + min, width);
  if (handle.includes('n')) y = clamp(y + dy, 0, y2 - min);
  if (handle.includes('s')) y2 = clamp(y2 + dy, y + min, height);
  if (!locked) return [x, y, x2 - x, y2 - y];
  // Keep the shape and the centre, as the export does.
  const [cx, cy, shape] = [start[0] + w / 2, start[1] + ht / 2, w / ht];
  const grow = handle.length === 1 && 'ns'.includes(handle) ? (y2 - y) / ht : (x2 - x) / w;
  const half = Math.min((w * grow ** 2) / 2, cx, width - cx, cy * shape, (height - cy) * shape);
  w = Math.max(min, half * 2);
  return [cx - w / 2, cy - w / shape / 2, w, w / shape];
}

// --- Mouse on the picture ---

function at(e) {
  const r = canvas.getBoundingClientRect();
  return [((e.clientX - r.left) / r.width) * S.project.width, ((e.clientY - r.top) / r.height) * S.project.height];
}
function handleAt([x, y], box) {
  const reach = 11 * screenUnit();
  const found = HANDLES.find(([, u, v]) => Math.hypot(box[0] + u * box[2] - x, box[1] + v * box[3] - y) < reach);
  if (found) return found[0];
  return x >= box[0] && x <= box[0] + box[2] && y >= box[1] && y <= box[1] + box[3] ? 'move' : null;
}
const CURSORS = { nw: 'nwse-resize', se: 'nwse-resize', ne: 'nesw-resize', sw: 'nesw-resize', n: 'ns-resize', s: 'ns-resize', e: 'ew-resize', w: 'ew-resize', move: 'grab' };
const editsBox = (sec) => S.tab === 'look' && (sec.framing === 'crop' || !['subject', 'none'].includes(sec.mask));

let press = null;
canvas.addEventListener('contextmenu', (e) => e.preventDefault());
canvas.addEventListener('pointerdown', (e) => {
  const sec = active();
  if (!S.project || video.seeking) return;
  if (live.trace) {
    live.trace.push(at(e));
    press = { kind: 'trace' };
    canvas.setPointerCapture(e.pointerId);
    draw();
    return;
  }
  if (!sec || !inside(sec, S.frame) || showsOutput()) { togglePlay(); return; }
  video.pause();
  if (S.tab === 'subject') press = { kind: 'mark', from: at(e), keep: !(S.exclude || e.button === 2) };
  else if (editsBox(sec)) {
    const box = boxAt(sec, S.frame);
    const handle = box && handleAt(at(e), box);
    if (handle) press = { kind: 'box', from: at(e), handle, box };
  }
  if (press) canvas.setPointerCapture(e.pointerId);
});
canvas.addEventListener('pointermove', (e) => {
  const sec = active();
  if (!S.project || !sec) return;
  const point = at(e);
  if (!press) {
    const box = !live.trace && editsBox(sec) && !showsOutput() && inside(sec, S.frame) && boxAt(sec, S.frame);
    canvas.style.cursor = live.trace || S.tab === 'subject' ? 'crosshair' : (box && CURSORS[handleAt(point, box)]) || 'default';
    return;
  }
  if (press.kind === 'trace') {
    const last = live.trace[live.trace.length - 1];
    if (Math.hypot(point[0] - last[0], point[1] - last[1]) > 6 * screenUnit()) live.trace.push(point);
  } else {
    const [dx, dy] = [point[0] - press.from[0], point[1] - press.from[1]];
    if (Math.hypot(dx, dy) > 6 * screenUnit()) press.moved = true;
    if (!press.moved) return;
    if (press.kind === 'mark') {
      const [a, b] = [press.from, [clamp(point[0], 0, S.project.width), clamp(point[1], 0, S.project.height)]];
      live.dragMark = [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[0], b[0]), Math.max(a[1], b[1])];
    } else live.box = dragBox(press.box, press.handle, dx, dy, lockedShape(sec));
  }
  draw();
});
canvas.addEventListener('pointerup', () => {
  const sec = active();
  const done = press;
  press = null;
  if (!done || !sec || done.kind === 'trace') return;
  const round = (v) => Math.round(v * 10) / 10;
  if (done.kind === 'box') {
    const box = live.box;
    live.box = null;
    if (box) { setBox(sec, box); commit(); }
  } else if (live.dragMark) {
    const box = live.dragMark.map(round);
    live.dragMark = null;
    setMarks(sec, (m) => { m.box = box; });
  } else {
    const [x, y] = done.from;
    setMarks(sec, (m) => {
      const near = m.points.findIndex((p) => Math.hypot(p[0] - x, p[1] - y) < 10 * screenUnit());
      if (near >= 0) m.points.splice(near, 1);
      else m.points.push([round(x), round(y), done.keep ? 1 : 0]);
    });
  }
});
canvas.addEventListener('pointercancel', () => { press = null; live.box = null; live.dragMark = null; draw(); });

function startTrace() {
  const sec = active();
  if (!boxAt(sec, S.frame, 'shape')) return;
  video.pause();
  setOutput(false);
  live.trace = [];
  $('traceBanner').hidden = false;
  draw();
}
function endTrace(keep) {
  const sec = active();
  const points = live.trace;
  live.trace = null;
  $('traceBanner').hidden = true;
  if (keep && points && points.length > 2) {
    const [x, y, w, height] = boxAt(sec, S.frame, 'shape');
    sec.outline = points.map(([a, b]) => [(a - x) / w, (b - y) / height].map((v) => Math.round(v * 1e4) / 1e4));
    commit();
  } else {
    if (keep) toast('An outline needs at least three points.');
    draw();
  }
}

// --- Section actions ---

function selectSection(id, go = false) {
  S.activeId = id;
  if (go && !inside(active(), S.frame)) seek(active().first);
  commit();
}
function newSection() {
  const count = Math.min(Math.max(1, Math.round(S.project.fps * 5)), S.project.frames - S.frame);
  const sec = makeSection(S.frame, count, `Section ${S.sections.length + 1}`, active());
  S.sections.push(sec);
  selectSection(sec.id);
}
function trimmed(sec) {
  const track = trackOf(sec);
  if (track && !covers(track, sec)) toast('Longer than what was tracked. Track it again before exporting.');
  commit();
}
function setIn() {
  const sec = active();
  if (!sec) return;
  const end = Math.max(sec.first + sec.count, S.frame + 1);
  sec.first = S.frame;
  sec.count = end - S.frame;
  trimmed(sec);
}
function setOut() {
  const sec = active();
  if (!sec) return;
  if (S.frame < sec.first) { toast('The end must come after the start.'); return; }
  sec.count = S.frame - sec.first + 1;
  trimmed(sec);
}
function splitAt(sec, frame) {
  const right = { ...structuredClone(sec), id: newId(), name: `Section ${S.sections.length + 1}`, first: frame, count: sec.first + sec.count - frame };
  sec.count = frame - sec.first;
  S.sections.splice(S.sections.indexOf(sec) + 1, 0, right);
  return right;
}
function split() {
  const sec = active();
  if (!sec || S.frame <= sec.first || !inside(sec, S.frame)) { toast('Move inside the section, past its first frame, to split it.'); return; }
  S.activeId = splitAt(sec, S.frame).id;
  commit();
}

function deleteSection(sec) {
  if (live.trace) endTrace(false);
  S.sections = S.sections.filter((s) => s !== sec);
  if (S.activeId === sec.id) {
    // Move on to the following section, so Delete can be pressed again.
    const order = [...S.sections].sort((a, b) => a.first - b.first);
    const next = order.find((s) => s.first >= sec.first) || order[order.length - 1];
    S.activeId = next ? next.id : null;
    if (next && !inside(next, S.frame)) { video.pause(); seek(next.first); }
  }
  commit();
  toast(`${sec.name} deleted. Ctrl+Z brings it back.`);
}
function deleteHere() {
  if (isStill()) return;
  const sec = sectionAt(S.frame) || active();
  if (sec) deleteSection(sec);
}
// A cut-out needs a tight edge, while a darkened background looks better with some room.
// Edges the user has chosen are left alone.
function setTransparent(sec, on) {
  const [roomy, tight] = [[12, 5, 7], [0, 2, 2]];
  const [from, to] = on ? [roomy, tight] : [tight, roomy];
  sec.transparent = on;
  if ([sec.expand, sec.feather, sec.close].every((v, i) => v === from[i])) {
    [sec.expand, sec.feather, sec.close] = to;
    if (on) toast('Edge tightened for a clean cut-out. Adjust it on the Crop & look tab.');
  }
  commit();
}
function clearKeys(sec) {
  sec[keyField(sec)] = [];
  commit();
}
function sectionMenu(e, sec) {
  if (live.trace) return;
  if (sec.id !== S.activeId) selectSection(sec.id);
  openMenu(e, [
    [trackOf(sec) ? 'Clear nudges' : 'Clear keyframes', () => clearKeys(sec), !sec[keyField(sec)].length],
    [`Delete ${sec.name}`, () => deleteSection(sec)],
  ]);
}

async function loadCuts() {
  const { sensitivity, seconds: gap } = S.cutOptions;
  S.cuts = await api('GET', here(`/scenes?sensitivity=${sensitivity}&seconds=${gap}`));
  renderPanel();
  redraw();
}
function useCuts() {
  const edges = [0, ...S.cuts, S.project.frames];
  const made = edges.slice(0, -1).map((first, i) => makeSection(first, edges[i + 1] - first, `Scene ${i + 1}`, active()));
  S.sections = [...S.sections.filter(isTouched), ...made]; // never throw away work
  S.activeId = made[0].id;
  S.cuts = null;
  commit();
  toast(`Made ${made.length} sections.`);
}

// --- The side panel ---

const panels = {
  subject() {
    const sec = active();
    if (!sec) return [hint('Make a section first.')];
    const track = trackOf(sec);
    const pending = pendingFrames(sec);
    const busy = busyWith(sec);
    const fast = S.model.endsWith(FAST);
    const setModel = (name, quick) => { S.model = name + (quick ? FAST : ''); commit(); };
    const pickModel = [
      choice('Model', baseModel(S.model), S.models.map((m) => [m, MODELS[m]]), (v) => setModel(v, fast)),
      !isStill() && check('Fast, with rougher edges', fast, (on) => setModel(baseModel(S.model), on)),
    ];
    const usable = track && covers(track, sec);
    const marked = Object.keys(sec.marks).map(Number).filter((f) => inside(sec, f));
    const spots = problems(sec);
    const versions = track ? track.versions.length : 0;
    const keepOrNot = h('div', { className: 'segmented' },
      button('Keep', () => { S.exclude = false; renderPanel(); }, S.exclude ? '' : 'btn-emerald'),
      button('Exclude', () => { S.exclude = true; renderPanel(); }, S.exclude ? 'btn-danger' : ''));
    if (isStill()) {
      return [card('Mark the subject',
        keepOrNot,
        hint(track ? 'Click what is missing, or right-click what should go.' : 'Click the subject, or drag a box around it.'),
        busy && hint('Finding the outline…', 'warn'),
        sec.marks[0] && button('Clear marks', () => { delete sec.marks[0]; commit(); }, 'btn-sm'),
        pickModel)];
    }
    return [
      card('Mark the subject',
        keepOrNot,
        hint(track ? 'To fix a frame, click what is missing or right-click what should go.' : 'Click the subject on one clear frame, or drag a box around it.'),
        h('div', { id: 'previewNote', className: 'hint warn' }, previewNote),
        marked.length > 0 && h('div', { className: 'chips' }, marked.map((f) =>
          button(`${clock(f)}${isPending(sec, f) && track ? ' new' : ''}`, () => { video.pause(); seek(f); }, `chip ${f === S.frame ? 'btn-primary' : ''}`))),
        sec.marks[S.frame] && button('Clear marks on this frame', () => { delete sec.marks[S.frame]; commit(); }, 'btn-sm')),
      card('Track',
        !track && pickModel,
        usable && pending.length > 0 && button(`Apply fix (${pending.length} frame${pending.length > 1 ? 's' : ''})`, () => applyFix(sec), 'btn-emerald', { disabled: busy }),
        !usable && button(track ? 'Track again' : 'Track subject', () => trackSection(sec), 'btn-emerald', { disabled: busy || !marked.length }),
        track && versions > 1 && button('Undo last fix', () => undoFix(sec), 'btn-sm', { disabled: busy }),
        usable && h('details', {}, h('summary', { className: 'hint' }, 'Start over'),
          pickModel,
          button('Track again from all marks', () => trackSection(sec), 'btn-sm', { disabled: busy || !marked.length })),
        hint(usable ? `Tracked with ${modelName(track.model)}. ${versions - 1 ? `${versions - 1} fix${versions > 2 ? 'es' : ''} applied.` : ''}`
          : `${sec.count} frames, ${seconds(sec.count).toFixed(1)}s.`)),
      usable && card('Spots to check',
        spots.length ? h('div', { className: 'chips' }, spots.slice(0, 60).map((p) =>
          button(`${clock(p.start)} ${p.kind === 'missing' ? 'lost' : 'jump'}`, () => { video.pause(); seek(p.start); }, 'chip warn')))
          : hint('No sudden jumps or lost subject. Play it through to be sure.')),
    ];
  },

  look() {
    const sec = active();
    if (!sec) return [hint('Make a section first.')];
    const set = (key) => (value) => { sec[key] = value; commit(); };
    const drag = (key) => (value) => { sec[key] = value; draw(); };
    const track = trackOf(sec);
    const path = pathOf(sec);
    const field = keyField(sec);
    const width = h('input', { type: 'number', min: 64, max: 3840, step: 2, value: sec.custom[0], ariaLabel: 'Width' });
    const height = h('input', { type: 'number', min: 64, max: 3840, step: 2, value: sec.custom[1], ariaLabel: 'Height' });
    const custom = () => { sec.custom = [width, height].map((el) => clamp(Math.round((Number(el.value) || 1080) / 2) * 2, 64, 3840)); commit(); };
    width.onchange = height.onchange = custom;
    const shape = !['subject', 'none'].includes(sec.mask);
    return [
      path && path.error && hint(path.error, 'error'),
      card('Framing',
        choice('Picture', sec.framing, [['crop', 'Crop to the subject'], ['full', 'Keep the full frame']], set('framing')),
        sec.framing === 'crop' && [
          choice('Size', sec.size, [['auto', 'Fit the subject'], ['9:16', '9:16 vertical'], ['4:5', '4:5 portrait'], ['1:1', '1:1 square'], ['16:9', '16:9 wide'], ['source', 'Same as the original'], ['custom', 'Custom']], set('size')),
          sec.size === 'custom' && row(width, '×', height),
        ],
        track && sec.framing === 'crop' && [
          slider('Padding', sec.pad, [0, 200, 1], px, drag('pad')),
          !isStill() && slider('Smoothing', sec.smooth, [0, 2, 0.05], (v) => `${v.toFixed(2)}s`, drag('smooth')),
          !isStill() && check('Keep the zoom steady', sec.fixed, set('fixed')),
        ]),
      editsBox(sec) && isStill() && sec[field].length > 0 && button('Reset the box', () => clearKeys(sec)),
      editsBox(sec) && !isStill() && card(track ? 'Nudges' : 'Keyframes',
        hint(track ? 'The crop follows the subject. Drag the box to shift it; add nudges on other frames to move between them.'
          : 'Nothing is tracked here. Drag the box on two or more frames and it moves between them.'),
        sec[field].length > 0 && h('div', { className: 'chips' }, sec[field].map(([f]) =>
          button(clock(f), () => { video.pause(); seek(f); }, `chip ${f === S.frame ? 'btn-primary' : ''}`))),
        row(
          button('Add here', () => { const box = boxAt(sec, S.frame); if (box) { setBox(sec, box); commit(); } }, 'btn-sm grow', { disabled: !inside(sec, S.frame) }),
          button('Remove here', () => { sec[field] = sec[field].filter((r) => r[0] !== S.frame); commit(); }, 'btn-sm grow', { disabled: !sec[field].some((r) => r[0] === S.frame) }),
          button('Clear all', () => clearKeys(sec), 'btn-sm grow', { disabled: !sec[field].length }))),
      card('Background',
        choice('Keep', sec.mask, [['subject', 'Tracked subject'], ['rect', 'Rectangle'], ['rounded', 'Rounded box'], ['oval', 'Oval'], ['trace', 'Hand-drawn outline'], ['none', 'Everything']], set('mask')),
        sec.mask === 'subject' && !track && hint(isStill() ? 'Click the subject first, on the Subject tab.' : 'Mark and track the subject first, on the Subject tab.', 'warn'),
        sec.mask === 'trace' && row(button(sec.outline.length ? 'Draw again' : 'Draw outline', startTrace, 'btn-amber btn-sm grow', { disabled: !inside(sec, S.frame) })),
        sec.mask !== 'none' && [
          isClear(sec) ? hint('The background is transparent. Change this on the Export tab.')
            : slider('Darkness', sec.opacity, [0, 1, 0.01], pct, drag('opacity')),
          slider('Grow edge', sec.expand, [0, 60, 1], px, shape ? drag('expand') : (v) => { sec.expand = v; }),
          !shape && slider('Fill gaps', sec.close, [0, 40, 1], px, (v) => { sec.close = v; }),
          slider('Soft edge', sec.feather, [0, 40, 1], px, drag('feather')),
        ]),
      S.sections.length > 1 && button('Use these settings in every section', () => {
        for (const other of S.sections) for (const key of LOOK_KEYS) other[key] = structuredClone(sec[key]);
        commit();
        toast('Settings copied to every section.');
      }),
    ];
  },

  sections() {
    const list = S.sections.map((sec) => {
      const [text, kind] = status(sec);
      const time = (value, label, apply) => h('input', {
        type: 'number', step: 0.1, min: 0, value: value.toFixed(2), ariaLabel: label,
        onclick: (e) => e.stopPropagation(),
        onchange: (e) => { apply(clamp(Math.round(Number(e.target.value) * S.project.fps), 0, S.project.frames)); trimmed(sec); },
      });
      const stop = (action) => (e) => { e.stopPropagation(); action(); };
      return h('div', { className: `segment-item ${sec.id === S.activeId ? 'active' : ''}`, onclick: () => selectSection(sec.id, true), oncontextmenu: (e) => { if (!e.target.matches('input')) sectionMenu(e, sec); } },
        h('div', { className: 'seg-top' },
          h('input', { className: 'seg-name', type: 'text', value: sec.name, maxLength: 120, ariaLabel: 'Section name', onclick: (e) => e.stopPropagation(), onchange: (e) => { sec.name = e.target.value.trim() || sec.name; commit(); } }),
          h('span', { className: `badge ${kind}` }, text)),
        h('div', { className: 'seg-times' }, 'In',
          time(seconds(sec.first), 'Start', (f) => { const end = sec.first + sec.count; sec.first = Math.min(f, end - 1); sec.count = end - sec.first; }), 'Out',
          time(seconds(sec.first + sec.count), 'End', (f) => { sec.count = Math.max(1, f - sec.first); })),
        h('div', { className: 'seg-actions' },
          button('Loop', stop(() => { selectSection(sec.id); $('loopCheck').checked = true; seek(sec.first); video.play().catch(() => {}); }), 'btn-sm'),
          button('Duplicate', stop(() => {
            const copy = { ...structuredClone(sec), id: newId(), name: `${sec.name} copy`.slice(0, 120) };
            S.sections.splice(S.sections.indexOf(sec) + 1, 0, copy);
            selectSection(copy.id);
          }), 'btn-sm'),
          button('Delete', stop(() => deleteSection(sec)), 'btn-sm')));
    });
    const scanning = S.jobs.some((j) => j.kind === 'scenes' && isActive(j));
    const options = S.cutOptions;
    const again = () => loadCuts().then(commit, (e) => toast(e.message));
    return [
      card(`Sections (${S.sections.length})`, list.length ? h('div', { className: 'segment-list' }, list) : hint('Use New section under the timeline.')),
      card('Find scene cuts', S.cuts ? [
        hint(S.cuts.length ? `${S.cuts.length} cut${S.cuts.length > 1 ? 's' : ''} found. On the timeline, drag a blue marker to move it or double-click to remove it.` : 'No cuts found. Try a higher sensitivity.'),
        slider('Sensitivity', options.sensitivity, [0, 100, 1], String, (v) => { options.sensitivity = v; }, again),
        slider('Shortest', options.seconds, [0.2, 10, 0.1], (v) => `${v.toFixed(1)}s`, (v) => { options.seconds = v; }, again),
        S.cuts.length > 0 && h('div', { className: 'chips' }, S.cuts.slice(0, 80).map((c) => button(clock(c), () => { video.pause(); seek(c); }, 'chip'))),
        row(button('Add cut here', () => { S.cuts = [...new Set([...S.cuts, S.frame])].filter(Boolean).sort((a, b) => a - b); renderPanel(); redraw(); }, 'btn-sm grow'),
          button('Close', () => { S.cuts = null; renderPanel(); redraw(); }, 'btn-sm grow')),
        button(`Make ${S.cuts.length + 1} sections`, useCuts, 'btn-emerald', { disabled: !S.cuts.length }),
        S.sections.some(isTouched) && hint('Sections you have already worked on are kept.'),
      ] : [
        hint('Checks every frame for sudden changes. You choose which cuts to use.'),
        button(scanning ? 'Looking…' : 'Find cuts', () => (S.project.scenes ? loadCuts().catch((e) => toast(e.message)) : enqueue('/scenes')), '', { disabled: scanning }),
      ]),
    ];
  },

  export() {
    const sec = active();
    const blocked = (s) => {
      if (s.mask === 'subject' && !trackOf(s)) return isStill() ? 'click the subject first' : 'track the subject first';
      if (trackOf(s) && !covers(trackOf(s), s)) return 'track again, it is longer now';
      if (s.mask === 'trace' && !s.outline.length) return 'draw the outline first';
      return null;
    };
    const ready = S.sections.filter((s) => !blocked(s));
    const why = sec && blocked(sec);
    const names = { mp4: 'MP4 video', gif: 'GIF', webp: isStill() ? 'WebP' : 'Animated WebP', png: 'PNG', jpg: 'JPEG' };
    return [
      sec && card(sec.name,
        why && hint(`Not ready: ${why}.`, 'warn'),
        pendingFrames(sec).length > 0 && trackOf(sec) && hint('This section has a fix that is not applied yet.', 'warn'),
        choice('Save as', sec.format, S.project.formats.map((f) => [f, names[f]]), (v) => { sec.format = v; commit(); }),
        canBeClear(sec) ? check('Transparent background', sec.transparent, (v) => setTransparent(sec, v))
          : hint(`For a transparent background, choose ${isStill() ? 'PNG' : 'GIF'} or WebP.`),
        isClear(sec) && sec.mask === 'none' && hint('Everything is kept at the moment. Choose what to keep on the Crop & look tab.', 'warn'),
        sec.format === 'gif' && hint(`GIF has 256 colours${isClear(sec) ? ' and hard edges' : ''}, and large files. Animated WebP looks better and is smaller. For a smaller GIF, set a custom size on the Crop & look tab.`),
        button(isStill() ? 'Export image' : 'Export this section', () => enqueue('/exports', payload(sec)), 'btn-emerald', { disabled: Boolean(why) })),
      S.sections.length > 1 && card('All sections',
        button('Track all marked sections', trackAll),
        button(`Export all ready (${ready.length} of ${S.sections.length})`, () => ready.forEach((s) => enqueue('/exports', payload(s))), '', { disabled: !ready.length }),
        S.sections.filter(blocked).map((s) => hint(`${s.name}: ${blocked(s)}`))),
      card('Finished files', S.project.exports.length ? S.project.exports.map((file) => {
        const url = `/api${here(`/exports/${encodeURIComponent(file.name)}`)}`;
        return h('div', { className: 'sub-box' },
          h('div', { className: 'hint', style: 'overflow-wrap:anywhere;color:var(--text-main)' }, file.name),
          row(hint(file.size < 1e6 ? `${Math.ceil(file.size / 1e3)} KB` : `${(file.size / 1e6).toFixed(1)} MB`),
            h('div', { className: 'transport-group' },
              h('a', { href: `${url}?play=true`, target: '_blank' }, button(/\.(png|jpg)$/.test(file.name) || isStill() ? 'Open' : 'Play', () => {}, 'btn-sm', { tabIndex: -1 })),
              h('a', { href: url }, button('Download', () => {}, 'btn-sm', { tabIndex: -1 })),
              sure('Delete', async () => {
                await request('DELETE', here(`/exports/${encodeURIComponent(file.name)}`)).catch((e) => toast(e.message));
                S.project.exports = await api('GET', here('/exports'));
                renderPanel();
              }))));
      }) : hint(isStill() ? 'Exports appear here.' : 'Exports appear here. MP4 keeps the original sound.')),
    ];
  },
};

function renderPanel() {
  if (!S.project) return;
  const panel = $('panel');
  // Do not rebuild a control while it is being used.
  if (panel.contains(document.activeElement) && document.activeElement.matches('input[type=range]:active')) return;
  const top = panel.scrollTop;
  const open = Boolean(panel.querySelector('details[open]'));
  panel.replaceChildren(...panels[S.tab]().flat(2).filter(Boolean));
  if (open && panel.querySelector('details')) panel.querySelector('details').open = true;
  panel.scrollTop = top;
  for (const tab of $('tabs').children) tab.classList.toggle('active', tab.dataset.tab === S.tab);
}
function setTab(tab) {
  if (live.trace) endTrace(false);
  S.tab = tab;
  if (tab !== 'export') setOutput(false);
  refresh();
}
function setOutput(on) {
  S.output = on;
  $('viewBtn').classList.toggle('active', on);
  if (S.project) redraw();
}

// --- Projects ---

async function showProjects() {
  if (S.project) await saveNow();
  video.pause();
  $('start').hidden = false;
  try {
    const found = await api('GET', '/projects');
    $('projectList').replaceChildren(...(found.length ? [hint('Your projects')] : []), ...found.map((p) =>
      h('div', { className: 'project' },
        button(p.name, () => openProject(p.id), 'open'),
        hint(`${p.width}×${p.height}, ${p.kind === 'image' ? 'image' : `${Math.floor(p.duration / 60)}:${String(Math.floor(p.duration % 60)).padStart(2, '0')}`}`),
        sure('Delete', async () => {
          try {
            if (S.project && S.project.id === p.id) closeProject();
            await request('DELETE', `/projects/${p.id}`);
          } catch (error) { toast(error.message); }
          showProjects();
        }))));
  } catch (error) { toast(error.message); }
}
function closeProject() {
  closeMenu();
  if (live.trace) endTrace(false);
  picture.source = null;
  clearTimeout(saveTimer);
  saveTimer = null;
  S.project = null;
  video.removeAttribute('src');
  video.load(); // lets go of the file, so it can be deleted
  window.history.replaceState(null, '', '#');
  for (const id of ['undoBtn', 'viewBtn', 'fullBtn']) $(id).disabled = true;
  $('projectName').hidden = true;
}
async function openProject(id) {
  let project;
  try {
    project = await api('GET', `/projects/${id}`);
  } catch (error) {
    toast(error.message);
    closeProject();
    showProjects();
    return;
  }
  if (S.project) closeProject();
  S.project = project;
  forgetMasks();
  S.paths.clear();
  S.cuts = null;
  S.jobs = [];
  S.frame = target = 0;
  S.tracks = new Map(project.tracks.map((t) => [t.id, t]));
  const state = project.state || {};
  S.cutOptions = { ...CUTS, ...state.cuts };
  preview.frame = -1;
  stillTried = '';
  document.body.classList.toggle('still', isStill());
  S.sections = (state.sections && state.sections.length) || project.state ? state.sections || [] : [makeSection(0, project.frames, isStill() ? 'Image' : 'Section 1')];
  S.sections = S.sections.map(fillIn);
  S.activeId = state.activeId || (S.sections[0] && S.sections[0].id) || null;
  S.model = S.models.includes(baseModel(state.model || '')) ? state.model : S.models[0] || 'tiny';
  for (const sec of S.sections) {
    if (!S.tracks.has(sec.track)) sec.track = null;
    // Pick up tracking that finished while the page was closed.
    const since = sec.track ? S.tracks.get(sec.track).created : 0;
    const newer = project.tracks.filter((t) => t.section === sec.id && t.created > since).sort((a, b) => b.created - a.created)[0];
    if (newer) { sec.track = newer.id; sec.adjust = []; }
  }
  history = [];
  window.history.replaceState(null, '', `#${id}`);
  $('projectName').value = project.name;
  $('projectName').hidden = false;
  $('start').hidden = true;
  for (const b of ['viewBtn', 'fullBtn']) $(b).disabled = false;
  if (!S.models.length) toast('No SAM 2 model files were found, so tracking is unavailable.');
  resetView();
  fit();
  setTab('subject');
  commit();
  if (project.ready) loadView();
  const earlier = await api('GET', here('/jobs')).catch(() => []);
  earlier.filter((j) => !isActive(j)).forEach((j) => { handled.add(j.id); dismissed.add(j.id); });
  poll();
}
function loadView() {
  const url = `/api${here('/view')}`;
  if (isStill()) {
    const image = new Image();
    image.onload = () => {
      if (!S.project || url !== `/api${here('/view')}`) return; // another project was opened meanwhile
      picture.source = image;
      refresh();
    };
    image.onerror = () => toast('The browser could not show this image.');
    image.src = url;
    return;
  }
  picture.source = video;
  video.src = url;
  video.load();
  video.addEventListener('loadedmetadata', () => seek(active() ? active().first : 0), { once: true });
}
video.addEventListener('error', () => { if (S.project && video.src) toast('The browser could not play this video.'); });

function upload(file) {
  if (!file) return;
  const bar = $('uploadBar');
  bar.hidden = false;
  $('chooseBtn').disabled = true;
  const sending = new XMLHttpRequest(); // fetch cannot report upload progress
  sending.open('PUT', `/api/projects?name=${encodeURIComponent(file.name)}`);
  sending.setRequestHeader('X-Studio', '1');
  sending.upload.onprogress = (e) => {
    bar.querySelector('.progress-fill').style.width = pct(e.loaded / e.total);
    $('uploadText').textContent = e.loaded < e.total ? `Copying ${pct(e.loaded / e.total)}` : 'Reading the video';
  };
  sending.onloadend = () => {
    bar.hidden = true;
    $('chooseBtn').disabled = false;
    let answer = {};
    try { answer = JSON.parse(sending.responseText); } catch { /* reported below */ }
    if (sending.status === 200) openProject(answer.id);
    else toast(typeof answer.detail === 'string' ? answer.detail : 'The upload failed.');
  };
  sending.send(file);
}

// --- Wiring ---

$('chooseBtn').onclick = () => $('fileInput').click();
$('fileInput').onchange = (e) => { upload(e.target.files[0]); e.target.value = ''; };
document.addEventListener('dragover', (e) => { e.preventDefault(); $('start').classList.add('drag-over'); });
document.addEventListener('dragleave', (e) => { if (!e.relatedTarget) $('start').classList.remove('drag-over'); });
document.addEventListener('drop', async (e) => {
  e.preventDefault();
  $('start').classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (!file) return;
  if ($('start').hidden) await showProjects();
  upload(file);
});
$('projectsBtn').onclick = () => {
  if ($('start').hidden) showProjects();
  else if (S.project) $('start').hidden = true;
};
$('projectName').onchange = async (e) => {
  const name = e.target.value.trim();
  if (!name) { e.target.value = S.project.name; return; }
  await request('PATCH', here(), { name }).then(() => { S.project.name = name; }, (error) => toast(error.message));
};
$('undoBtn').onclick = undo;
$('unloadBtn').onclick = unloadModel;
window.addEventListener('focus', checkLoaded);
$('viewBtn').onclick = () => setOutput(!S.output);
function fullscreen() {
  if (document.fullscreenElement) document.exitFullscreen();
  else $('stageColumn').requestFullscreen().then(() => setOutput(true)).catch(() => toast('Fullscreen is not available here.'));
}
$('fullBtn').onclick = fullscreen;
document.addEventListener('fullscreenchange', () => { if (!document.fullscreenElement) setOutput(false); });

$('playBtn').onclick = togglePlay;
$('back1s').onclick = () => step(-Math.round(S.project.fps));
$('fwd1s').onclick = () => step(Math.round(S.project.fps));
$('back1f').onclick = () => step(-1);
$('fwd1f').onclick = () => step(1);
$('soundCheck').onchange = (e) => { video.muted = !e.target.checked; };
$('newBtn').onclick = newSection;
$('inBtn').onclick = setIn;
$('outBtn').onclick = setOut;
$('splitBtn').onclick = split;
$('traceDone').onclick = () => endTrace(true);
$('traceCancel').onclick = () => endTrace(false);
for (const tab of $('tabs').children) tab.onclick = () => setTab(tab.dataset.tab);

setupTimeline({
  seek: (f) => { video.pause(); seek(f); },
  select: (id) => selectSection(id),
  trimmed: () => trimmed(active()),
  cutsChanged: () => renderPanel(),
  menu: sectionMenu,
});
new ResizeObserver(() => { if (S.project) { fit(); redraw(); } }).observe($('stageWrap'));

const KEYS = {
  ' ': togglePlay, i: setIn, o: setOut, s: split, f: fullscreen, n: jumpToProblem,
  v: () => setOutput(!S.output),
  Delete: deleteHere,
  Escape: () => { if (live.trace) endTrace(false); },
  Enter: () => { if (live.trace) endTrace(true); },
};
document.addEventListener('keydown', (e) => {
  if (!S.project || !$('start').hidden) return;
  if (e.target.matches('input[type=text], input[type=number], select')) return;
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); undo(); return; }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
    if (e.target.matches('input[type=range]')) return;
    e.preventDefault();
    step((e.key === 'ArrowLeft' ? -1 : 1) * (e.shiftKey ? Math.round(S.project.fps) : 1));
    return;
  }
  const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  if (isStill() && 'ios'.includes(key)) return;
  const action = KEYS[key];
  if (!action || (e.key === 'Enter' && !live.trace)) return;
  // Space and Enter must still press a button reached with the keyboard.
  if (e.key === ' ' && e.target.matches('button, summary, a, input') && e.target.matches(':focus-visible')) return;
  e.preventDefault();
  action();
});

S.models = await api('GET', '/models').catch((e) => { toast(e.message); return []; });
checkLoaded();
if (/^#[0-9a-f]{12}$/.test(location.hash)) openProject(location.hash.slice(1));
else showProjects();
