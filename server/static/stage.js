// Drawing the picture: the editor overlays and an accurate preview of the export.

import {
  $, S, active, clamp, inside, isClear, isPending, isStill, masksFor, trackOf, lastFrame,
} from './model.js';

const video = $('video');
const canvas = $('stage');
const ctx = canvas.getContext('2d');
const layer = document.createElement('canvas');
const layerCtx = layer.getContext('2d');
const maskCanvas = document.createElement('canvas');
const maskCtx = maskCanvas.getContext('2d', { willReadFrequently: true });

// What to draw: the video element, or an image.
export const picture = { source: null };

// Set by the page while the user is dragging or tracing.
export const live = { box: null, trace: null, dragMark: null };
// Preview mask of unapplied marks: { frame, key, image }
export const preview = { frame: -1, image: null };

export const pathOf = (sec) => S.paths.get(sec.id);

// The crop (or, in full-frame mode, the shape) box shown on a frame.
export function boxAt(sec, frame, kind = sec.framing === 'crop' ? 'boxes' : 'shape') {
  const path = pathOf(sec);
  const rows = path && path[kind];
  if (!rows) return null;
  return rows[clamp(frame - sec.first, 0, rows.length - 1)];
}

let shown = null; // which mask maskCanvas holds
function loadBits(bundle, frame) {
  const index = frame - bundle.first;
  if (index < 0 || index >= bundle.count) return false;
  if (shown && shown[0] === bundle && shown[1] === index) return true;
  const { width, height, bits } = bundle;
  if (maskCanvas.width !== width || maskCanvas.height !== height) {
    maskCanvas.width = width;
    maskCanvas.height = height;
  }
  const image = maskCtx.createImageData(width, height);
  const pixels = new Uint32Array(image.data.buffer);
  const start = (index * width * height) / 8; // the server keeps width a multiple of 8
  for (let i = 0; i < pixels.length; i += 8) {
    const byte = bits[start + (i >> 3)];
    if (byte) for (let b = 0; b < 8; b++) if (byte & (128 >> b)) pixels[i + b] = 0xffffffff;
  }
  maskCtx.putImageData(image, 0, 0);
  shown = [bundle, index];
  return true;
}

function shapePath(c, sec, [x, y, w, h]) {
  c.beginPath();
  if (sec.mask === 'oval') c.ellipse(x + w / 2, y + h / 2, w / 2, h / 2, 0, 0, Math.PI * 2);
  else if (sec.mask === 'rounded') c.roundRect(x, y, w, h, Math.min(w, h) * 0.16);
  else if (sec.mask === 'trace' && sec.outline.length > 2) {
    sec.outline.forEach(([u, v]) => c.lineTo(x + u * w, y + v * h));
    c.closePath();
  } else c.rect(x, y, w, h);
}

// Stands for transparency, as in other image editors.
let squares = null;
function checkerboard(c) {
  if (!squares) {
    const tile = document.createElement('canvas');
    tile.width = tile.height = 24;
    const t = tile.getContext('2d');
    t.fillStyle = '#d4d8df';
    t.fillRect(0, 0, 24, 24);
    t.fillStyle = '#a3aab6';
    t.fillRect(0, 0, 12, 12);
    t.fillRect(12, 12, 12, 12);
    squares = c.createPattern(tile, 'repeat');
  }
  c.setTransform(1, 0, 0, 1, 0, 0);
  c.fillStyle = squares;
  c.fillRect(0, 0, c.canvas.width, c.canvas.height);
}

function drawVideo(c) {
  // The browser copy can be smaller than the source, so always draw at source size.
  c.drawImage(picture.source, 0, 0, S.project.width, S.project.height);
}

// Darken everything outside the section's mask. c is set up in source pixels.
function blackout(c, sec, frame, target) {
  const clear = isClear(sec);
  if (sec.mask === 'none' || (sec.opacity === 0 && !clear)) return;
  const { width, height } = S.project;
  let drawMask;
  if (sec.mask === 'subject') {
    const bundle = masksFor(sec, false, target.redraw);
    if (!bundle || !loadBits(bundle, frame)) return;
    drawMask = () => layerCtx.drawImage(maskCanvas, 0, 0, width, height);
  } else {
    const box = live.box || boxAt(sec, frame, 'shape');
    if (!box) return;
    drawMask = () => {
      shapePath(layerCtx, sec, box);
      layerCtx.fillStyle = layerCtx.strokeStyle = '#fff';
      layerCtx.fill();
      layerCtx.lineWidth = 2 * sec.expand * pixel();
      layerCtx.lineJoin = 'round';
      if (sec.expand) layerCtx.stroke();
    };
  }
  if (layer.width !== target.width || layer.height !== target.height) {
    layer.width = target.width;
    layer.height = target.height;
  }
  layerCtx.setTransform(1, 0, 0, 1, 0, 0);
  layerCtx.globalCompositeOperation = 'source-over';
  layerCtx.clearRect(0, 0, layer.width, layer.height);
  layerCtx.setTransform(c.getTransform());
  if (sec.feather) { // OpenCV's blur strength for the same radius
    const sigma = (0.3 * (sec.feather - 1) + 0.8) * pixel() * c.getTransform().a;
    layerCtx.filter = `blur(${sigma.toFixed(2)}px)`;
  }
  drawMask();
  layerCtx.filter = 'none';
  layerCtx.globalCompositeOperation = 'source-in';
  drawVideo(layerCtx);
  c.save();
  if (clear) checkerboard(c);
  else {
    c.fillStyle = `rgba(0,0,0,${sec.opacity})`;
    c.fillRect(-width, -height, width * 3, height * 3);
  }
  c.setTransform(1, 0, 0, 1, 0, 0);
  c.drawImage(layer, 0, 0);
  c.restore();
}

// Mask sizes are set in pixels at 1280 wide.
const pixel = () => Math.max(1, S.project.width / 1280);

function resize(width, height) {
  const scale = Math.min(1, 1280 / Math.max(width, height));
  const [w, h] = [Math.round(width * scale), Math.round(height * scale)];
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
    fit();
  }
  return scale;
}

export function fit() {
  const wrap = $('stageWrap');
  const scale = Math.min((wrap.clientWidth - 24) / canvas.width, (wrap.clientHeight - 24) / canvas.height);
  canvas.style.width = `${Math.max(1, canvas.width * scale)}px`;
  canvas.style.height = `${Math.max(1, canvas.height * scale)}px`;
}

function drawOutput(sec) {
  const path = pathOf(sec);
  const size = (path && path.size) || [S.project.width, S.project.height];
  const scale = resize(...size);
  const box = (sec.framing === 'crop' && boxAt(sec, S.frame, 'boxes')) || [0, 0, S.project.width, S.project.height];
  const zoom = Math.min(size[0] / box[2], size[1] / box[3]) * scale;
  const left = (size[0] * scale - box[2] * zoom) / 2;
  const top = (size[1] * scale - box[3] * zoom) / 2;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  if (isClear(sec)) checkerboard(ctx);
  else {
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }
  ctx.save();
  ctx.beginPath();
  ctx.rect(left, top, box[2] * zoom, box[3] * zoom);
  ctx.clip();
  ctx.setTransform(zoom, 0, 0, zoom, left - box[0] * zoom, top - box[1] * zoom);
  drawVideo(ctx);
  blackout(ctx, sec, S.frame, { width: canvas.width, height: canvas.height, redraw: draw });
  ctx.restore();
}

function drawSubjectMask(sec) {
  const { width, height } = S.project;
  let source = null;
  if (isPending(sec, S.frame) && preview.frame === S.frame && preview.image) source = preview.image;
  else {
    const bundle = masksFor(sec, true, draw);
    if (bundle && loadBits(bundle, S.frame)) source = maskCanvas;
  }
  if (!source) return;
  if (layer.width !== canvas.width || layer.height !== canvas.height) {
    layer.width = canvas.width;
    layer.height = canvas.height;
  }
  layerCtx.setTransform(1, 0, 0, 1, 0, 0);
  for (const [colour, mode] of [['rgba(5,7,12,0.62)', 'destination-out'], ['rgba(16,185,129,0.22)', 'destination-in']]) {
    layerCtx.globalCompositeOperation = 'source-over';
    layerCtx.clearRect(0, 0, layer.width, layer.height);
    layerCtx.fillStyle = colour;
    layerCtx.fillRect(0, 0, layer.width, layer.height);
    layerCtx.globalCompositeOperation = mode;
    layerCtx.drawImage(source, 0, 0, layer.width, layer.height);
    ctx.drawImage(layer, 0, 0, width, height);
  }
}

function drawMarks(sec, unit) {
  const marks = sec.marks[S.frame];
  const box = live.dragMark || (marks && marks.box);
  if (box) {
    ctx.strokeStyle = '#10b981';
    ctx.lineWidth = 2 * unit;
    ctx.setLineDash([6 * unit, 4 * unit]);
    ctx.strokeRect(box[0], box[1], box[2] - box[0], box[3] - box[1]);
    ctx.setLineDash([]);
  }
  for (const [x, y, keep] of (marks && marks.points) || []) {
    ctx.beginPath();
    ctx.arc(x, y, 7 * unit, 0, Math.PI * 2);
    ctx.fillStyle = keep ? '#10b981' : '#ef4444';
    ctx.fill();
    ctx.lineWidth = 2 * unit;
    ctx.strokeStyle = '#fff';
    ctx.stroke();
  }
}

export const HANDLES = [['nw', 0, 0], ['n', 0.5, 0], ['ne', 1, 0], ['e', 1, 0.5], ['se', 1, 1], ['s', 0.5, 1], ['sw', 0, 1], ['w', 0, 0.5]];

function drawBox([x, y, w, h], unit, dim) {
  const { width, height } = S.project;
  if (dim) {
    ctx.fillStyle = 'rgba(0,0,0,0.5)';
    ctx.beginPath();
    ctx.rect(0, 0, width, height);
    ctx.rect(x, y, w, h);
    ctx.fill('evenodd');
  }
  ctx.strokeStyle = '#818cf8';
  ctx.lineWidth = 2 * unit;
  ctx.strokeRect(x, y, w, h);
  ctx.fillStyle = '#fff';
  const s = 9 * unit;
  for (const [, u, v] of HANDLES) {
    ctx.fillRect(x + u * w - s / 2, y + v * h - s / 2, s, s);
    ctx.strokeRect(x + u * w - s / 2, y + v * h - s / 2, s, s);
  }
}

// Source pixels per screen pixel, so handles stay the same size on screen.
export const screenUnit = () => S.project.width / Math.max(1, canvas.getBoundingClientRect().width);
export const showsOutput = () => S.output || S.tab === 'export';

export function draw() {
  if (!S.project || !picture.source || (picture.source === video && video.readyState < 2)) return;
  const sec = active();
  if (sec && inside(sec, S.frame) && showsOutput() && !live.trace) {
    drawOutput(sec);
    return;
  }
  const scale = resize(S.project.width, S.project.height);
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  drawVideo(ctx);
  if (!sec || !inside(sec, S.frame)) return;
  const unit = screenUnit();
  if (S.tab === 'subject') {
    drawSubjectMask(sec);
    drawMarks(sec, unit);
  } else if (S.tab === 'look') {
    if (!live.trace) blackout(ctx, sec, S.frame, { width: canvas.width, height: canvas.height, redraw: draw });
    const box = live.box || boxAt(sec, S.frame);
    // A full-frame subject mask has no box to edit.
    if (box && (sec.framing === 'crop' || !['subject', 'none'].includes(sec.mask))) drawBox(box, unit, sec.framing === 'crop');
    if (live.trace) {
      ctx.beginPath();
      live.trace.forEach(([x, y]) => ctx.lineTo(x, y));
      ctx.closePath();
      ctx.fillStyle = 'rgba(251,191,36,0.2)';
      ctx.fill();
      ctx.strokeStyle = '#fbbf24';
      ctx.lineWidth = 2 * unit;
      ctx.stroke();
    }
  }
}

export function hud() {
  const sec = active();
  let hint = '';
  if (live.trace) hint = 'Enter to finish, Esc to cancel';
  else if (!sec) hint = 'No section selected';
  else if (!inside(sec, S.frame)) hint = `Outside ${sec.name}`;
  else if (showsOutput()) hint = 'Output preview';
  else if (S.tab === 'subject') hint = 'Click: keep. Right-click: exclude. Drag: box. Click a dot to remove it.';
  else if (S.tab === 'look' && (sec.framing === 'crop' || !['subject', 'none'].includes(sec.mask))) {
    if (isStill()) hint = 'Drag the box to change the framing';
    else hint = trackOf(sec) ? 'Drag the box to nudge the framing here' : 'Drag the box to set a keyframe here';
  }
  $('hudHint').hidden = !hint;
  $('hudHint').textContent = hint;
  const path = sec && pathOf(sec);
  $('hudSize').hidden = !(path && path.size);
  if (path && path.size) $('hudSize').textContent = `Export ${path.size[0]} × ${path.size[1]}`;
}

export { video, canvas, lastFrame };
