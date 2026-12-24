// The timeline: scrubbing, trimming, zooming, and markers for keys, marks, problems and cuts.

import { $, S, active, clamp, keyField, lastFrame, pendingFrames, problems } from './model.js';

const wrap = $('timelineWrap');
const canvas = $('timeline');
const ctx = canvas.getContext('2d');
const COLOURS = ['#6366f1', '#10b981', '#f59e0b', '#ec4899', '#06b6d4', '#8b5cf6'];
let view = [0, 1]; // first and last visible frame
let drag = null;
let on = {};

const toX = (frame) => ((frame - view[0]) / (view[1] - view[0])) * wrap.clientWidth;
const toFrame = (x) => view[0] + (x / wrap.clientWidth) * (view[1] - view[0]);

export function resetView() {
  view = [0, Math.max(1, S.project.frames)];
}

export function drawTimeline() {
  if (!S.project) return;
  const ratio = window.devicePixelRatio || 1;
  const [w, h] = [wrap.clientWidth, wrap.clientHeight];
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
  }
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, w, h);

  S.sections.forEach((sec, i) => {
    const [x1, x2] = [toX(sec.first), toX(sec.first + sec.count)];
    if (x2 < 0 || x1 > w) return;
    const chosen = sec.id === S.activeId;
    ctx.fillStyle = COLOURS[i % COLOURS.length];
    ctx.globalAlpha = chosen ? 0.38 : 0.16;
    ctx.fillRect(x1, 6, Math.max(2, x2 - x1), h - 12);
    ctx.globalAlpha = 1;
    if (chosen) {
      ctx.fillStyle = '#fff';
      ctx.fillRect(x1, 4, 3, h - 8);
      ctx.fillRect(x2 - 3, 4, 3, h - 8);
    }
    ctx.save();
    ctx.beginPath();
    ctx.rect(x1, 0, x2 - x1, h);
    ctx.clip();
    ctx.fillStyle = chosen ? '#f1f5f9' : '#94a3b8';
    ctx.font = '11px system-ui';
    ctx.fillText(sec.name, Math.max(x1, 0) + 8, 19);
    ctx.restore();
  });

  const sec = active();
  if (sec) {
    ctx.fillStyle = '#ef4444';
    for (const p of problems(sec)) ctx.fillRect(toX(p.start), h - 10, Math.max(3, toX(p.end + 1) - toX(p.start)), 4);
    ctx.fillStyle = '#fbbf24';
    for (const [frame] of sec[keyField(sec)]) {
      const x = toX(frame + 0.5);
      ctx.beginPath();
      ctx.moveTo(x, h / 2 - 1);
      ctx.lineTo(x + 5, h / 2 + 4);
      ctx.lineTo(x, h / 2 + 9);
      ctx.lineTo(x - 5, h / 2 + 4);
      ctx.fill();
    }
    const pending = new Set(pendingFrames(sec));
    for (const frame of Object.keys(sec.marks).map(Number)) {
      ctx.beginPath();
      ctx.arc(toX(frame + 0.5), h - 16, 3.5, 0, Math.PI * 2);
      ctx.fillStyle = pending.has(frame) ? '#fbbf24' : '#10b981';
      ctx.fill();
    }
  }
  if (S.cuts) {
    ctx.fillStyle = '#22d3ee';
    for (const cut of S.cuts) {
      ctx.fillRect(toX(cut) - 1, 0, 2, h);
      ctx.fillRect(toX(cut) - 5, 0, 10, 6);
    }
  }
  ctx.fillStyle = '#f8fafc';
  ctx.fillRect(toX(S.frame + 0.5) - 1, 0, 2, h);
}

// The section at a frame, preferring the selected one where they overlap.
export function sectionAt(frame) {
  const under = S.sections.filter((s) => frame >= s.first && frame < s.first + s.count);
  return under.find((s) => s.id === S.activeId) || under[0] || null;
}

function hit(x) {
  if (S.cuts) {
    const cut = S.cuts.findIndex((c) => Math.abs(toX(c) - x) < 6);
    if (cut >= 0) return { kind: 'cut', index: cut };
  }
  const sec = active();
  if (sec) {
    if (Math.abs(toX(sec.first) - x) < 6) return { kind: 'in' };
    if (Math.abs(toX(sec.first + sec.count) - x) < 6) return { kind: 'out' };
  }
  return { kind: 'scrub' };
}

function move(x) {
  const frame = clamp(Math.floor(toFrame(x)), 0, S.project.frames - 1);
  const edge = clamp(Math.round(toFrame(x)), 0, S.project.frames);
  const sec = active();
  if (drag.kind === 'cut') {
    S.cuts[drag.index] = clamp(edge, 1, S.project.frames - 1);
    on.seek(S.cuts[drag.index]);
  } else if (drag.kind === 'in') {
    const end = sec.first + sec.count;
    sec.first = clamp(edge, 0, end - 1);
    sec.count = end - sec.first;
    on.seek(sec.first);
  } else if (drag.kind === 'out') {
    sec.count = Math.max(1, edge - sec.first);
    on.seek(lastFrame(sec));
  } else on.seek(frame);
  drawTimeline();
}

export function setupTimeline(handlers) {
  on = handlers;
  wrap.addEventListener('pointerdown', (e) => {
    if (!S.project || e.button) return;
    wrap.setPointerCapture(e.pointerId);
    drag = hit(e.offsetX);
    if (drag.kind === 'scrub') {
      const under = sectionAt(toFrame(e.offsetX));
      if (under && under.id !== S.activeId) on.select(under.id);
      move(e.offsetX);
    }
  });
  wrap.addEventListener('pointermove', (e) => {
    if (!S.project) return;
    if (drag) {
      drag.moved = true;
      move(e.offsetX);
    } else wrap.style.cursor = hit(e.offsetX).kind === 'scrub' ? 'pointer' : 'ew-resize';
  });
  wrap.addEventListener('pointerup', () => {
    if (drag && drag.moved && (drag.kind === 'in' || drag.kind === 'out')) on.trimmed();
    if (drag && drag.kind === 'cut') {
      S.cuts.sort((a, b) => a - b);
      on.cutsChanged();
    }
    drag = null;
  });
  wrap.addEventListener('contextmenu', (e) => {
    if (!S.project) return;
    e.preventDefault();
    const under = sectionAt(toFrame(e.offsetX));
    if (under) on.menu(e, under);
  });
  wrap.addEventListener('dblclick', (e) => {
    const target = hit(e.offsetX);
    if (target.kind !== 'cut') return;
    S.cuts.splice(target.index, 1);
    on.cutsChanged();
    drawTimeline();
  });
  wrap.addEventListener('wheel', (e) => {
    if (!S.project) return;
    e.preventDefault();
    const total = S.project.frames;
    const span = view[1] - view[0];
    const delta = e.deltaY || e.deltaX;
    if (e.shiftKey) {
      const start = clamp(view[0] + (delta / 500) * span, 0, total - span);
      view = [start, start + span];
    } else {
      const next = clamp(span * 1.0015 ** delta, Math.min(20, total), total);
      const anchor = toFrame(e.offsetX);
      const start = clamp(anchor - ((anchor - view[0]) / span) * next, 0, total - next);
      view = [start, start + next];
    }
    drawTimeline();
  }, { passive: false });
}
