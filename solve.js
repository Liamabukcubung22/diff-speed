// Fast drop-in for makefun-diff 1.0.0.
//
// Same answers as makefun-diff 1.0.0 on every input, computed faster:
//   - each text is cut into lines with one native split (after every "\n";
//     a last line with no "\n" is a line too, and "\r" is just part of a
//     line) and every distinct line is interned to a small integer id, so
//     line equality is one integer compare instead of a string compare. A
//     line with no newline gets its own id space, so it never collides
//     with the same words followed by a newline;
//   - the common prefix, then the common suffix of what is left, are kept
//     without searching;
//   - between them, Myers's greedy search runs on the integer ids. The
//     search keeps the reference's own choices: on a diagonal the move
//     reaching further into the old text wins, a deletion wins a tie, a
//     move past either text's end is no candidate, no edge diagonal is
//     pruned, and every run of equal lines is followed as far as it goes;
//     the first path to reach both ends, in increasing d then k, is the
//     script, exactly as the reference picks it. It runs banded: the
//     winning path's diagonal stays near the interval from 0 to the final
//     diagonal (on the practice set it never strays more than 34 lines
//     from it), so the search only visits diagonals within 512 of that
//     interval, keeping for every depth the furthest old-text position
//     reached on each diagonal in one flat typed-array trace, and the
//     winning path is recovered by walking that trace back down. The id
//     arrays carry a distinct sentinel past each end, so the snake loop
//     needs no bounds checks. If the recovered path ever comes within 48
//     of the band's edge, the search is redone without the band, so a
//     path the band could have clipped is never trusted;
//   - the patch is then written in the reference's own format: one header
//     line, hunks of up to 3 kept lines of context around each change run,
//     runs at most 6 kept lines apart sharing a hunk, deletions before
//     insertions inside a run, and a "%" line after a line that ends its
//     text with no newline.
//
// Dependency-free ES module: run(input) takes { old, new } and returns the
// patch as one string.

const CONTEXT = 3;

// Run kinds, in the order the patch lists them inside a change run.
const KEEP = 0;
const DELETE = 1;
const INSERT = 2;

// How far past the interval from 0 to the final diagonal the banded
// search looks, and how close to the band's edge a recovered path may
// come before the search is redone without the band.
const BAND = 512;
const EDGE_MARGIN = 48;

/**
 * Cut `text` into lines (the parts of one native split) and intern each
 * line; appends the line contents (without their "\n") to `parts`, and
 * returns { ids, bare }: the ids, and whether the last line has no newline.
 * Newline lines intern in `table`, a bare last line in `bareTable`, so the
 * two never share an id however alike they read.
 */
function tokenize(text, table, bareTable, parts) {
  const split = text.split('\n');
  let count = split.length;
  let bare = false;
  if (split[count - 1] === '') count--;
  else bare = true;
  const ids = new Int32Array(count);
  const last = count - 1;
  for (let i = 0; i < count; i++) {
    const part = split[i];
    if (i === last && bare) {
      let id = bareTable.get(part);
      if (id === undefined) {
        id = table.size + bareTable.size;
        bareTable.set(part, id);
      }
      ids[i] = id;
    } else {
      let id = table.get(part);
      if (id === undefined) {
        id = table.size + bareTable.size;
        table.set(part, id);
      }
      ids[i] = id;
    }
    parts.push(part);
  }
  return { ids, bare };
}

/** The middle ids with an end sentinel each, so a snake stops by mismatch alone. */
function padded(a, b, offA, offB, N, M, s1, s2) {
  const A = new Int32Array(N + 1);
  A.set(a.subarray(offA, offA + N));
  A[N] = s1;
  const B = new Int32Array(M + 1);
  B.set(b.subarray(offB, offB + M));
  B[M] = s2;
  return [A, B];
}

/**
 * The edit runs of the middle slices, by the reference's greedy Myers
 * with no band: every diagonal, the full trace. The banded search falls
 * back to this when its path comes too close to the band's edge.
 */
function middleRunsFull(A, B, N, M) {
  if (N === 0) return M === 0 ? [] : [[INSERT, M]];
  if (M === 0) return [[DELETE, N]];
  const narrow = N < 65535;
  const SENT = narrow ? 0xffff : -1;
  let cap = 4096;
  let trace = narrow
    ? new Uint16Array((cap + 1) * (cap + 1))
    : new Int32Array((cap + 1) * (cap + 1));
  trace.fill(SENT);
  let x = 0;
  let y = 0;
  while (A[x] === B[y]) {
    x++;
    y++;
  }
  trace[0] = x;
  if (x === N && y === M) return [];
  let D = -1;
  let kFin = 0;
  outer: for (let d = 1; d <= N + M; d++) {
    if (d > cap) {
      const next = cap * 2;
      const grown = narrow
        ? new Uint16Array((next + 1) * (next + 1))
        : new Int32Array((next + 1) * (next + 1));
      grown.fill(SENT);
      for (let dd = 0; dd <= cap; dd++) {
        grown.set(trace.subarray(dd * dd, dd * dd + 2 * dd + 1), dd * dd);
      }
      trace = grown;
      cap = next;
    }
    const base = d * d;
    const pbase = (d - 1) * (d - 1);
    {
      const up = trace[pbase];
      if (up !== SENT && up + d - 1 < M) {
        let nx = up;
        let ny = nx + d;
        while (A[nx] === B[ny]) {
          nx++;
          ny++;
        }
        trace[base] = nx;
        if (nx === N && ny === M) {
          D = d;
          kFin = -d;
          break outer;
        }
      }
    }
    let downIdx = pbase;
    let upIdx = pbase + 2;
    let at = base + 2;
    for (let k = -d + 2; k <= d - 2; k += 2) {
      const down = trace[downIdx];
      const up = trace[upIdx];
      const canDel = down !== SENT && down < N;
      const canIns = up !== SENT && up - 1 - k < M;
      let nx;
      if (canDel && (!canIns || down >= up - 1)) nx = down + 1;
      else if (canIns) nx = up;
      else {
        downIdx += 2;
        upIdx += 2;
        at += 2;
        continue;
      }
      let ny = nx - k;
      while (A[nx] === B[ny]) {
        nx++;
        ny++;
      }
      trace[at] = nx;
      if (nx === N && ny === M) {
        D = d;
        kFin = k;
        break outer;
      }
      downIdx += 2;
      upIdx += 2;
      at += 2;
    }
    {
      const down = trace[pbase + 2 * d - 2];
      if (down !== SENT && down < N) {
        let nx = down + 1;
        let ny = nx - d;
        while (A[nx] === B[ny]) {
          nx++;
          ny++;
        }
        trace[base + 2 * d] = nx;
        if (nx === N && ny === M) {
          D = d;
          kFin = d;
          break outer;
        }
      }
    }
  }
  if (D < 0) throw new Error('makefun-diff: the search ended without reaching both ends');
  // Walk the winning path back down: at each depth the same choice the
  // search made, recomputed from the same trace row, gives the move and
  // the snake that followed it.
  const rev = [];
  x = N;
  y = M;
  let k = kFin;
  for (let d = D; d >= 1; d--) {
    const pbase = (d - 1) * (d - 1);
    const down = k > -d ? trace[pbase + k + d - 2] : SENT;
    const up = k < d ? trace[pbase + k + d] : SENT;
    const canDel = down !== SENT && down < N;
    const canIns = up !== SENT && up - 1 - k < M;
    if (canDel && (!canIns || down >= up - 1)) {
      const x0 = down + 1;
      if (x > x0) rev.push([KEEP, x - x0]);
      rev.push([DELETE, 1]);
      k = k - 1;
      x = down;
      y = x - k;
    } else {
      const x0 = up;
      if (x > x0) rev.push([KEEP, x - x0]);
      rev.push([INSERT, 1]);
      k = k + 1;
      x = up;
      y = x - k;
    }
  }
  if (x > 0) rev.push([KEEP, x]);
  const runs = [];
  for (let i = rev.length - 1; i >= 0; i--) {
    const r = rev[i];
    const last = runs[runs.length - 1];
    if (last !== undefined && last[0] === r[0]) last[1] += r[1];
    else runs.push([r[0], r[1]]);
  }
  return runs;
}

/**
 * The edit runs of the middle slices, by the same greedy Myers run
 * inside a band of diagonals: [-W, W] where W is the final diagonal's
 * size plus BAND. Each trace row is stored with a guard slot on each
 * side, so a predecessor past the band reads as unreached without a
 * bounds check. Returns { runs, nearEdge }: nearEdge when the recovered
 * path came within EDGE_MARGIN of the band's edge.
 */
function middleRunsBanded(A, B, N, M) {
  if (N === 0) return { runs: M === 0 ? [] : [[INSERT, M]], nearEdge: false };
  if (M === 0) return { runs: [[DELETE, N]], nearEdge: false };
  const kf = N - M;
  const W = Math.abs(kf) + BAND;
  const stride = W + 3;
  const narrow = N < 65535;
  const SENT = narrow ? 0xffff : -1;
  let cap = 4096;
  let trace = narrow
    ? new Uint16Array((cap + 1) * stride)
    : new Int32Array((cap + 1) * stride);
  trace.fill(SENT);
  // A row's first diagonal: -d while the row fits in the band, then the
  // band's edge adjusted to the row's parity.
  const firstK = (d) => (d <= W ? -d : -W + ((W + d) & 1));
  let x = 0;
  let y = 0;
  while (A[x] === B[y]) {
    x++;
    y++;
  }
  trace[1] = x;
  if (x === N && y === M) return { runs: [], nearEdge: false };
  let D = -1;
  let kFin = 0;
  outer: for (let d = 1; d <= N + M; d++) {
    if (d > cap) {
      const next = cap * 2;
      const grown = narrow
        ? new Uint16Array((next + 1) * stride)
        : new Int32Array((next + 1) * stride);
      grown.fill(SENT);
      grown.set(trace.subarray(0, (cap + 1) * stride), 0);
      trace = grown;
      cap = next;
    }
    const fk = firstK(d);
    const pfk = firstK(d - 1);
    const b = d * stride;
    const pb = (d - 1) * stride;
    let downIdx = pb + 1 + ((fk - 1 - pfk) >> 1);
    let upIdx = downIdx + 1;
    let at = b + 1;
    for (let k = fk; k <= -fk; k += 2) {
      const down = trace[downIdx];
      const up = trace[upIdx];
      const canDel = down !== SENT && down < N;
      const canIns = up !== SENT && up - 1 - k < M;
      let nx;
      if (canDel && (!canIns || down >= up - 1)) nx = down + 1;
      else if (canIns) nx = up;
      else {
        downIdx++;
        upIdx++;
        at++;
        continue;
      }
      let ny = nx - k;
      while (A[nx] === B[ny]) {
        nx++;
        ny++;
      }
      trace[at] = nx;
      if (nx === N && ny === M) {
        D = d;
        kFin = k;
        break outer;
      }
      downIdx++;
      upIdx++;
      at++;
    }
  }
  if (D < 0) throw new Error('makefun-diff: the search ended without reaching both ends');
  // Walk the trace back down, watching how close the path came to the band.
  const rev = [];
  x = N;
  y = M;
  let k = kFin;
  let nearEdge = false;
  for (let d = D; d >= 1; d--) {
    if (k + W < EDGE_MARGIN || W - k < EDGE_MARGIN) nearEdge = true;
    const pb = (d - 1) * stride;
    const pfk = firstK(d - 1);
    const down = trace[pb + 1 + ((k - 1 - pfk) >> 1)];
    const up = trace[pb + 1 + ((k + 1 - pfk) >> 1)];
    const canDel = down !== SENT && down < N;
    const canIns = up !== SENT && up - 1 - k < M;
    if (canDel && (!canIns || down >= up - 1)) {
      const x0 = down + 1;
      if (x > x0) rev.push([KEEP, x - x0]);
      rev.push([DELETE, 1]);
      k = k - 1;
      x = down;
      y = x - k;
    } else {
      const x0 = up;
      if (x > x0) rev.push([KEEP, x - x0]);
      rev.push([INSERT, 1]);
      k = k + 1;
      x = up;
      y = x - k;
    }
  }
  if (x > 0) rev.push([KEEP, x]);
  const runs = [];
  for (let i = rev.length - 1; i >= 0; i--) {
    const r = rev[i];
    const last = runs[runs.length - 1];
    if (last !== undefined && last[0] === r[0]) last[1] += r[1];
    else runs.push([r[0], r[1]]);
  }
  return { runs, nearEdge };
}

/** A line as the patch writes it: its op, the line, a newline, and a "%" line when the line had none. */
function written(op, part, bare) {
  return bare ? op + part + '\n%\n' : op + part + '\n';
}

/** makefun-diff 1.0.0's answer for one case's input: its patch of { old, new }, as one string. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const table = new Map();
  const bareTable = new Map();
  const aParts = [];
  const bParts = [];
  const aTok = tokenize(input.old, table, bareTable, aParts);
  const bTok = tokenize(input.new, table, bareTable, bParts);
  const a = aTok.ids;
  const b = bTok.ids;
  const n = a.length;
  const m = b.length;
  const s1 = table.size + bareTable.size;
  const s2 = s1 + 1;

  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  while (prefix < n && prefix < m && a[prefix] === b[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && a[n - 1 - suffix] === b[m - 1 - suffix]) suffix++;
  const N = n - prefix - suffix;
  const M = m - prefix - suffix;

  const [A, B] = padded(a, b, prefix, prefix, N, M, s1, s2);
  let mid = middleRunsBanded(A, B, N, M);
  if (mid.nearEdge) mid = { runs: middleRunsFull(A, B, N, M), nearEdge: false };

  const runs = [];
  if (prefix > 0) runs.push([KEEP, prefix]);
  for (const r of mid.runs) runs.push(r);
  if (suffix > 0) runs.push([KEEP, suffix]);

  // The change runs: each a stretch of deletions and insertions between two kept lines.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (const r of runs) {
    const kind = r[0];
    const count = r[1];
    if (kind === KEEP) {
      o += count;
      p += count;
      continue;
    }
    let c = changes[changes.length - 1];
    if (c === undefined || c[0] + c[2] !== o || c[1] + c[3] !== p) {
      c = [o, p, 0, 0];
      changes.push(c);
    }
    if (kind === DELETE) {
      c[2] += count;
      o += count;
      deleted += count;
    } else {
      c[3] += count;
      p += count;
      inserted += count;
    }
  }

  // The hunks: change runs at most 2 * CONTEXT kept lines apart share one.
  const hunks = [];
  for (const c of changes) {
    const h = hunks[hunks.length - 1];
    const prev = h === undefined ? undefined : h[h.length - 1];
    if (prev !== undefined && c[0] - (prev[0] + prev[2]) <= 2 * CONTEXT) h.push(c);
    else hunks.push([c]);
  }

  const out = [`makefun-diff/1 old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first[0] - CONTEXT);
    const newStart = first[1] - (first[0] - oldStart);
    const after = Math.min(CONTEXT, n - (last[0] + last[2]));
    const oldEnd = last[0] + last[2] + after;
    const newEnd = last[1] + last[3] + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const c of h) {
      for (; at < c[0]; at++) out.push(written('=', aParts[at], aTok.bare && at === n - 1));
      for (let i = 0; i < c[2]; i++) out.push(written('-', aParts[c[0] + i], aTok.bare && c[0] + i === n - 1));
      for (let i = 0; i < c[3]; i++) out.push(written('+', bParts[c[1] + i], bTok.bare && c[1] + i === m - 1));
      at = c[0] + c[2];
    }
    for (; at < oldEnd; at++) out.push(written('=', aParts[at], aTok.bare && at === n - 1));
  }
  return out.join('');
}
