// Nonogram solver: exact line propagation, probing, and depth-first search.
//
// Each puzzle is solved by repeatedly settling every row and column exactly
// (a dynamic program over the clue's block placements decides which cells
// every placement agrees on). When line propagation stalls, probing tries
// each unknown cell both ways: a value whose propagation contradicts is
// ruled out, and cells both trials agree on are settled. Whatever probing
// leaves open is finished by depth-first search branching on a cell of a
// most-constrained line. All limits count line solves, never the clock, so
// two runs on the same input write the same bytes.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

let work = 0;
let workCap = Infinity;

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const head = lines[0].trim().split(/\s+/).map(Number);
  const width = head[0];
  const height = head[1];
  const clueOf = (line) => {
    const t = line.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clueOf(lines[1 + y] ?? '0'));
  for (let x = 0; x < width; x++) cols.push(clueOf(lines[1 + height + x] ?? '0'));
  return { width, height, rows, cols };
}

// Scratch buffers for the line program, sized once per puzzle.
function makeScratch(puzzle) {
  const L = Math.max(puzzle.width, puzzle.height);
  let K = 0;
  for (const c of puzzle.rows) K = Math.max(K, c.length);
  for (const c of puzzle.cols) K = Math.max(K, c.length);
  return {
    L,
    K,
    emptyPref: new Int32Array(L + 1),
    filledPref: new Int32Array(L + 1),
    fwd: new Uint8Array((K + 1) * (L + 1)),
    bwd: new Uint8Array((K + 1) * (L + 2)),
    diff: new Int32Array(L + 1),
    canEmpty: new Uint8Array(L),
    line: new Int8Array(L),
    out: new Int8Array(L),
    fwdN: new Float64Array((K + 1) * (L + 1)),
    bwdN: new Float64Array((K + 1) * (L + 2)),
    postW: new Float64Array(L),
    blockW: new Float64Array((K + 1) * (L + 1)),
  };
}

// Settle one line exactly. `cells` holds the current values; on success the
// cells every consistent placement agrees on are written to `out` and true
// is returned. False means no placement fits.
function solveLine(cells, L, clue, out, sc) {
  const k = clue.length;
  const ep = sc.emptyPref;
  const fp = sc.filledPref;
  ep[0] = 0;
  fp[0] = 0;
  for (let i = 0; i < L; i++) {
    ep[i + 1] = ep[i] + (cells[i] === EMPTY ? 1 : 0);
    fp[i + 1] = fp[i] + (cells[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => ep[b] - ep[a] === 0;
  const noFilled = (a, b) => fp[b] - fp[a] === 0;
  const W1 = L + 1;
  const fwd = sc.fwd;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    fwd[base] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && cells[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && cells[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  const bwd = sc.bwd;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    bwd[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = cells[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && cells[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  const canEmpty = sc.canEmpty;
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (cells[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  const diff = sc.diff;
  diff.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && cells[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && cells[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      diff[s]++;
      diff[e]--;
    }
  }
  let cover = 0;
  for (let c = 0; c < L; c++) {
    cover += diff[c];
    const canFill = cover > 0;
    const canBlank = canEmpty[c] === 1;
    if (!canFill && !canBlank) return false;
    out[c] = canFill && canBlank ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return true;
}

// Count placements of one line (capped) and, per cell, how many of them fill
// it. Used only to pick a branching cell and value order.
function lineMarginals(cells, L, clue, sc) {
  const k = clue.length;
  const ep = sc.emptyPref;
  const fp = sc.filledPref;
  ep[0] = 0;
  fp[0] = 0;
  for (let i = 0; i < L; i++) {
    ep[i + 1] = ep[i] + (cells[i] === EMPTY ? 1 : 0);
    fp[i + 1] = fp[i] + (cells[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => ep[b] - ep[a] === 0;
  const noFilled = (a, b) => fp[b] - fp[a] === 0;
  const CAP = 1e12;
  const W1 = L + 1;
  const W2 = L + 2;
  const f = sc.fwdN;
  const b = sc.bwdN;
  for (let i = 0; i <= L; i++) f[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    f[base] = 0;
    for (let i = 1; i <= L; i++) {
      let n = cells[i - 1] !== FILLED ? f[base + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) n += f[s];
        else if (s >= 1 && cells[s - 1] !== FILLED) n += f[prev + s - 1];
      }
      f[base + i] = n > CAP ? CAP : n;
    }
  }
  const total = f[k * W1 + L];
  if (total === 0) return null;
  for (let i = 0; i <= L; i++) b[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    b[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let n = cells[i] !== FILLED ? b[base + i + 1] : 0;
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) n += b[k * W2 + e];
        else if (e < L && cells[e] !== FILLED) n += b[next + e + 1];
      }
      b[base + i] = n > CAP ? CAP : n;
    }
  }
  const fillCount = new Float64Array(L);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? f[s] : s >= 1 && cells[s - 1] !== FILLED ? f[j * W1 + s - 1] : 0;
      if (left === 0) continue;
      const e = s + len;
      const right = j === k - 1 ? b[k * W2 + e] : e < L && cells[e] !== FILLED ? b[(j + 1) * W2 + e + 1] : 0;
      if (right === 0) continue;
      let w = left * right;
      if (w > CAP) w = CAP;
      for (let c = s; c < e; c++) fillCount[c] += w;
    }
  }
  return { total, fillCount };
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

function verify(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  const clueMatches = (cells, clue) => {
    let j = 0;
    let run = 0;
    for (let i = 0; i < cells.length; i++) {
      if (cells[i] === FILLED) run++;
      else if (run > 0) {
        if (clue[j++] !== run) return false;
        run = 0;
      }
    }
    if (run > 0 && clue[j++] !== run) return false;
    return j === clue.length;
  };
  const row = new Int8Array(W);
  const col = new Int8Array(H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) row[x] = grid[y * W + x];
    if (!clueMatches(row, puzzle.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!clueMatches(col, puzzle.cols[x])) return false;
  }
  return true;
}

// Propagate line deductions to a fixed point, starting from the dirty lines
// given (all of them when the arrays are null). Returns 'solved', 'stuck',
// or 'contradiction'. Stops early with 'stuck' once the work cap is hit.
function propagate(puzzle, grid, sc, dirtyRows, dirtyCols) {
  const { width: W, height: H } = puzzle;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const line = sc.line;
  const out = sc.out;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        line[x] = grid[y * W + x];
        if (line[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > workCap) return 'stuck';
      if (!solveLine(line, W, puzzle.rows[y], out, sc)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (out[x] !== line[x]) {
          grid[y * W + x] = out[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        line[y] = grid[y * W + x];
        if (line[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > workCap) return 'stuck';
      if (!solveLine(line, H, puzzle.cols[x], out, sc)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (out[y] !== line[y]) {
          grid[y * W + x] = out[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  if (countUnknown(grid) > 0) return 'stuck';
  return verify(puzzle, grid) ? 'solved' : 'contradiction';
}

function trial(puzzle, grid, sc, cell, value) {
  const g = grid.slice();
  g[cell] = value;
  const dr = new Uint8Array(puzzle.height);
  const dc = new Uint8Array(puzzle.width);
  dr[(cell / puzzle.width) | 0] = 1;
  dc[cell % puzzle.width] = 1;
  const status = propagate(puzzle, g, sc, dr, dc);
  return { grid: g, status };
}

// Probing: try each unknown cell both ways under propagation. A value that
// contradicts is ruled out; cells both trials settle the same way are set.
// Passes repeat until a full pass moves nothing or the work cap is hit.
function probe(puzzle, grid, sc) {
  const { width: W, height: H } = puzzle;
  let status = propagate(puzzle, grid, sc, null, null);
  if (status !== 'stuck') return status;
  for (let moved = true; moved; ) {
    moved = false;
    const rowU = new Int32Array(H);
    const colU = new Int32Array(W);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          rowU[y]++;
          colU[x]++;
        }
      }
    }
    const order = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) order.push(i);
    order.sort((a, b) => {
      const sa = rowU[(a / W) | 0] + colU[a % W];
      const sb = rowU[(b / W) | 0] + colU[b % W];
      return sa - sb || a - b;
    });
    for (const cell of order) {
      if (grid[cell] !== UNKNOWN) continue;
      if (work > workCap) return 'stuck';
      const a = trial(puzzle, grid, sc, cell, FILLED);
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      const b = trial(puzzle, grid, sc, cell, EMPTY);
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          status = propagate(puzzle, grid, sc, null, null);
          if (status !== 'stuck') return status;
        }
      }
      if (changed) moved = true;
    }
  }
  return countUnknown(grid) === 0 ? (verify(puzzle, grid) ? 'solved' : 'contradiction') : 'stuck';
}

// Pick a branching cell: among the most constrained lines, the unknown cell
// whose placement marginal is closest to even, and the likelier value first.
function branchChoice(puzzle, grid, sc) {
  const { width: W, height: H } = puzzle;
  const rowU = new Int32Array(H);
  const colU = new Int32Array(W);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        rowU[y]++;
        colU[x]++;
      }
    }
  }
  let bestCell = -1;
  let bestScore = Infinity;
  let bestFirst = FILLED;
  const considerLine = (cells, L, clue, indexOf) => {
    const m = lineMarginals(cells, L, clue, sc);
    if (!m || m.total <= 1) return;
    const logTotal = Math.log(m.total);
    for (let c = 0; c < L; c++) {
      if (cells[c] !== UNKNOWN) continue;
      const p = m.fillCount[c] / m.total;
      if (p <= 0 || p >= 1) continue;
      const score = logTotal + Math.abs(p - 0.5);
      if (score < bestScore) {
        bestScore = score;
        bestCell = indexOf(c);
        bestFirst = p >= 0.5 ? FILLED : EMPTY;
      }
    }
  };
  let minRowU = Infinity;
  let minColU = Infinity;
  for (let y = 0; y < H; y++) if (rowU[y] > 0) minRowU = Math.min(minRowU, rowU[y]);
  for (let x = 0; x < W; x++) if (colU[x] > 0) minColU = Math.min(minColU, colU[x]);
  const line = sc.line;
  for (let y = 0; y < H; y++) {
    if (rowU[y] === 0 || rowU[y] > minRowU + 4) continue;
    for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
    considerLine(line, W, puzzle.rows[y], (c) => y * W + c);
  }
  for (let x = 0; x < W; x++) {
    if (colU[x] === 0 || colU[x] > minColU + 4) continue;
    for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
    considerLine(line, H, puzzle.cols[x], (c) => c * W + x);
  }
  if (bestCell >= 0) return { cell: bestCell, first: bestFirst };
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { cell: i, first: FILLED };
  return null;
}

// Depth-first search. Probing runs at a node while the open region is small
// enough for it to pay; larger regions branch directly.
function search(puzzle, grid, sc, depth) {
  if (work > workCap) return null;
  const status = propagate(puzzle, grid, sc, null, null);
  if (status === 'solved') return grid;
  if (status === 'contradiction') return null;
  const open = countUnknown(grid);
  if (open <= 900) {
    const ps = probe(puzzle, grid, sc);
    if (ps === 'solved') return grid;
    if (ps === 'contradiction') return null;
    if (work > workCap) return null;
  }
  const choice = branchChoice(puzzle, grid, sc);
  if (!choice) return verify(puzzle, grid) ? grid : null;
  const second = choice.first === FILLED ? EMPTY : FILLED;
  for (const value of [choice.first, second]) {
    const g = grid.slice();
    g[choice.cell] = value;
    const found = search(puzzle, g, sc, depth + 1);
    if (found) return found;
    if (work > workCap) return null;
  }
  return null;
}

// Weighted line posterior: given per-cell prior weights from the crossing
// lines, the probability each cell is filled over all placements of this
// line's clue, placements weighed by the product of their cells' weights.
function linePosterior(rawWeights, L, clue, out, sc) {
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  const f = sc.fwdN;
  const b = sc.bwdN;
  // Keep soft weights away from 0 and 1 so placement weights cannot
  // underflow to zero; hard 0/1 weights (settled cells) stay exact.
  const weights = sc.postW;
  for (let i = 0; i < L; i++) {
    const w = rawWeights[i];
    weights[i] = w === 0 || w === 1 ? w : Math.min(1 - 1e-4, Math.max(1e-4, w));
  }
  const bw = sc.blockW;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      let w = 1;
      for (let i = s; i < s + len; i++) w *= weights[i];
      bw[j * W1 + s] = w;
    }
  }
  f[0] = 1;
  for (let i = 1; i <= L; i++) f[i] = f[i - 1] * (1 - weights[i - 1]);
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    f[j * W1] = 0;
    for (let i = 1; i <= L; i++) {
      let n = f[j * W1 + i - 1] * (1 - weights[i - 1]);
      const s = i - len;
      if (s >= 0) {
        const blockW = bw[(j - 1) * W1 + s];
        if (j === 1) n += f[s] * blockW;
        else if (s >= 1) n += f[(j - 1) * W1 + s - 1] * (1 - weights[s - 1]) * blockW;
      }
      f[j * W1 + i] = n;
    }
  }
  const total = f[k * W1 + L];
  if (total === 0) return false;
  b[k * W2 + L] = 1;
  for (let i = L - 1; i >= 0; i--) b[k * W2 + i] = b[k * W2 + i + 1] * (1 - weights[i]);
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    b[j * W2 + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let n = b[j * W2 + i + 1] * (1 - weights[i]);
      const e = i + len;
      if (e <= L) {
        const blockW = bw[j * W1 + i];
        if (j === k - 1) n += b[k * W2 + e] * blockW;
        else if (e < L) n += b[(j + 1) * W2 + e + 1] * (1 - weights[e]) * blockW;
      }
      b[j * W2 + i] = n;
    }
  }
  out.fill(0, 0, L);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      const blockW = bw[j * W1 + s];
      const left = j === 0 ? f[s] : s >= 1 ? f[j * W1 + s - 1] * (1 - weights[s - 1]) : 0;
      if (left === 0) continue;
      const e = s + len;
      const right = j === k - 1 ? b[k * W2 + e] : e < L ? b[(j + 1) * W2 + e + 1] * (1 - weights[e]) : 0;
      if (right === 0) continue;
      const w = left * blockW * right;
      for (let c = s; c < e; c++) out[c] += w;
    }
  }
  for (let i = 0; i < L; i++) out[i] /= total;
  return true;
}

// Belief propagation over the row/column factors. `state` carries the two
// message arrays between calls so later rounds warm-start. Returns the
// per-cell beliefs, or null when a line has no weighted placement left.
function runBP(puzzle, grid, sc, state) {
  const { width: W, height: H } = puzzle;
  const { rowMsg, colMsg } = state;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === FILLED) {
      rowMsg[i] = 1;
      colMsg[i] = 1;
    } else if (grid[i] === EMPTY) {
      rowMsg[i] = 0;
      colMsg[i] = 0;
    } else {
      // A message left at 0 or 1 by a deeper branch must not harden a cell
      // this grid leaves open.
      rowMsg[i] = Math.min(1 - 1e-6, Math.max(1e-6, rowMsg[i]));
      colMsg[i] = Math.min(1 - 1e-6, Math.max(1e-6, colMsg[i]));
    }
  }
  const wbuf = new Float64Array(Math.max(W, H));
  const post = new Float64Array(Math.max(W, H));
  const DAMP = 0.6;
  for (let iter = 0; iter < 220; iter++) {
    let maxDelta = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) wbuf[x] = colMsg[y * W + x];
      work += 2;
      if (!linePosterior(wbuf, W, puzzle.rows[y], post, sc)) return null;
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        if (grid[i] !== UNKNOWN) continue;
        const q = Math.min(1 - 1e-9, Math.max(1e-9, colMsg[i]));
        const pp = Math.min(1 - 1e-9, Math.max(1e-9, post[x]));
        const odds = pp / (1 - pp) / (q / (1 - q));
        const msg = odds / (1 + odds);
        const nm = Math.min(1 - 1e-6, Math.max(1e-6, rowMsg[i] + DAMP * (msg - rowMsg[i])));
        maxDelta = Math.max(maxDelta, Math.abs(nm - rowMsg[i]));
        rowMsg[i] = nm;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) wbuf[y] = rowMsg[y * W + x];
      work += 2;
      if (!linePosterior(wbuf, H, puzzle.cols[x], post, sc)) return null;
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        if (grid[i] !== UNKNOWN) continue;
        const q = Math.min(1 - 1e-9, Math.max(1e-9, rowMsg[i]));
        const pp = Math.min(1 - 1e-9, Math.max(1e-9, post[y]));
        const odds = pp / (1 - pp) / (q / (1 - q));
        const msg = odds / (1 + odds);
        const nm = Math.min(1 - 1e-6, Math.max(1e-6, colMsg[i] + DAMP * (msg - colMsg[i])));
        maxDelta = Math.max(maxDelta, Math.abs(nm - colMsg[i]));
        colMsg[i] = nm;
      }
    }
    if (maxDelta < 3e-3 || work > workCap) break;
  }
  const beliefs = new Float64Array(grid.length);
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === FILLED) beliefs[i] = 1;
    else if (grid[i] === EMPTY) beliefs[i] = 0;
    else {
      const r = Math.min(1 - 1e-9, Math.max(1e-9, rowMsg[i]));
      const c = Math.min(1 - 1e-9, Math.max(1e-9, colMsg[i]));
      const odds = (r / (1 - r)) * (c / (1 - c));
      beliefs[i] = odds / (1 + odds);
    }
  }
  return beliefs;
}

// BP-guided decimation: fix every cell the beliefs are sure of, propagate
// exactly, and repeat. When a batch leads to a contradiction deeper down,
// branch on the single most confident cell instead.
function bpSolve(puzzle, grid, sc, state) {
  if (work > workCap) return null;
  const status = propagate(puzzle, grid, sc, null, null);
  if (status === 'solved') return grid;
  if (status === 'contradiction') return null;
  if (countUnknown(grid) <= 400) {
    const ps = probe(puzzle, grid, sc);
    if (ps === 'solved') return grid;
    if (ps === 'contradiction') return null;
    if (work > workCap) return null;
  }
  const beliefs = runBP(puzzle, grid, sc, state);
  if (!beliefs) return null;
  const rounded = grid.slice();
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) rounded[i] = beliefs[i] >= 0.5 ? FILLED : EMPTY;
  }
  if (verify(puzzle, rounded)) return rounded;
  let sharp = 0;
  const batched = grid.slice();
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    if (beliefs[i] >= 0.99) {
      batched[i] = FILLED;
      sharp++;
    } else if (beliefs[i] <= 0.01) {
      batched[i] = EMPTY;
      sharp++;
    }
  }
  if (sharp > 0) {
    const found = bpSolve(puzzle, batched, sc, state);
    if (found) return found;
    if (work > workCap) return null;
  }
  let cell = -1;
  let confidence = -1;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const conf = Math.abs(beliefs[i] - 0.5);
    if (conf > confidence) {
      confidence = conf;
      cell = i;
    }
  }
  if (cell < 0) return null;
  const first = beliefs[cell] >= 0.5 ? FILLED : EMPTY;
  const second = first === FILLED ? EMPTY : FILLED;
  for (const value of [first, second]) {
    const g = grid.slice();
    g[cell] = value;
    const found = bpSolve(puzzle, g, sc, state);
    if (found) return found;
    if (work > workCap) return null;
  }
  return null;
}

function solvePuzzle(puzzle, cap) {
  const sc = makeScratch(puzzle);
  const grid = new Int8Array(puzzle.width * puzzle.height);
  workCap = cap;
  const area = puzzle.width * puzzle.height;
  if (area > 2600) {
    const state = {
      rowMsg: new Float64Array(area).fill(0.5),
      colMsg: new Float64Array(area).fill(0.5),
    };
    const found = bpSolve(puzzle, grid.slice(), sc, state);
    if (found) return { grid: found, solved: true };
    if (work > workCap) return { grid, solved: false };
  }
  const status = probe(puzzle, grid, sc);
  if (status === 'solved') return { grid, solved: true };
  if (status === 'contradiction') return { grid, solved: false };
  const found = search(puzzle, grid.slice(), sc, 0);
  if (found) return { grid: found, solved: true };
  if (area <= 2600 && work <= workCap) {
    const state = {
      rowMsg: new Float64Array(area).fill(0.5),
      colMsg: new Float64Array(area).fill(0.5),
    };
    const bpFound = bpSolve(puzzle, grid.slice(), sc, state);
    if (bpFound) return { grid: bpFound, solved: true };
  }
  return { grid, solved: false };
}

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(INPUT_DIR).sort();
const puzzles = ids.map((id) => ({
  id,
  puzzle: parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8')),
}));

// Work is budgeted in line solves across the whole set. A first pass gives
// every puzzle a slice sized to its area; a second pass spends what is left
// on the puzzles still open, smallest first.
const TOTAL_WORK = 560000;
const results = new Map();
work = 0;
for (const { id, puzzle } of puzzles) {
  const area = puzzle.width * puzzle.height;
  const slice = area <= 700 ? 10000 : area <= 2600 ? 70000 : 190000;
  const cap = Math.min(work + slice, TOTAL_WORK);
  const r = solvePuzzle(puzzle, cap);
  results.set(id, r);
}
const open = puzzles
  .filter(({ id }) => !results.get(id).solved)
  .sort((a, b) => a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height);
for (const { id, puzzle } of open) {
  if (work >= TOTAL_WORK) break;
  const r = solvePuzzle(puzzle, Math.min(work + 200000, TOTAL_WORK));
  if (r.solved) results.set(id, r);
}

for (const { id, puzzle } of puzzles) {
  const { grid } = results.get(id);
  const rows = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), rows.join('\n') + '\n');
}
