// Nonogram solver: line propagation (DP forced-cell deduction) + probing +
// deterministic backtracking search. Written from scratch for the make.fun
// bounty "Build the best nonogram solver, 2 December 2026".
//
// Design:
//  - Each line (row/column) is analysed with two DP tables: a prefix table
//    "first i blocks fit in cells [0..j)" and a suffix table "blocks i..
//    fit in cells [j..n)". From them every cell's forced value follows: a
//    cell that can be empty in no placement is filled, one that can be
//    filled in no placement is empty, and a line with no placement at all
//    is a contradiction. The tables were checked against brute-force
//    enumeration on thousands of random lines.
//  - Propagation runs over a worklist (only lines touching a changed cell
//    are re-solved) until a fixpoint.
//  - Probing (lookahead-1): when propagation stalls, each candidate cell
//    is tried both ways with propagation; a value that contradicts forces
//    the other value. Candidates come from the most constrained lines.
//  - When probing stalls, search branches on the placements of the line
//    with the fewest consistent placements (counted by a capped DP count);
//    if every line still has many placements, it branches on a single cell.
//    Branch order is deterministic.
//  - Work is budgeted by counting elementary DP work, never by the wall
//    clock, so two runs are byte-identical. The budget is shared across
//    the whole set: each puzzle receives an equal share of what is left.
//  - If the budget runs out, the puzzle is still answered with a
//    format-valid grid (unknown cells left empty) so the entry stays passed.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Total work budget for the whole set, in DP cell units. Calibrated so a
// local practice run finishes in about 20 s on one CPU, well inside the
// 60 s wall even on a slower grader.
const TOTAL_BUDGET = 480_000_000;
// Placement-count cap used when choosing a branching line.
const COUNT_CAP = 64;
// Saturation cap for placement counting: ranking stays meaningful for
// lines with huge placement counts, while the table stays in Int32 range.
const COUNT_SAT = 1_000_000_000;
// Probing runs only at the root: exhaustive probing there cracks the
// mid-size puzzles, while probing deeper nodes costs far more work than
// the search nodes it buys (measured: 55 nodes with deep probing versus
// 4,555 with root-only probing in the same wall time on i007).
const PROBE_MAX_DEPTH = 0;

type Clues = number[][];

function parsePuzzle(text: string): { w: number; h: number; rows: Clues; cols: Clues } {
  const raw = text.split('\n');
  const parts = raw[0]!.trim().split(/\s+/);
  const w = Number(parts[0]);
  const h = Number(parts[1]);
  const rows: Clues = [];
  const cols: Clues = [];
  for (let r = 0; r < h; r++) {
    const s = (raw[1 + r] ?? '').trim();
    rows.push(s === '' || s === '0' ? [] : s.split(/\s+/).map(Number));
  }
  for (let c = 0; c < w; c++) {
    const s = (raw[1 + h + c] ?? '').trim();
    cols.push(s === '' || s === '0' ? [] : s.split(/\s+/).map(Number));
  }
  return { w, h, rows, cols };
}

// Result of analysing one line: whether any placement exists, the forced
// value of each cell (-1 = free, 0 = empty, 1 = filled), and the number of
// consistent placements capped at COUNT_CAP + 1.
interface LineInfo {
  ok: boolean;
  forced: Int8Array;
  count: number;
}

function analyseLine(blocks: number[], known: Int8Array, budget: { left: number }): LineInfo {
  const n = known.length;
  const k = blocks.length;
  const forced = new Int8Array(n).fill(-1);
  budget.left -= (k + 1) * (n + 1);
  // Prefix counts of known-filled / known-empty cells for O(1) range tests.
  const prefFill = new Int32Array(n + 1);
  const prefEmpty = new Int32Array(n + 1);
  for (let j = 0; j < n; j++) {
    prefFill[j + 1] = prefFill[j] + (known[j] === 1 ? 1 : 0);
    prefEmpty[j + 1] = prefEmpty[j] + (known[j] === 0 ? 1 : 0);
  }
  const W = n + 1;
  // F[i][j]: first i blocks fit in cells [0..j).
  const F = new Uint8Array((k + 1) * W);
  for (let j = 0; j <= n; j++) F[j] = prefFill[j] === 0 ? 1 : 0;
  for (let i = 1; i <= k; i++) {
    const b = blocks[i - 1]!;
    const base = i * W;
    const prev = (i - 1) * W;
    for (let j = 1; j <= n; j++) {
      let v = 0;
      if (known[j - 1] !== 1 && F[base + j - 1]) v = 1;
      if (!v) {
        const s = j - b;
        if (s >= 0 && prefEmpty[j] - prefEmpty[s] === 0) {
          if (s === 0) {
            if (i === 1) v = 1;
          } else if (known[s - 1] !== 1 && F[prev + s - 1]) {
            v = 1;
          }
        }
      }
      F[base + j] = v;
    }
  }
  // G[i][j]: blocks i..k-1 fit in cells [j..n).
  const G = new Uint8Array((k + 1) * W);
  for (let j = 0; j <= n; j++) G[k * W + j] = prefFill[n] - prefFill[j] === 0 ? 1 : 0;
  for (let i = k - 1; i >= 0; i--) {
    const b = blocks[i]!;
    const base = i * W;
    const next = (i + 1) * W;
    for (let j = n - 1; j >= 0; j--) {
      let v = 0;
      if (known[j] !== 1 && G[base + j + 1]) v = 1;
      if (!v) {
        const e = j + b;
        if (e <= n && prefEmpty[e] - prefEmpty[j] === 0) {
          if (e === n) {
            if (i === k - 1) v = 1;
          } else if (known[e] !== 1 && G[next + e + 1]) {
            v = 1;
          }
        }
      }
      G[base + j] = v;
    }
  }

  if (!F[k * W + n]) return { ok: false, forced, count: 0 };

  // Capped placement count: C[i][j] = ways for first i blocks in [0..j),
  // saturated at COUNT_SAT so large counts still rank lines usefully.
  const C = new Int32Array((k + 1) * W);
  for (let j = 0; j <= n; j++) C[j] = prefFill[j] === 0 ? 1 : 0;
  for (let i = 1; i <= k; i++) {
    const b = blocks[i - 1]!;
    const base = i * W;
    const prev = (i - 1) * W;
    for (let j = 1; j <= n; j++) {
      let v = 0;
      if (known[j - 1] !== 1) v += C[base + j - 1];
      const s = j - b;
      if (s >= 0 && prefEmpty[j] - prefEmpty[s] === 0) {
        if (s === 0) {
          if (i === 1) v += 1;
        } else if (known[s - 1] !== 1) {
          v += C[prev + s - 1];
        }
      }
      C[base + j] = v > COUNT_SAT ? COUNT_SAT : v;
    }
  }
  const count = C[k * W + n];

  for (let j = 0; j < n; j++) {
    if (known[j] !== -1) {
      forced[j] = known[j];
      continue;
    }
    let canEmpty = false;
    for (let i = 0; i <= k; i++) {
      if (F[i * W + j] && G[i * W + j + 1]) {
        canEmpty = true;
        break;
      }
    }
    let canFill = false;
    for (let i = 0; i < k && !canFill; i++) {
      const b = blocks[i]!;
      const sMin = Math.max(0, j - b + 1);
      const sMax = Math.min(j, n - b);
      for (let s = sMin; s <= sMax; s++) {
        const e = s + b;
        if (prefEmpty[e] - prefEmpty[s] !== 0) continue;
        const preOk = s === 0 ? i === 0 : known[s - 1] !== 1 && F[i * W + s - 1];
        if (!preOk) continue;
        const sufOk = e === n ? i === k - 1 : known[e] !== 1 && G[(i + 1) * W + e + 1];
        if (sufOk) {
          canFill = true;
          break;
        }
      }
    }
    if (!canEmpty && !canFill) return { ok: false, forced, count: 0 };
    if (!canEmpty) forced[j] = 1;
    else if (!canFill) forced[j] = 0;
  }
  return { ok: true, forced, count };
}

// For each cell of a line, how many consistent placements fill it (counts
// saturated at COUNT_SAT), plus the total placement count. Used to pick the
// most balanced branching cell: the unknown cell whose fill count is
// closest to half the total splits the search most evenly.
function lineFillCounts(
  blocks: number[],
  known: Int8Array,
  budget: { left: number },
): { total: number; fill: Int32Array } | null {
  const n = known.length;
  const k = blocks.length;
  budget.left -= (k + 1) * (n + 1);
  const prefFill = new Int32Array(n + 1);
  const prefEmpty = new Int32Array(n + 1);
  for (let j = 0; j < n; j++) {
    prefFill[j + 1] = prefFill[j] + (known[j] === 1 ? 1 : 0);
    prefEmpty[j + 1] = prefEmpty[j] + (known[j] === 0 ? 1 : 0);
  }
  const noFill = (a: number, b: number): boolean => prefFill[b] - prefFill[a] === 0;
  const noEmpty = (a: number, b: number): boolean => prefEmpty[b] - prefEmpty[a] === 0;
  const cap = (v: number): number => (v > COUNT_SAT ? COUNT_SAT : v);
  // Cp[i][j]: ways for first i blocks in [0..j).
  const Cp = new Int32Array((k + 1) * (n + 1));
  const atCp = (i: number, j: number): number => Cp[i * (n + 1) + j];
  const setCp = (i: number, j: number, v: number): void => { Cp[i * (n + 1) + j] = v; };
  for (let j = 0; j <= n; j++) setCp(0, j, noFill(0, j) ? 1 : 0);
  for (let i = 1; i <= k; i++) {
    setCp(i, 0, 0);
    const b = blocks[i - 1]!;
    for (let j = 1; j <= n; j++) {
      let v = 0;
      if (known[j - 1] !== 1) v += atCp(i, j - 1);
      const s = j - b;
      if (s >= 0 && noEmpty(s, j)) {
        if (s === 0) {
          if (i === 1) v += 1;
        } else if (known[s - 1] !== 1) {
          v += atCp(i - 1, s - 1);
        }
      }
      setCp(i, j, cap(v));
    }
  }
  // Cs[i][j]: ways for blocks i..k-1 in [j..n).
  const Cs = new Int32Array((k + 1) * (n + 1));
  const atCs = (i: number, j: number): number => Cs[i * (n + 1) + j];
  const setCs = (i: number, j: number, v: number): void => { Cs[i * (n + 1) + j] = v; };
  for (let j = 0; j <= n; j++) setCs(k, j, noFill(j, n) ? 1 : 0);
  for (let i = k - 1; i >= 0; i--) {
    const b = blocks[i]!;
    setCs(i, n, 0);
    for (let j = n - 1; j >= 0; j--) {
      let v = 0;
      if (known[j] !== 1) v += atCs(i, j + 1);
      const e = j + b;
      if (e <= n && noEmpty(j, e)) {
        if (e === n) {
          if (i === k - 1) v += 1;
        } else if (known[e] !== 1) {
          v += atCs(i + 1, e + 1);
        }
      }
      setCs(i, j, cap(v));
    }
  }
  const total = atCp(k, n);
  if (total === 0) return null;
  const fill = new Int32Array(n);
  for (let j = 0; j < n; j++) {
    if (known[j] !== -1) continue;
    let f = 0;
    for (let i = 0; i < k; i++) {
      const b = blocks[i]!;
      const sMin = Math.max(0, j - b + 1);
      const sMax = Math.min(j, n - b);
      for (let s = sMin; s <= sMax; s++) {
        const e = s + b;
        if (!noEmpty(s, e)) continue;
        const pre = s === 0 ? (i === 0 ? 1 : 0) : known[s - 1] !== 1 ? atCp(i, s - 1) : 0;
        if (pre === 0) continue;
        const suf = e === n ? (i === k - 1 ? 1 : 0) : known[e] !== 1 ? atCs(i + 1, e + 1) : 0;
        if (suf === 0) continue;
        const prod = pre * suf;
        f = cap(f + (prod > COUNT_SAT ? COUNT_SAT : prod));
        if (f >= COUNT_SAT) break;
      }
      if (f >= COUNT_SAT) break;
    }
    fill[j] = f;
  }
  return { total, fill };
}

// Enumerate all placements of a line consistent with `known`, as arrays of
// 0/1. Only called when the capped count says there are few of them.
function enumeratePlacements(blocks: number[], known: Int8Array, out: Int8Array[]): void {
  const n = known.length;
  const k = blocks.length;
  const cur = new Int8Array(n);
  const rec = (bi: number, pos: number): void => {
    if (bi === k) {
      for (let j = pos; j < n; j++) {
        if (known[j] === 1) return;
        cur[j] = 0;
      }
      out.push(Int8Array.from(cur));
      return;
    }
    const b = blocks[bi]!;
    // Remaining blocks need this much room after this one.
    let rest = 0;
    for (let t = bi + 1; t < k; t++) rest += blocks[t]! + 1;
    for (let s = pos; s + b + rest <= n; s++) {
      let bad = false;
      for (let j = pos; j < s; j++) {
        if (known[j] === 1) {
          bad = true;
          break;
        }
        cur[j] = 0;
      }
      if (bad) break;
      for (let j = s; j < s + b; j++) {
        if (known[j] === 0) {
          bad = true;
          break;
        }
        cur[j] = 1;
      }
      if (bad) continue;
      if (s + b < n) {
        if (known[s + b] === 1) continue;
        cur[s + b] = 0;
      }
      rec(bi + 1, s + b + 1);
    }
  };
  rec(0, 0);
}

interface Puzzle {
  w: number;
  h: number;
  rows: Clues;
  cols: Clues;
}

// Propagate to a fixpoint with a worklist. `initR`/`initC` name the lines
// already dirty (a changed row/column); when omitted every line is dirty.
// Returns false on a genuine contradiction; on budget exhaustion it stops
// early and returns true with a partial grid.
function propagate(
  grid: Int8Array,
  pz: Puzzle,
  budget: { left: number },
  initR?: Uint8Array,
  initC?: Uint8Array,
): boolean {
  const { w, h, rows, cols } = pz;
  // The caller's dirty sets are copied: propagation clears lines as it
  // solves them, and the caller still needs its own sets afterwards.
  const dirtyRow = initR ? Uint8Array.from(initR) : new Uint8Array(h).fill(1);
  const dirtyCol = initC ? Uint8Array.from(initC) : new Uint8Array(w).fill(1);
  const rowBuf = new Int8Array(w);
  const colBuf = new Int8Array(h);
  let guard = 0;
  for (;;) {
    if (budget.left <= 0) return true;
    let changed = false;
    let anyDirty = false;
    for (let r = 0; r < h; r++) {
      if (!dirtyRow[r]) continue;
      dirtyRow[r] = 0;
      anyDirty = true;
      for (let c = 0; c < w; c++) rowBuf[c] = grid[r * w + c]!;
      const info = analyseLine(rows[r]!, rowBuf.subarray(0, w), budget);
      if (!info.ok) return false;
      for (let c = 0; c < w; c++) {
        const v = info.forced[c]!;
        if (v !== -1 && grid[r * w + c] === -1) {
          grid[r * w + c] = v;
          dirtyCol[c] = 1;
          changed = true;
        }
      }
    }
    for (let c = 0; c < w; c++) {
      if (!dirtyCol[c]) continue;
      dirtyCol[c] = 0;
      anyDirty = true;
      for (let r = 0; r < h; r++) colBuf[r] = grid[r * w + c]!;
      const info = analyseLine(cols[c]!, colBuf.subarray(0, h), budget);
      if (!info.ok) return false;
      for (let r = 0; r < h; r++) {
        const v = info.forced[r]!;
        if (v !== -1 && grid[r * w + c] === -1) {
          grid[r * w + c] = v;
          dirtyRow[r] = 1;
          changed = true;
        }
      }
    }
    if (!anyDirty) break;
    if (!changed) break;
    if (++guard > 10000) break;
  }
  return true;
}

function isComplete(grid: Int8Array): boolean {
  for (let i = 0; i < grid.length; i++) if (grid[i] === -1) return false;
  return true;
}

function unknownCount(grid: Int8Array, w: number, idx: number, isRow: boolean): number {
  let n = 0;
  if (isRow) {
    for (let c = 0; c < w; c++) if (grid[idx * w + c] === -1) n++;
  } else {
    const h = grid.length / w;
    for (let r = 0; r < h; r++) if (grid[r * w + idx] === -1) n++;
  }
  return n;
}

// The most constrained lines first (fewest unknown cells), as
// [isRow, idx, unknowns][] sorted ascending by unknowns.
function constrainedLines(grid: Int8Array, pz: Puzzle, limit: number): [boolean, number, number][] {
  const { w, h } = pz;
  const list: [boolean, number, number][] = [];
  for (let r = 0; r < h; r++) {
    const u = unknownCount(grid, w, r, true);
    if (u > 0) list.push([true, r, u]);
  }
  for (let c = 0; c < w; c++) {
    const u = unknownCount(grid, w, c, false);
    if (u > 0) list.push([false, c, u]);
  }
  list.sort((a, b) => a[2] - b[2] || (a[0] === b[0] ? a[1] - b[1] : a[0] ? -1 : 1));
  return list.slice(0, limit);
}

// Probing: try candidate cells both ways; a value that contradicts forces
// the other value. All deductions found in one pass are applied together
// before re-propagating. Returns false only on a genuine contradiction.
// Candidates come from the lines with the smallest placement counts in
// the first round, and afterwards only from lines that gained known cells
// since the previous round (a deduction elsewhere cannot change a trial
// that those lines do not touch, so re-probing them is wasted work; a
// missed deduction there only means probing stalls sooner, never a wrong
// answer). `initR`/`initC` name the lines dirty at entry; when omitted
// every line is dirty, so the first round tries every unknown cell.
function probe(
  grid: Int8Array,
  pz: Puzzle,
  budget: { left: number },
  initR?: Uint8Array,
  initC?: Uint8Array,
): boolean {
  const { w, h, rows, cols } = pz;
  const buf = new Int8Array(Math.max(w, h));
  let dirtyR = initR ?? new Uint8Array(h).fill(1);
  let dirtyC = initC ?? new Uint8Array(w).fill(1);
  const prevKnown = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) prevKnown[i] = grid[i] !== -1 ? 1 : 0;
  const seen = new Uint8Array(w * h);
  for (let round = 0; round < 10000; round++) {
    if (budget.left <= 0) return true;
    // Rank the dirty lines by placement count and take candidates from
    // the most constrained ones first.
    const ranked: [boolean, number, number][] = [];
    const dirtyLines: [boolean, number][] = [];
    for (let r = 0; r < h; r++) if (dirtyR[r]) dirtyLines.push([true, r]);
    for (let c = 0; c < w; c++) if (dirtyC[c]) dirtyLines.push([false, c]);
    if (dirtyLines.length === 0) return true;
    for (const [isRow, idx] of dirtyLines) {
      const blocks = isRow ? rows[idx]! : cols[idx]!;
      const len = isRow ? w : h;
      for (let j = 0; j < len; j++) {
        buf[j] = isRow ? grid[idx * w + j]! : grid[j * w + idx]!;
      }
      const info = analyseLine(blocks, buf.subarray(0, len), budget);
      if (!info.ok) return false;
      ranked.push([isRow, idx, info.count]);
      if (budget.left <= 0) return true;
    }
    ranked.sort((a, b) => a[2] - b[2] || (a[0] === b[0] ? a[1] - b[1] : a[0] ? -1 : 1));
    const cands: number[] = [];
    seen.fill(0);
    for (const [isRow, idx] of ranked) {
      if (isRow) {
        for (let c = 0; c < w; c++) {
          const cell = idx * w + c;
          if (grid[cell] === -1 && !seen[cell]) {
            seen[cell] = 1;
            cands.push(cell);
          }
        }
      } else {
        for (let r = 0; r < h; r++) {
          const cell = r * w + idx;
          if (grid[cell] === -1 && !seen[cell]) {
            seen[cell] = 1;
            cands.push(cell);
          }
        }
      }
    }
    if (cands.length === 0) return true;
    const deductions: [number, number][] = [];
    for (const cell of cands) {
      if (budget.left <= 0) return true;
      if (grid[cell] !== -1) continue;
      const r = Math.floor(cell / w);
      const c = cell % w;
      let contraFilled = false;
      let contraEmpty = false;
      for (const v of [1, 0]) {
        const trial = Int8Array.from(grid);
        trial[cell] = v;
        const dr = new Uint8Array(h);
        const dc = new Uint8Array(w);
        dr[r] = 1;
        dc[c] = 1;
        // propagate returns false only on a genuine contradiction; budget
        // exhaustion returns true (inconclusive), so !ok always counts.
        const ok = propagate(trial, pz, budget, dr, dc);
        if (!ok) {
          if (v === 1) contraFilled = true;
          else contraEmpty = true;
        }
        if (budget.left <= 0) return true;
      }
      if (contraFilled && contraEmpty) return false; // both ways dead: bad grid
      if (contraFilled) deductions.push([cell, 0]);
      else if (contraEmpty) deductions.push([cell, 1]);
    }
    if (deductions.length === 0) return true;
    const dr = new Uint8Array(h);
    const dc = new Uint8Array(w);
    for (const [cell, v] of deductions) {
      grid[cell] = v;
      dr[Math.floor(cell / w)] = 1;
      dc[cell % w] = 1;
    }
    if (!propagate(grid, pz, budget, dr, dc)) return false;
    // Lines that gained known cells this round are dirty for the next.
    dirtyR = new Uint8Array(h);
    dirtyC = new Uint8Array(w);
    for (let i = 0; i < w * h; i++) {
      if (grid[i] !== -1 && !prevKnown[i]) {
        prevKnown[i] = 1;
        dirtyR[Math.floor(i / w)] = 1;
        dirtyC[i % w] = 1;
      }
    }
  }
  return true;
}

// Depth-first search with propagation and probing at every node.
// `propagated` means the grid is already at a propagation fixpoint, so
// the initial propagate step is skipped. `dirtyR`/`dirtyC` name the lines
// the branch that led here touched; propagation and probing start from
// those lines, which keeps deep nodes cheap.
function search(
  grid: Int8Array,
  pz: Puzzle,
  budget: { left: number },
  propagated = false,
  depth = 0,
  dirtyR?: Uint8Array,
  dirtyC?: Uint8Array,
): boolean {
  if (budget.left <= 0) return false;
  budget.left -= 500;
  if (!propagated && !propagate(grid, pz, budget, dirtyR, dirtyC)) return false;
  if (isComplete(grid)) return true;
  if (budget.left <= 0) return false;
  if (depth <= PROBE_MAX_DEPTH && !probe(grid, pz, budget, dirtyR, dirtyC)) return false;
  if (isComplete(grid)) return true;
  if (budget.left <= 0) return false;

  const { w, h, rows, cols } = pz;
  // Pick the line with the fewest consistent placements (> 1) among the
  // most constrained lines. Counts are saturated, not capped small, so
  // lines with huge counts still rank against each other.
  const buf = new Int8Array(Math.max(w, h));
  let bestIsRow = true;
  let bestIdx = -1;
  let bestCount = Infinity;
  let bestKnown: Int8Array | null = null;
  let bestBlocks: number[] | null = null;
  for (const [isRow, idx] of constrainedLines(grid, pz, 5)) {
    const blocks = isRow ? rows[idx]! : cols[idx]!;
    const len = isRow ? w : h;
    for (let j = 0; j < len; j++) {
      buf[j] = isRow ? grid[idx * w + j]! : grid[j * w + idx]!;
    }
    const info = analyseLine(blocks, buf.subarray(0, len), budget);
    if (!info.ok) return false;
    if (info.count > 1 && info.count < bestCount) {
      bestIsRow = isRow;
      bestIdx = idx;
      bestCount = info.count;
      bestKnown = Int8Array.from(buf.subarray(0, len));
      bestBlocks = blocks;
    }
    if (budget.left <= 0) return false;
  }

  if (bestIdx >= 0 && bestCount <= COUNT_CAP && bestKnown && bestBlocks) {
    // Line probing: test every placement with propagation first and keep
    // only the survivors, so branching never recurses into a placement
    // that propagation alone already refutes.
    const placements: Int8Array[] = [];
    enumeratePlacements(bestBlocks, bestKnown, placements);
    // Branch directly on the placements. Each child propagates from the
    // placement's own dirty lines, so a dead placement costs one cheap
    // propagation in the child instead of a pre-filter pass up front.
    for (const p of placements) {
      if (budget.left <= 0) return false;
      const next = Int8Array.from(grid);
      const dr = new Uint8Array(h);
      const dc = new Uint8Array(w);
      if (bestIsRow) {
        for (let c = 0; c < w; c++) next[bestIdx * w + c] = p[c]!;
        dr[bestIdx] = 1;
        dc.fill(1);
      } else {
        for (let r = 0; r < h; r++) next[r * w + bestIdx] = p[r]!;
        dc[bestIdx] = 1;
        dr.fill(1);
      }
      if (search(next, pz, budget, false, depth + 1, dr, dc)) {
        grid.set(next);
        return true;
      }
      if (budget.left <= 0) return false;
    }
    return false;
  }

  // Fallback: branch on the most balanced unknown cell of the most
  // constrained line: the cell whose fill count is closest to half of the
  // line's placements. Try the majority value first.
  let cell = -1;
  let firstVal = 1;
  if (bestIdx >= 0 && bestKnown && bestBlocks) {
    const fc = lineFillCounts(bestBlocks, bestKnown, budget);
    if (fc) {
      let bestDiff = Infinity;
      let bestJ = -1;
      const len = bestKnown.length;
      for (let j = 0; j < len; j++) {
        if (bestKnown[j] !== -1) continue;
        const diff = Math.abs(2 * fc.fill[j]! - fc.total);
        if (diff < bestDiff) {
          bestDiff = diff;
          bestJ = j;
        }
      }
      if (bestJ >= 0) {
        cell = bestIsRow ? bestIdx * w + bestJ : bestJ * w + bestIdx;
        firstVal = fc.fill[bestJ]! * 2 >= fc.total ? 1 : 0;
      }
    }
  }
  if (cell < 0) {
    if (bestIdx >= 0) {
      if (bestIsRow) {
        for (let c = 0; c < w; c++) {
          if (grid[bestIdx * w + c] === -1) { cell = bestIdx * w + c; break; }
        }
      } else {
        for (let r = 0; r < h; r++) {
          if (grid[r * w + bestIdx] === -1) { cell = r * w + bestIdx; break; }
        }
      }
    }
    if (cell < 0) {
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === -1) { cell = i; break; }
      }
    }
  }
  if (cell < 0) return true;
  const cr = Math.floor(cell / w);
  const cc = cell % w;
  const cdr = new Uint8Array(h);
  const cdc = new Uint8Array(w);
  cdr[cr] = 1;
  cdc[cc] = 1;
  for (const v of firstVal === 1 ? [1, 0] : [0, 1]) {
    const next = Int8Array.from(grid);
    next[cell] = v;
    if (search(next, pz, budget, false, depth + 1, cdr, cdc)) {
      grid.set(next);
      return true;
    }
    if (budget.left <= 0) return false;
  }
  return false;
}

function solvePuzzle(pz: Puzzle, budget: { left: number }): Int8Array {
  const grid = new Int8Array(pz.w * pz.h).fill(-1);
  search(grid, pz, budget);
  // Any cell still unknown is left empty: the grid stays format-valid.
  for (let i = 0; i < grid.length; i++) if (grid[i] === -1) grid[i] = 0;
  return grid;
}

function main(): void {
  const ids = readdirSync(INPUT).sort();
  const puzzles = ids.map((id) => ({
    id,
    pz: parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8')),
  }));
  // Smallest first: the easy puzzles spend almost nothing, so the budget
  // they do not use rolls over to the harder ones.
  puzzles.sort((a, b) => a.pz.w * a.pz.h - b.pz.w * b.pz.h);
  // Budget weight by size class, measured on the practice set: the
  // mid-size puzzles (40-50 a side) are the largest class exhaustive
  // probing can crack, so they get the largest weight; the biggest class
  // stalls probing at the root (one deduction in a whole round on i007),
  // so extra budget there has little marginal value and gets less weight.
  const weight = (cells: number): number =>
    cells < 1000 ? 1 : cells <= 2500 ? 12 : 4;
  const weights = puzzles.map((p) => weight(p.pz.w * p.pz.h));
  const budget = { left: TOTAL_BUDGET };
  for (let n = 0; n < puzzles.length; n++) {
    const { id, pz } = puzzles[n]!;
    const wRest = weights.slice(n).reduce((a, b) => a + b, 0);
    const share = Math.floor((budget.left * weights[n]!) / wRest);
    const local = { left: share };
    const grid = solvePuzzle(pz, local);
    // Return unspent share to the pool.
    budget.left = budget.left - share + local.left;
    const lines: string[] = [];
    for (let r = 0; r < pz.h; r++) {
      let s = '';
      for (let c = 0; c < pz.w; c++) s += grid[r * pz.w + c] === 1 ? '#' : '.';
      lines.push(s);
    }
    mkdirSync(join(OUTPUT, id), { recursive: true });
    writeFileSync(join(OUTPUT, id, 'solution.txt'), lines.join('\n') + '\n');
  }
}

main();
