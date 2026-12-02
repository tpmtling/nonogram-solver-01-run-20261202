// Nonogram solver: exact line solving by dynamic programming, probing,
// and depth-first search over single cells.
//
// A line's placements are decided exactly: a prefix table records which
// blocks fit in a prefix of the line, a suffix table the same from the
// right, and a cell is forced when every consistent placement agrees on
// it. Propagation runs to a fixed point; when it stalls, probing tries
// every unknown cell both ways (a value that contradicts is ruled out,
// and cells both trials agree on are fixed); when probing stalls too,
// the search branches on one cell. Everything is deterministic: no
// clock, no randomness, fixed iteration order.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Deterministic work budgets (counts, never wall-clock time).
const MAX_NODES_SMALL = 300;
const MAX_NODES_BIG = 40;
const MAX_PROBE_PASSES = 50;
const MAX_PROBES_FULL = 20000;

export interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

export function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (s: string | undefined): number[] => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let r = 0; r < height!; r++) rows.push(clue(lines[1 + r]));
  for (let c = 0; c < width!; c++) cols.push(clue(lines[1 + height! + c]));
  return { width: width!, height: height!, rows, cols };
}

/**
 * Exact line analysis. `cells` holds UNKNOWN/FILLED/EMPTY for one line.
 * Returns null when no placement is consistent, otherwise canFill[i] /
 * canEmpty[i] say whether some consistent placement fills / empties cell i.
 */
export function analyzeLine(
  clue: number[],
  cells: Int8Array,
): { canFill: boolean[]; canEmpty: boolean[] } | null {
  const n = cells.length;
  const k = clue.length;
  // pref[i][b]: blocks 0..b-1 fit inside cells [0..i), every known-filled
  // cell there covered, every block cell not known-empty.
  const pref = new Uint8Array((n + 1) * (k + 1));
  const at = (i: number, b: number): number => i * (k + 1) + b;
  pref[at(0, 0)] = 1;
  for (let i = 1; i <= n; i++) {
    pref[at(i, 0)] = cells[i - 1] !== FILLED && pref[at(i - 1, 0)] ? 1 : 0;
  }
  const blockFits = (s: number, len: number): boolean => {
    for (let j = s; j < s + len; j++) if (cells[j] === EMPTY) return false;
    return true;
  };
  for (let b = 1; b <= k; b++) {
    const len = clue[b - 1]!;
    for (let i = 1; i <= n; i++) {
      let ok = 0;
      // Cell i-1 left empty.
      if (cells[i - 1] !== FILLED && pref[at(i - 1, b)]) ok = 1;
      // Block b-1 ends exactly at i.
      if (i - len >= 0 && blockFits(i - len, len)) {
        const s = i - len;
        if (s === 0 ? b === 1 : cells[s - 1] !== FILLED && pref[at(s - 1, b - 1)]) {
          ok = 1;
        }
      }
      pref[at(i, b)] = ok;
    }
  }
  if (!pref[at(n, k)]) return null;
  // suf[i][b]: blocks b..k-1 fit inside cells [i..n), by symmetry.
  const suf = new Uint8Array((n + 1) * (k + 1));
  const rev = new Int8Array(n);
  for (let i = 0; i < n; i++) rev[i] = cells[n - 1 - i]!;
  const rClue = [...clue].reverse();
  const rPref = new Uint8Array((n + 1) * (k + 1));
  rPref[at(0, 0)] = 1;
  for (let i = 1; i <= n; i++) {
    rPref[at(i, 0)] = rev[i - 1] !== FILLED && rPref[at(i - 1, 0)] ? 1 : 0;
  }
  const rBlockFits = (s: number, len: number): boolean => {
    for (let j = s; j < s + len; j++) if (rev[j] === EMPTY) return false;
    return true;
  };
  for (let b = 1; b <= k; b++) {
    const len = rClue[b - 1]!;
    for (let i = 1; i <= n; i++) {
      let ok = 0;
      if (rev[i - 1] !== FILLED && rPref[at(i - 1, b)]) ok = 1;
      if (i - len >= 0 && rBlockFits(i - len, len)) {
        const s = i - len;
        if (s === 0 ? b === 1 : rev[s - 1] !== FILLED && rPref[at(s - 1, b - 1)]) {
          ok = 1;
        }
      }
      rPref[at(i, b)] = ok;
    }
  }
  for (let i = 0; i <= n; i++) {
    for (let b = 0; b <= k; b++) suf[at(i, b)] = rPref[at(n - i, k - b)];
  }

  const canFill: boolean[] = new Array(n).fill(false);
  const canEmpty: boolean[] = new Array(n).fill(false);
  for (let i = 0; i < n; i++) {
    if (cells[i] !== FILLED) {
      for (let b = 0; b <= k; b++) {
        if (pref[at(i, b)] && suf[at(i + 1, b)]) {
          canEmpty[i] = true;
          break;
        }
      }
    }
    for (let b = 0; b < k; b++) {
      const len = clue[b]!;
      const sMin = Math.max(0, i - len + 1);
      const sMax = Math.min(i, n - len);
      for (let s = sMin; s <= sMax; s++) {
        if (!blockFits(s, len)) continue;
        const preOk = s === 0 ? b === 0 : cells[s - 1] !== FILLED && pref[at(s - 1, b)];
        if (!preOk) continue;
        const e = s + len;
        const sufOk =
          e === n ? b + 1 === k : cells[e] !== FILLED && suf[at(e + 1, b + 1)];
        if (!sufOk) continue;
        canFill[i] = true;
        break;
      }
      if (canFill[i]) break;
    }
  }
  return { canFill, canEmpty };
}

/** Count consistent placements of a line, capped at `cap`. */
export function countPlacements(clue: number[], cells: Int8Array, cap: number): number {
  const n = cells.length;
  const k = clue.length;
  const cnt: number[][] = [];
  for (let i = 0; i <= n; i++) cnt.push(new Array(k + 1).fill(0));
  cnt[0]![0] = 1;
  for (let i = 1; i <= n; i++) {
    cnt[i]![0] = cells[i - 1] !== FILLED ? cnt[i - 1]![0]! : 0;
  }
  const blockFits = (s: number, len: number): boolean => {
    for (let j = s; j < s + len; j++) if (cells[j] === EMPTY) return false;
    return true;
  };
  for (let b = 1; b <= k; b++) {
    const len = clue[b - 1]!;
    for (let i = 1; i <= n; i++) {
      let v = cells[i - 1] !== FILLED ? cnt[i - 1]![b]! : 0;
      if (i - len >= 0 && blockFits(i - len, len)) {
        const s = i - len;
        const pre =
          s === 0 ? (b === 1 ? 1 : 0) : cells[s - 1] !== FILLED ? cnt[s - 1]![b - 1]! : 0;
        v += pre;
      }
      cnt[i]![b] = Math.min(cap, v);
    }
  }
  return cnt[n]![k]!;
}

export type Status = 'solved' | 'stuck' | 'contradiction';

export class Solver {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
  nodes = 0;
  probes = 0;
  nodeCap = MAX_NODES_SMALL;

  constructor(p: Puzzle) {
    this.width = p.width;
    this.height = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
  }

  private lineCells(grid: Int8Array, isRow: boolean, idx: number, buf: Int8Array): void {
    if (isRow) {
      const off = idx * this.width;
      for (let i = 0; i < this.width; i++) buf[i] = grid[off + i]!;
    } else {
      for (let i = 0; i < this.height; i++) buf[i] = grid[i * this.width + idx]!;
    }
  }

  private writeLine(
    grid: Int8Array,
    isRow: boolean,
    idx: number,
    buf: Int8Array,
    dirty: number[],
    inQueue: Uint8Array,
  ): void {
    if (isRow) {
      const off = idx * this.width;
      for (let i = 0; i < this.width; i++) {
        if (grid[off + i] !== buf[i]) {
          grid[off + i] = buf[i]!;
          const colId = this.height + i;
          if (!inQueue[colId]) {
            inQueue[colId] = 1;
            dirty.push(colId);
          }
        }
      }
    } else {
      for (let i = 0; i < this.height; i++) {
        const p = i * this.width + idx;
        if (grid[p] !== buf[i]) {
          grid[p] = buf[i]!;
          if (!inQueue[i]) {
            inQueue[i] = 1;
            dirty.push(i);
          }
        }
      }
    }
  }

  /**
   * Propagate to a fixed point. `seeds` (line ids) starts the dirty
   * queue; by default every line. Returns the status. `grid` is modified
   * in place. `unknown` (count of unknown cells) may be passed in to
   * avoid recounting; it is returned updated via the result object.
   */
  propagate(grid: Int8Array, seeds?: number[]): { status: Status; unknown: number } {
    const total = this.width * this.height;
    const dirty: number[] = [];
    const inQueue = new Uint8Array(this.height + this.width);
    if (seeds === undefined) {
      for (let i = 0; i < this.height + this.width; i++) {
        dirty.push(i);
        inQueue[i] = 1;
      }
    } else {
      for (const id of seeds) {
        if (!inQueue[id]) {
          inQueue[id] = 1;
          dirty.push(id);
        }
      }
    }
    const buf = new Int8Array(Math.max(this.width, this.height));
    let unknown = 0;
    for (let i = 0; i < total; i++) if (grid[i] === UNKNOWN) unknown++;
    while (dirty.length > 0) {
      const id = dirty.pop()!;
      inQueue[id] = 0;
      const isRow = id < this.height;
      const idx = isRow ? id : id - this.height;
      const clue = isRow ? this.rows[idx]! : this.cols[idx]!;
      const len = isRow ? this.width : this.height;
      this.lineCells(grid, isRow, idx, buf);
      const line = buf.subarray(0, len);
      const res = analyzeLine(clue, line);
      if (res === null) return { status: 'contradiction', unknown };
      let changed = false;
      for (let i = 0; i < len; i++) {
        if (line[i] === UNKNOWN) {
          if (res.canFill[i] && !res.canEmpty[i]) {
            line[i] = FILLED;
            unknown--;
            changed = true;
          } else if (!res.canFill[i] && res.canEmpty[i]) {
            line[i] = EMPTY;
            unknown--;
            changed = true;
          } else if (!res.canFill[i] && !res.canEmpty[i]) {
            return { status: 'contradiction', unknown };
          }
        } else if (line[i] === FILLED && !res.canFill[i]) {
          return { status: 'contradiction', unknown };
        } else if (line[i] === EMPTY && !res.canEmpty[i]) {
          return { status: 'contradiction', unknown };
        }
      }
      if (changed) this.writeLine(grid, isRow, idx, buf, dirty, inQueue);
    }
    return { status: unknown === 0 ? 'solved' : 'stuck', unknown };
  }

  /**
   * One probe trial on `cell`: try it filled and empty. Returns
   * 'solved' (a trial solved the puzzle), 'contradiction' (neither value
   * works), 'moved' (a value was ruled out or trials agreed on cells) or
   * 'none' (both trials consistent, nothing learned). `grid` is updated
   * in place on 'solved'/'moved'.
   */
  private trialCell(grid: Int8Array, cell: number): Status | 'moved' | 'none' {
    const total = this.width * this.height;
    const row = Math.floor(cell / this.width);
    const col = cell % this.width;
    const seeds = [row, this.height + col];
    const a = Int8Array.from(grid);
    a[cell] = FILLED;
    const ra = this.propagate(a, seeds);
    this.probes++;
    if (ra.status === 'solved') {
      grid.set(a);
      return 'solved';
    }
    const b = Int8Array.from(grid);
    b[cell] = EMPTY;
    const rb = this.propagate(b, seeds);
    this.probes++;
    if (rb.status === 'solved' && ra.status === 'contradiction') {
      grid.set(b);
      return 'solved';
    }
    if (ra.status === 'contradiction' && rb.status === 'contradiction') {
      return 'contradiction';
    }
    if (ra.status === 'contradiction') {
      grid.set(b);
      return 'moved';
    }
    if (rb.status === 'contradiction') {
      grid.set(a);
      return 'moved';
    }
    let agreed = false;
    for (let i = 0; i < total; i++) {
      if (grid[i] === UNKNOWN && a[i] !== UNKNOWN && a[i] === b[i]) {
        grid[i] = a[i]!;
        agreed = true;
      }
    }
    if (agreed) {
      const rp = this.propagate(grid);
      if (rp.status !== 'stuck') return rp.status;
      return 'moved';
    }
    return 'none';
  }

  private countUnknown(grid: Int8Array): number {
    let u = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) u++;
    return u;
  }

  /**
   * Probe: propagate, then try every unknown cell both ways. A value
   * that contradicts is ruled out (the other trial's grid is kept); cells
   * both trials agree on are fixed. A full pass keeps going after each
   * fix, so fixes found early in the pass strengthen the trials later in
   * it; passes repeat until a whole pass moves nothing, and stop early
   * when a pass barely moves (probing cannot crack that grid).
   * `maxProbes` caps the trials this call may spend (deterministic
   * count, never time).
   */
  probe(grid: Int8Array, maxProbes: number): Status {
    const budgetStart = this.probes;
    let r = this.propagate(grid);
    if (r.status !== 'stuck') return r.status;
    const total = this.width * this.height;
    for (let pass = 0; pass < MAX_PROBE_PASSES; pass++) {
      let moved = false;
      const passUnknown = this.countUnknown(grid);
      for (let cell = 0; cell < total; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.probes - budgetStart > maxProbes) return 'stuck';
        const t = this.trialCell(grid, cell);
        if (t === 'solved' || t === 'contradiction') return t;
        if (t === 'moved') moved = true;
      }
      if (!moved) return 'stuck';
      // Stop early when a pass barely moves: further passes will not
      // rescue a grid probing cannot crack.
      const left = this.countUnknown(grid);
      if (passUnknown - left < Math.max(5, Math.floor(passUnknown / 100))) {
        return 'stuck';
      }
      r = this.propagate(grid);
      if (r.status !== 'stuck') return r.status;
    }
    return 'stuck';
  }

  /** Depth-first search from a propagated grid. Returns solved grid or null. */
  search(grid: Int8Array, depth: number, changedCell: number): Int8Array | null {
    if (++this.nodes > this.nodeCap) return null;
    const total = this.width * this.height;
    let unknown = 0;
    for (let i = 0; i < total; i++) if (grid[i] === UNKNOWN) unknown++;
    let status: Status;
    if (depth === 0) {
      // Root: probe fully; the probe's own sample gate keeps wide-open
      // grids cheap. Big grids get a small search budget (plain DFS
      // cannot crack them, so extra nodes only burn wall time).
      this.nodeCap = total > 1000 ? MAX_NODES_BIG : MAX_NODES_SMALL;
      status = this.probe(grid, MAX_PROBES_FULL);
    } else if (unknown <= 400) {
      status = this.probe(grid, MAX_PROBES_FULL);
    } else {
      // Big open grid: only the lines through the changed cell can move.
      const row = Math.floor(changedCell / this.width);
      const col = changedCell % this.width;
      status = this.propagate(grid, [row, this.height + col]).status;
    }
    if (status === 'solved') return grid;
    if (status === 'contradiction') return null;
    // Stuck even after probing: branch on an unknown cell of the line
    // with the fewest consistent placements.
    const buf = new Int8Array(Math.max(this.width, this.height));
    let best: { isRow: boolean; idx: number; count: number } | null = null;
    const consider = (isRow: boolean, idx: number): void => {
      this.lineCells(grid, isRow, idx, buf);
      const len = isRow ? this.width : this.height;
      const line = buf.subarray(0, len);
      let hasUnknown = false;
      for (let i = 0; i < len; i++) {
        if (line[i] === UNKNOWN) {
          hasUnknown = true;
          break;
        }
      }
      if (!hasUnknown) return;
      const clue = isRow ? this.rows[idx]! : this.cols[idx]!;
      const c = countPlacements(clue, line, 100000);
      if (c < 2) return;
      if (best === null || c < best.count) best = { isRow, idx, count: c };
    };
    for (let r = 0; r < this.height; r++) consider(true, r);
    for (let c = 0; c < this.width; c++) consider(false, c);
    if (best === null) return null;
    const len = best.isRow ? this.width : this.height;
    this.lineCells(grid, best.isRow, best.idx, buf);
    const line = buf.subarray(0, len);
    let cell = -1;
    for (let i = 0; i < len; i++) {
      if (line[i] === UNKNOWN) {
        cell = best.isRow ? best.idx * this.width + i : i * this.width + best.idx;
        break;
      }
    }
    if (cell < 0) return null;
    for (const v of [FILLED, EMPTY]) {
      const child = Int8Array.from(grid);
      child[cell] = v;
      const solved = this.search(child, depth + 1, cell);
      if (solved !== null) return solved;
      if (this.nodes > this.nodeCap) return null;
    }
    return null;
  }

  solve(): { grid: Int8Array; solved: boolean; nodes: number; probes: number } {
    const grid = new Int8Array(this.width * this.height);
    this.nodes = 0;
    this.probes = 0;
    this.nodeCap = MAX_NODES_SMALL;
    const solved = this.search(grid, 0, -1);
    if (solved !== null) {
      return { grid: solved, solved: true, nodes: this.nodes, probes: this.probes };
    }
    return { grid, solved: false, nodes: this.nodes, probes: this.probes };
  }
}

export function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let r = 0; r < p.height; r++) {
    let line = '';
    for (let c = 0; c < p.width; c++) {
      line += grid[r * p.width + c] === FILLED ? '#' : '.';
    }
    out.push(line);
  }
  return out.join('\n') + '\n';
}

const isMain =
  process.argv[1] !== undefined &&
  import.meta.url === pathToFileURL(process.argv[1]).href;
if (isMain) {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  for (const id of readdirSync(I).sort()) {
    const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const solver = new Solver(puzzle);
    const { grid, solved, nodes, probes } = solver.solve();
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
    console.error(
      `${id}: ${puzzle.width}x${puzzle.height} solved=${solved} nodes=${nodes} probes=${probes}`,
    );
  }
}
