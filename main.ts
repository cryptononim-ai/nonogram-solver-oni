// Nonogram solver: exact line constraint propagation (automaton DP over
// block placements) plus probing and depth-first search with deduction-
// guided branching. Deterministic: budgets are counted in search nodes,
// never in wall-clock time, so two runs write identical bytes.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

interface Puzzle {
  width: number;
  height: number;
  rowClues: number[][];
  colClues: number[][];
}

interface Automaton {
  states: number;
  onEmpty: Int32Array;
  onFilled: Int32Array;
  accepting: Uint8Array;
}

const automatonCache = new Map<string, Automaton>();

function automatonFor(clues: number[]): Automaton {
  const key = clues.join(",");
  const cached = automatonCache.get(key);
  if (cached) return cached;

  // A state is (block index, length of the block currently being laid).
  // Encode it as block * 128 + run; runs never reach 128 on these boards.
  const ids = new Map<number, number>();
  const decoded: Array<[number, number]> = [];
  for (let block = 0; block <= clues.length; block++) {
    const maxRun = block < clues.length ? clues[block] : 0;
    for (let run = 0; run <= maxRun; run++) {
      ids.set(block * 128 + run, decoded.length);
      decoded.push([block, run]);
    }
  }
  const onEmpty = new Int32Array(decoded.length).fill(-1);
  const onFilled = new Int32Array(decoded.length).fill(-1);
  const accepting = new Uint8Array(decoded.length);
  decoded.forEach(([block, run], id) => {
    if (run === 0) {
      onEmpty[id] = ids.get(block * 128) ?? -1;
    } else if (block < clues.length && run === clues[block]) {
      onEmpty[id] = ids.get((block + 1) * 128) ?? -1;
    }
    if (block < clues.length && run < clues[block]) {
      onFilled[id] = ids.get(block * 128 + run + 1) ?? -1;
    }
    const finishedAll = block === clues.length && run === 0;
    const lastBlockFlush =
      block === clues.length - 1 && run === clues[block];
    accepting[id] = finishedAll || lastBlockFlush ? 1 : 0;
  });
  const automaton = { states: decoded.length, onEmpty, onFilled, accepting };
  automatonCache.set(key, automaton);
  return automaton;
}

// Work out which values each cell of one line can still take, over every
// placement of the clue blocks that agrees with the cells already known.
// Returns null on contradiction, else the forced assignments as
// [position, value] pairs.
function solveLine(
  cells: Int8Array,
  clues: number[],
): Array<[number, number]> | null {
  const n = cells.length;
  const auto = automatonFor(clues);
  const s = auto.states;
  const forward: Uint8Array[] = [];
  const backward: Uint8Array[] = [];
  for (let pos = 0; pos <= n; pos++) {
    forward.push(new Uint8Array(s));
    backward.push(new Uint8Array(s));
  }
  forward[0][0] = 1;
  for (let pos = 0; pos < n; pos++) {
    const here = forward[pos];
    const next = forward[pos + 1];
    const known = cells[pos];
    for (let state = 0; state < s; state++) {
      if (!here[state]) continue;
      if (known !== FILLED) {
        const target = auto.onEmpty[state];
        if (target >= 0) next[target] = 1;
      }
      if (known !== EMPTY) {
        const target = auto.onFilled[state];
        if (target >= 0) next[target] = 1;
      }
    }
  }
  for (let state = 0; state < s; state++) {
    backward[n][state] = auto.accepting[state];
  }
  for (let pos = n - 1; pos >= 0; pos--) {
    const here = backward[pos];
    const next = backward[pos + 1];
    const known = cells[pos];
    for (let state = 0; state < s; state++) {
      let ok = 0;
      if (known !== FILLED) {
        const target = auto.onEmpty[state];
        if (target >= 0 && next[target]) ok = 1;
      }
      if (!ok && known !== EMPTY) {
        const target = auto.onFilled[state];
        if (target >= 0 && next[target]) ok = 1;
      }
      here[state] = ok;
    }
  }
  if (!backward[0][0]) return null;

  const forced: Array<[number, number]> = [];
  for (let pos = 0; pos < n; pos++) {
    if (cells[pos] !== UNKNOWN) continue;
    let canEmpty = false;
    let canFilled = false;
    for (let state = 0; state < s; state++) {
      if (!forward[pos][state]) continue;
      const emptyTarget = auto.onEmpty[state];
      if (emptyTarget >= 0 && backward[pos + 1][emptyTarget]) {
        canEmpty = true;
      }
      const filledTarget = auto.onFilled[state];
      if (filledTarget >= 0 && backward[pos + 1][filledTarget]) {
        canFilled = true;
      }
      if (canEmpty && canFilled) break;
    }
    if (!canEmpty && !canFilled) return null;
    if (canEmpty !== canFilled) forced.push([pos, canEmpty ? EMPTY : FILLED]);
  }
  return forced;
}

// ---- Min-sum belief propagation over row/column factors ----
// Dense random boards barely move under line propagation: almost every
// cell can be either value in some placement of its row alone. Treating
// each row and column as a factor over its cells and passing min-sum
// messages (computed exactly by the same automaton DP, now with costs)
// lets the two directions negotiate a globally consistent board.

const INF = 1e9;

// For one line, given incoming cost differences d[i] = cost(filled) -
// cost(empty) from the perpendicular factor, compute the outgoing
// message for every cell: how much dearer filled is than empty once
// this line's clue is enforced, excluding the cell's own incoming d[i].
// Writes messages into `out` (length n). Returns false if the line is
// unsatisfiable under the fixed cells.
function lineMessages(
  clues: number[],
  d: Float64Array,
  fixed: Int8Array,
  out: Float64Array,
  scratchF: Float64Array,
  scratchB: Float64Array,
): boolean {
  const n = d.length;
  const auto = automatonFor(clues);
  const s = auto.states;
  const F = scratchF;
  const B = scratchB;
  for (let i = 0; i < (n + 1) * s; i++) {
    F[i] = INF;
    B[i] = INF;
  }
  F[0] = 0;
  for (let pos = 0; pos < n; pos++) {
    const base = pos * s;
    const nextBase = (pos + 1) * s;
    const fix = fixed[pos];
    for (let state = 0; state < s; state++) {
      const cost = F[base + state];
      if (cost >= INF) continue;
      if (fix !== FILLED) {
        const target = auto.onEmpty[state];
        if (target >= 0 && cost < F[nextBase + target]) {
          F[nextBase + target] = cost;
        }
      }
      if (fix !== EMPTY) {
        const target = auto.onFilled[state];
        const total = cost + d[pos];
        if (target >= 0 && total < F[nextBase + target]) {
          F[nextBase + target] = total;
        }
      }
    }
  }
  for (let state = 0; state < s; state++) {
    if (auto.accepting[state]) B[n * s + state] = 0;
  }
  for (let pos = n - 1; pos >= 0; pos--) {
    const base = pos * s;
    const nextBase = (pos + 1) * s;
    const fix = fixed[pos];
    for (let state = 0; state < s; state++) {
      let best = INF;
      if (fix !== FILLED) {
        const target = auto.onEmpty[state];
        if (target >= 0) best = Math.min(best, B[nextBase + target]);
      }
      if (fix !== EMPTY) {
        const target = auto.onFilled[state];
        if (target >= 0) best = Math.min(best, d[pos] + B[nextBase + target]);
      }
      B[base + state] = best;
    }
  }
  if (B[0] >= INF) return false;
  for (let pos = 0; pos < n; pos++) {
    const base = pos * s;
    const nextBase = (pos + 1) * s;
    let bestEmpty = INF;
    let bestFilled = INF;
    for (let state = 0; state < s; state++) {
      const prefix = F[base + state];
      if (prefix >= INF) continue;
      const emptyTarget = auto.onEmpty[state];
      if (emptyTarget >= 0) {
        bestEmpty = Math.min(bestEmpty, prefix + B[nextBase + emptyTarget]);
      }
      const filledTarget = auto.onFilled[state];
      if (filledTarget >= 0) {
        bestFilled = Math.min(
          bestFilled,
          prefix + d[pos] + B[nextBase + filledTarget],
        );
      }
    }
    out[pos] = bestFilled - d[pos] - bestEmpty;
  }
  return true;
}

// For a fully assigned line, the energy is the Hamming distance to the
// nearest assignment satisfying the clue. Compute that energy and, for
// every cell, the energy change flipping it would cause. The DP is the
// same automaton walk with d[i] = +1 for a currently empty cell and -1
// for a currently filled one, so choosing a value costs 1 exactly when
// it disagrees with the current assignment (up to a constant).
function lineFlipDeltas(
  clues: number[],
  assignment: Int8Array,
  outDelta: Float64Array,
  scratchF: Float64Array,
  scratchB: Float64Array,
): number {
  const n = assignment.length;
  const auto = automatonFor(clues);
  const s = auto.states;
  const F = scratchF;
  const B = scratchB;
  for (let i = 0; i < (n + 1) * s; i++) {
    F[i] = INF;
    B[i] = INF;
  }
  F[0] = 0;
  for (let pos = 0; pos < n; pos++) {
    const base = pos * s;
    const nextBase = (pos + 1) * s;
    const d = assignment[pos] === FILLED ? -1 : 1;
    for (let state = 0; state < s; state++) {
      const cost = F[base + state];
      if (cost >= INF) continue;
      const emptyTarget = auto.onEmpty[state];
      if (emptyTarget >= 0 && cost < F[nextBase + emptyTarget]) {
        F[nextBase + emptyTarget] = cost;
      }
      const filledTarget = auto.onFilled[state];
      const total = cost + d;
      if (filledTarget >= 0 && total < F[nextBase + filledTarget]) {
        F[nextBase + filledTarget] = total;
      }
    }
  }
  for (let state = 0; state < s; state++) {
    if (auto.accepting[state]) B[n * s + state] = 0;
  }
  for (let pos = n - 1; pos >= 0; pos--) {
    const base = pos * s;
    const nextBase = (pos + 1) * s;
    const d = assignment[pos] === FILLED ? -1 : 1;
    for (let state = 0; state < s; state++) {
      let best = INF;
      const emptyTarget = auto.onEmpty[state];
      if (emptyTarget >= 0) best = Math.min(best, B[nextBase + emptyTarget]);
      const filledTarget = auto.onFilled[state];
      if (filledTarget >= 0) {
        best = Math.min(best, d + B[nextBase + filledTarget]);
      }
      B[base + state] = best;
    }
  }
  // B[0] counts +1 per filled choice on empty cells and -1 per filled
  // choice on filled cells; add back the filled count to get flips.
  let filledCount = 0;
  for (let i = 0; i < n; i++) if (assignment[i] === FILLED) filledCount++;
  const energy = B[0] + filledCount;
  for (let pos = 0; pos < n; pos++) {
    const base = pos * s;
    const nextBase = (pos + 1) * s;
    const d = assignment[pos] === FILLED ? -1 : 1;
    let bestEmpty = INF;
    let bestFilled = INF;
    for (let state = 0; state < s; state++) {
      const prefix = F[base + state];
      if (prefix >= INF) continue;
      const emptyTarget = auto.onEmpty[state];
      if (emptyTarget >= 0) {
        bestEmpty = Math.min(bestEmpty, prefix + B[nextBase + emptyTarget]);
      }
      const filledTarget = auto.onFilled[state];
      if (filledTarget >= 0) {
        bestFilled = Math.min(
          bestFilled,
          prefix + d + B[nextBase + filledTarget],
        );
      }
    }
    const bestSame = assignment[pos] === FILLED ? bestFilled : bestEmpty;
    const bestFlip = assignment[pos] === FILLED ? bestEmpty : bestFilled;
    // After flipping, distances to the new assignment shift by one:
    // keeping this cell's value costs one more, changing it one less.
    const newEnergy =
      Math.min(bestSame + 1, bestFlip - 1) + filledCount;
    outDelta[pos] = newEnergy - energy;
  }
  return energy;
}

function clueRuns(cells: ArrayLike<number>): number[] {
  const runs: number[] = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      runs.push(run);
      run = 0;
    }
  }
  if (run > 0) runs.push(run);
  return runs;
}

function sameClues(a: number[], b: number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

class Solver {
  private readonly width: number;
  private readonly height: number;
  private readonly rowClues: number[][];
  private readonly colClues: number[][];
  nodes = 0;
  nodeCap: number;
  private bpBest: Int8Array | null = null;
  private bpBestBad = Number.POSITIVE_INFINITY;
  private lsBest: Int8Array | null = null;
  private lsBestEnergy = Number.POSITIVE_INFINITY;
  private repairBase: Int8Array | null = null;
  private bpLast: Int8Array | null = null;

  constructor(puzzle: Puzzle, nodeCap: number) {
    this.width = puzzle.width;
    this.height = puzzle.height;
    this.rowClues = puzzle.rowClues;
    this.colClues = puzzle.colClues;
    this.nodeCap = nodeCap;
  }

  // Propagate line constraints to a fixpoint, mutating grid. When seed is
  // given only the lines through that cell start queued; otherwise every
  // line is queued. Returns false on contradiction.
  propagate(grid: Int8Array, seed: number): boolean {
    const { width, height } = this;
    const rowQueued = new Uint8Array(height);
    const colQueued = new Uint8Array(width);
    const queue: number[] = [];
    const queueRow = (y: number) => {
      if (!rowQueued[y]) {
        rowQueued[y] = 1;
        queue.push(y);
      }
    };
    const queueCol = (x: number) => {
      if (!colQueued[x]) {
        colQueued[x] = 1;
        queue.push(height + x);
      }
    };
    if (seed >= 0) {
      queueRow(Math.floor(seed / width));
      queueCol(seed % width);
    } else {
      for (let y = 0; y < height; y++) queueRow(y);
      for (let x = 0; x < width; x++) queueCol(x);
    }
    const line = new Int8Array(Math.max(width, height));
    while (queue.length > 0) {
      const item = queue.pop() as number;
      const isRow = item < height;
      const index = isRow ? item : item - height;
      if (isRow) rowQueued[index] = 0;
      else colQueued[index] = 0;
      const length = isRow ? width : height;
      for (let i = 0; i < length; i++) {
        line[i] = isRow ? grid[index * width + i] : grid[i * width + index];
      }
      const clues = isRow ? this.rowClues[index] : this.colClues[index];
      const forced = solveLine(line.subarray(0, length), clues);
      if (forced === null) return false;
      for (const [pos, value] of forced) {
        const cell = isRow ? index * width + pos : pos * width + index;
        if (grid[cell] === UNKNOWN) {
          grid[cell] = value;
          if (isRow) queueCol(pos);
          else queueRow(pos);
        } else if (grid[cell] !== value) {
          return false;
        }
      }
    }
    return true;
  }

  private unknownCells(grid: Int8Array): number[] {
    const cells: number[] = [];
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) cells.push(i);
    }
    return cells;
  }

  // Rank unknown cells by how constrained their row and column already
  // are: cells in nearly-finished lines make the sharpest probes.
  private candidates(grid: Int8Array, limit: number): number[] {
    const { width, height } = this;
    const rowOpen = new Int32Array(height);
    const colOpen = new Int32Array(width);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        if (grid[y * width + x] === UNKNOWN) {
          rowOpen[y]++;
          colOpen[x]++;
        }
      }
    }
    const scored: Array<[number, number]> = [];
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const cell = y * width + x;
        if (grid[cell] === UNKNOWN) {
          scored.push([rowOpen[y] + colOpen[x], cell]);
        }
      }
    }
    scored.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    return scored.slice(0, limit).map((entry) => entry[1]);
  }

  search(grid: Int8Array): Int8Array | null {
    // Loop so a probing deduction restarts this node instead of recursing.
    for (;;) {
      if (++this.nodes > this.nodeCap) return null;
      const open = this.unknownCells(grid);
      if (open.length === 0) return grid;

      let branchCell = open[0];
      let branchScore = -1;
      let branchOrder: number[] = [FILLED, EMPTY];
      let forcedCell = -1;
      let forcedValue = EMPTY;

      for (const cell of this.candidates(grid, 24)) {
        const outcomes: Array<{ ok: boolean; deduced: number }> = [];
        for (const value of [EMPTY, FILLED]) {
          const trial = Int8Array.from(grid);
          trial[cell] = value;
          const ok = this.propagate(trial, cell);
          let deduced = 0;
          if (ok) {
            for (let i = 0; i < trial.length; i++) {
              if (grid[i] === UNKNOWN && trial[i] !== UNKNOWN) deduced++;
            }
          }
          outcomes.push({ ok, deduced });
        }
        const [emptySide, filledSide] = outcomes;
        if (!emptySide.ok && !filledSide.ok) return null;
        if (emptySide.ok !== filledSide.ok) {
          forcedCell = cell;
          forcedValue = emptySide.ok ? EMPTY : FILLED;
          break;
        }
        const score =
          Math.min(emptySide.deduced, filledSide.deduced) * 4 +
          Math.max(emptySide.deduced, filledSide.deduced);
        if (score > branchScore) {
          branchScore = score;
          branchCell = cell;
          branchOrder =
            filledSide.deduced >= emptySide.deduced
              ? [FILLED, EMPTY]
              : [EMPTY, FILLED];
        }
      }

      if (forcedCell >= 0) {
        grid[forcedCell] = forcedValue;
        if (!this.propagate(grid, forcedCell)) return null;
        continue;
      }

      for (const value of branchOrder) {
        const trial = Int8Array.from(grid);
        trial[branchCell] = value;
        if (!this.propagate(trial, branchCell)) continue;
        const solved = this.search(trial);
        if (solved) return solved;
        if (this.nodes > this.nodeCap) return null;
      }
      return null;
    }
  }

  // Count row/column lines whose runs do not match their clue.
  private badLines(grid: Int8Array): number {
    const { width, height } = this;
    let bad = 0;
    const line = new Int8Array(Math.max(width, height));
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) line[x] = grid[y * width + x];
      if (!sameClues(clueRuns(line.subarray(0, width)), this.rowClues[y])) {
        bad++;
      }
    }
    for (let x = 0; x < width; x++) {
      for (let y = 0; y < height; y++) line[y] = grid[y * width + x];
      if (!sameClues(clueRuns(line.subarray(0, height)), this.colClues[x])) {
        bad++;
      }
    }
    return bad;
  }

  private energyOf(grid: Int8Array): number {
    const { width, height } = this;
    const maxLine = Math.max(width, height);
    const lineCells = new Int8Array(maxLine);
    const lineDelta = new Float64Array(maxLine);
    const scratchF = new Float64Array((maxLine + 1) * 160);
    const scratchB = new Float64Array((maxLine + 1) * 160);
    let total = 0;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) lineCells[x] = grid[y * width + x];
      total += lineFlipDeltas(
        this.rowClues[y],
        lineCells.subarray(0, width),
        lineDelta,
        scratchF,
        scratchB,
      );
    }
    for (let x = 0; x < width; x++) {
      for (let y = 0; y < height; y++) lineCells[y] = grid[y * width + x];
      total += lineFlipDeltas(
        this.colClues[x],
        lineCells.subarray(0, height),
        lineDelta,
        scratchF,
        scratchB,
      );
    }
    return total;
  }

  // One belief-propagation attempt from a seeded random start, with
  // progressive decimation of the most confident cells. Returns a grid
  // satisfying every clue, or null.
  private beliefAttempt(seed: number, base: Int8Array): Int8Array | null {
    const { width, height } = this;
    const area = width * height;
    let filledTotal = 0;
    for (const clues of this.rowClues) {
      for (const block of clues) filledTotal += block;
    }
    const density = filledTotal / area;
    const prior = Math.log((1 - density) / density);

    // Deterministic LCG so restarts differ but runs repeat exactly.
    let rngState = seed >>> 0;
    const rand = () => {
      rngState = (Math.imul(rngState, 1664525) + 1013904223) >>> 0;
      return rngState / 4294967296;
    };
    const rowMsg = new Float64Array(area);
    const colMsg = new Float64Array(area);
    const initScale = process.env.NONO_BP_INIT
      ? Number(process.env.NONO_BP_INIT)
      : 5;
    for (let i = 0; i < area; i++) {
      rowMsg[i] = (rand() - 0.5) * initScale;
      colMsg[i] = (rand() - 0.5) * initScale;
    }
    const fixed = Int8Array.from(base);
    const maxLine = Math.max(width, height);
    const d = new Float64Array(maxLine);
    const out = new Float64Array(maxLine);
    const lineFixed = new Int8Array(maxLine);
    const scratchF = new Float64Array((maxLine + 1) * 160);
    const scratchB = new Float64Array((maxLine + 1) * 160);
    const damping = process.env.NONO_BP_DAMP
      ? Number(process.env.NONO_BP_DAMP)
      : 0.85;
    const clip = 24;

    const sweep = (rows: boolean): boolean => {
      const lines = rows ? height : width;
      const length = rows ? width : height;
      for (let index = 0; index < lines; index++) {
        for (let i = 0; i < length; i++) {
          const cell = rows ? index * width + i : i * width + index;
          d[i] = (rows ? colMsg[cell] : rowMsg[cell]) + prior / 2;
          lineFixed[i] = fixed[cell];
        }
        const clues = rows ? this.rowClues[index] : this.colClues[index];
        const ok = lineMessages(
          clues,
          d.subarray(0, length),
          lineFixed.subarray(0, length),
          out,
          scratchF,
          scratchB,
        );
        if (!ok) return false;
        for (let i = 0; i < length; i++) {
          const cell = rows ? index * width + i : i * width + index;
          const target = rows ? rowMsg : colMsg;
          let message = out[i];
          if (!Number.isFinite(message)) message = message > 0 ? clip : -clip;
          message = Math.max(-clip, Math.min(clip, message));
          target[cell] += damping * (message - target[cell]);
        }
      }
      return true;
    };

    const decode = (): Int8Array => {
      const grid = new Int8Array(area);
      for (let i = 0; i < area; i++) {
        grid[i] =
          fixed[i] !== UNKNOWN
            ? fixed[i]
            : rowMsg[i] + colMsg[i] + prior < 0
              ? FILLED
              : EMPTY;
      }
      return grid;
    };

    // Rounds of message passing; after each round, fix the cells the
    // beliefs are surest about, hardest first, then keep passing.
    const fixFractions = [0, 0.25, 0.5, 0.7, 0.85, 0.95, 1];
    const iterations = process.env.NONO_BP_ITER
      ? Number(process.env.NONO_BP_ITER)
      : 12;
    for (let round = 0; round < fixFractions.length; round++) {
      for (let iter = 0; iter < iterations; iter++) {
        if (!sweep(true) || !sweep(false)) return null;
        if (iter % 8 === 7) {
          const grid = decode();
          if (this.badLines(grid) === 0) return grid;
        }
      }
      const grid = decode();
      this.bpLast = Int8Array.from(grid);
      const bad = this.badLines(grid);
      const energy = this.energyOf(grid);
      if (energy < this.bpBestBad) {
        this.bpBestBad = energy;
        this.bpBest = Int8Array.from(grid);
      }
      if (process.env.NONO_DEBUG) {
        console.error(
          `  bp seed=${seed} round=${round} badLines=${bad} energy=${energy}`,
        );
      }
      if (bad === 0) return grid;
      const confidence: Array<[number, number]> = [];
      for (let i = 0; i < area; i++) {
        if (fixed[i] === UNKNOWN) {
          confidence.push([Math.abs(rowMsg[i] + colMsg[i] + prior), i]);
        }
      }
      confidence.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
      const fixCount = Math.floor(confidence.length * fixFractions[round]);
      for (let k = 0; k < fixCount; k++) {
        const cell = confidence[k][1];
        fixed[cell] = grid[cell];
      }
      // Let propagation veto a bad decimation early.
      const check = Int8Array.from(fixed);
      if (!this.propagate(check, -1)) return null;
      for (let i = 0; i < area; i++) {
        if (check[i] !== UNKNOWN) fixed[i] = check[i];
      }
    }
    const grid = decode();
    return this.badLines(grid) === 0 ? grid : null;
  }

  // WalkSAT-style local search on total line energy (sum over rows and
  // columns of the Hamming distance to the nearest clue-satisfying
  // line). Zero energy is exactly a solution. Flip deltas for the two
  // lines through a cell are maintained incrementally, so a step costs
  // two line DPs plus a scan of one bad line.
  private localSearch(
    start: Int8Array,
    base: Int8Array,
    seed: number,
    stepCap: number,
  ): Int8Array | null {
    const { width, height } = this;
    const area = width * height;
    const grid = Int8Array.from(start);
    for (let i = 0; i < area; i++) {
      if (base[i] !== UNKNOWN) grid[i] = base[i];
      else if (grid[i] === UNKNOWN) grid[i] = EMPTY;
    }
    let rngState = seed >>> 0;
    const rand = () => {
      rngState = (Math.imul(rngState, 1664525) + 1013904223) >>> 0;
      return rngState / 4294967296;
    };
    const maxLine = Math.max(width, height);
    const lineCells = new Int8Array(maxLine);
    const lineDelta = new Float64Array(maxLine);
    const scratchF = new Float64Array((maxLine + 1) * 160);
    const scratchB = new Float64Array((maxLine + 1) * 160);
    const rowDelta = new Float64Array(area);
    const colDelta = new Float64Array(area);
    const rowEnergy = new Float64Array(height);
    const colEnergy = new Float64Array(width);

    const refreshRow = (y: number) => {
      for (let x = 0; x < width; x++) lineCells[x] = grid[y * width + x];
      rowEnergy[y] = lineFlipDeltas(
        this.rowClues[y],
        lineCells.subarray(0, width),
        lineDelta,
        scratchF,
        scratchB,
      );
      for (let x = 0; x < width; x++) rowDelta[y * width + x] = lineDelta[x];
    };
    const refreshCol = (x: number) => {
      for (let y = 0; y < height; y++) lineCells[y] = grid[y * width + x];
      colEnergy[x] = lineFlipDeltas(
        this.colClues[x],
        lineCells.subarray(0, height),
        lineDelta,
        scratchF,
        scratchB,
      );
      for (let y = 0; y < height; y++) colDelta[y * width + x] = lineDelta[y];
    };
    for (let y = 0; y < height; y++) refreshRow(y);
    for (let x = 0; x < width; x++) refreshCol(x);
    let total = 0;
    for (const energy of rowEnergy) total += energy;
    for (const energy of colEnergy) total += energy;
    if (process.env.NONO_DEBUG) {
      console.error(`  local search start energy=${total}`);
    }
    if (total === 0) return grid;

    const tabuUntil = new Int32Array(area);
    // Breakout weights: lines that stay unsatisfied get heavier, so the
    // search eventually pays to fix them instead of orbiting a plateau.
    const rowWeight = new Float64Array(height).fill(1);
    const colWeight = new Float64Array(width).fill(1);
    let bestTotal = total;
    let bestGrid = Int8Array.from(grid);
    let sinceBest = 0;
    for (let step = 1; step <= stepCap; step++) {
      // Pick a random unsatisfied line, then its best flip.
      const badRows: number[] = [];
      const badCols: number[] = [];
      for (let y = 0; y < height; y++) if (rowEnergy[y] > 0) badRows.push(y);
      for (let x = 0; x < width; x++) if (colEnergy[x] > 0) badCols.push(x);
      if (badRows.length + badCols.length === 0) return grid;
      const pickRow =
        badCols.length === 0 ||
        (badRows.length > 0 && rand() < badRows.length / (badRows.length + badCols.length));
      const lineIndex = pickRow
        ? badRows[Math.floor(rand() * badRows.length)]
        : badCols[Math.floor(rand() * badCols.length)];
      const length = pickRow ? width : height;
      let chosen = -1;
      let chosenDelta = Number.POSITIVE_INFINITY;
      const noise = rand() < 0.08;
      for (let i = 0; i < length; i++) {
        const cell = pickRow ? lineIndex * width + i : i * width + lineIndex;
        if (base[cell] !== UNKNOWN) continue;
        const delta =
          rowWeight[Math.floor(cell / width)] * rowDelta[cell] +
          colWeight[cell % width] * colDelta[cell];
        if (noise) {
          if (rand() < 1 / (i + 1)) chosen = cell;
          continue;
        }
        const trueDelta = rowDelta[cell] + colDelta[cell];
        const tabu = tabuUntil[cell] > step && total + trueDelta >= bestTotal;
        if (!tabu && delta < chosenDelta) {
          chosenDelta = delta;
          chosen = cell;
        }
      }
      if (chosen < 0) continue;
      const delta = rowDelta[chosen] + colDelta[chosen];
      grid[chosen] = grid[chosen] === FILLED ? EMPTY : FILLED;
      total += delta;
      tabuUntil[chosen] = step + 7 + Math.floor(rand() * 10);
      refreshRow(Math.floor(chosen / width));
      refreshCol(chosen % width);
      if (total === 0) {
        if (process.env.NONO_DEBUG) {
          console.error(`  local search solved at step=${step}`);
        }
        return grid;
      }
      if (total < bestTotal) {
        bestTotal = total;
        bestGrid = Int8Array.from(grid);
        sinceBest = 0;
      } else if (++sinceBest % 700 === 0) {
        for (let y = 0; y < height; y++) {
          rowWeight[y] =
            rowWeight[y] * 0.99 + (rowEnergy[y] > 0 ? 1 : 0);
        }
        for (let x = 0; x < width; x++) {
          colWeight[x] =
            colWeight[x] * 0.99 + (colEnergy[x] > 0 ? 1 : 0);
        }
        if (sinceBest < 7000) continue;
        // fall through to the restart below
        sinceBest = 7001;
      }
      if (sinceBest > 7000) {
        // Restart from the best board seen, kicked by random flips in
        // unsatisfied lines, rather than wandering a plateau forever.
        grid.set(bestGrid);
        for (let kick = 0; kick < 5; kick++) {
          const cell = Math.floor(rand() * area);
          if (base[cell] === UNKNOWN) {
            grid[cell] = grid[cell] === FILLED ? EMPTY : FILLED;
          }
        }
        for (let y = 0; y < height; y++) refreshRow(y);
        for (let x = 0; x < width; x++) refreshCol(x);
        total = 0;
        for (const energy of rowEnergy) total += energy;
        for (const energy of colEnergy) total += energy;
        sinceBest = 0;
        if (process.env.NONO_DEBUG) {
          console.error(
            `  local search restart step=${step} best=${bestTotal} energy=${total}`,
          );
        }
      }
    }
    if (process.env.NONO_DEBUG) {
      console.error(`  local search exhausted best=${bestTotal}`);
    }
    if (bestTotal < this.lsBestEnergy) {
      this.lsBestEnergy = bestTotal;
      this.lsBest = bestGrid;
    }
    return null;
  }

  // Large-neighbourhood repair of a near miss: trust every cell whose
  // row and column are both satisfied, free the rest, propagate, and
  // finish the remaining free cells with probing search.
  private repair(best: Int8Array, radius: number): Int8Array | null {
    const { width, height } = this;
    const badRow = new Uint8Array(height);
    const badCol = new Uint8Array(width);
    const line = new Int8Array(Math.max(width, height));
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) line[x] = best[y * width + x];
      if (!sameClues(clueRuns(line.subarray(0, width)), this.rowClues[y])) {
        badRow[y] = 1;
      }
    }
    for (let x = 0; x < width; x++) {
      for (let y = 0; y < height; y++) line[y] = best[y * width + x];
      if (!sameClues(clueRuns(line.subarray(0, height)), this.colClues[x])) {
        badCol[x] = 1;
      }
    }
    const freeRow = Uint8Array.from(badRow);
    const freeCol = Uint8Array.from(badCol);
    for (let y = 0; y < height; y++) {
      if (!badRow[y]) continue;
      for (let dy = -radius; dy <= radius; dy++) {
        if (y + dy >= 0 && y + dy < height) freeRow[y + dy] = 1;
      }
    }
    for (let x = 0; x < width; x++) {
      if (!badCol[x]) continue;
      for (let dx = -radius; dx <= radius; dx++) {
        if (x + dx >= 0 && x + dx < width) freeCol[x + dx] = 1;
      }
    }
    const grid = Int8Array.from(best);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        if (freeRow[y] || freeCol[x]) grid[y * width + x] = UNKNOWN;
      }
    }
    if (!this.propagate(grid, -1)) {
      if (process.env.NONO_DEBUG) console.error(`  repair r=${radius}: contradiction`);
      return null;
    }
    let open = 0;
    for (const cell of grid) if (cell === UNKNOWN) open++;
    if (process.env.NONO_DEBUG) {
      console.error(`  repair r=${radius}: open=${open} after propagation`);
    }
    if (open === 0) return grid;
    if (open <= 160) {
      this.nodes = 0;
      const savedCap = this.nodeCap;
      this.nodeCap = 3000;
      const solved = this.search(grid);
      this.nodeCap = savedCap;
      if (solved) return solved;
    }
    // Hand the partially trusted board back through bpBest so the caller
    // can run belief propagation and local search on the freed region.
    this.repairBase = grid;
    return null;
  }

  solve(): Int8Array {
    const grid = new Int8Array(this.width * this.height).fill(UNKNOWN);
    if (!this.propagate(grid, -1)) return grid;
    let open = 0;
    for (const cell of grid) if (cell === UNKNOWN) open++;
    if (process.env.NONO_DEBUG) {
      console.error(`  after propagation: open=${open}`);
    }
    if (open === 0) return grid;
    if (open > 60) {
      const attempts = process.env.NONO_BP_ATTEMPTS
        ? Number(process.env.NONO_BP_ATTEMPTS)
        : 4;
      for (let attempt = 0; attempt < attempts; attempt++) {
        const seed =
          0x9e3779b9 ^ (attempt * 2654435761) ^ (this.width * 131 + this.height);
        const solved = this.beliefAttempt(seed, grid);
        if (solved) return solved;
      }
      const start = this.bpBest ?? grid;
      const stepCap = process.env.NONO_LS_STEPS
        ? Number(process.env.NONO_LS_STEPS)
        : 15000;
      const polished = this.localSearch(
        start,
        grid,
        0x51ab3 ^ (this.width * 977 + this.height),
        stepCap,
      );
      if (polished) return polished;
      if (this.lsBest) {
        for (let radius = 0; radius <= 6; radius++) {
          this.repairBase = null;
          const repaired = this.repair(this.lsBest, radius);
          if (repaired) return repaired;
          if (this.repairBase) {
            const base = this.repairBase;
            const attempt = this.beliefAttempt(
              0x77aa ^ (radius * 40503) ^ (this.width * 131 + this.height),
              base,
            );
            if (attempt) return attempt;
            if (this.bpLast) {
              const polished = this.localSearch(
                this.bpLast,
                base,
                0x51ab3 ^ (radius * 8191),
                Math.floor(stepCap / 3),
              );
              if (polished) return polished;
            }
          }
        }
      }
      // Probing search cannot dent a board this open; return the best
      // complete board found so the instance is at least answered.
      return this.lsBest ?? this.bpBest ?? grid;
    }
    const solved = this.search(grid);
    return solved ?? grid;
  }
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split(/\r?\n/);
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clueLine = (line: string | undefined): number[] => {
    const trimmed = (line ?? "").trim();
    if (trimmed === "" || trimmed === "0") return [];
    return trimmed.split(/\s+/).map(Number);
  };
  const rowClues: number[][] = [];
  const colClues: number[][] = [];
  for (let y = 0; y < height; y++) rowClues.push(clueLine(lines[1 + y]));
  for (let x = 0; x < width; x++) {
    colClues.push(clueLine(lines[1 + height + x]));
  }
  return { width, height, rowClues, colClues };
}

function render(puzzle: Puzzle, grid: Int8Array): string {
  const rows: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = "";
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? "#" : ".";
    }
    rows.push(row);
  }
  return rows.join("\n") + "\n";
}

function main(): void {
  const inputRoot =
    process.env.MAKEFUN_INPUT_DIR ?? process.env.NONO_INPUT ?? "/input";
  const outputRoot =
    process.env.MAKEFUN_OUTPUT_DIR ?? process.env.NONO_OUTPUT ?? "/output";
  const ids = Array.from(
    { length: 10 },
    (_, i) => `i${String(i + 1).padStart(3, "0")}`,
  );
  const jobs = ids.map((id) => {
    const puzzle = parsePuzzle(
      readFileSync(join(inputRoot, id, "puzzle.txt"), "utf8"),
    );
    return { id, puzzle, area: puzzle.width * puzzle.height };
  });
  // Small boards first: they finish fast and bank their answers even if a
  // large board eats its whole node budget.
  jobs.sort((a, b) => a.area - b.area || (a.id < b.id ? -1 : 1));
  for (const job of jobs) {
    const nodeCap = process.env.NONO_MAX_NODES
      ? Number(process.env.NONO_MAX_NODES)
      : job.area <= 900
        ? 4000
        : job.area <= 2600
          ? 6000
          : 9000;
    const solver = new Solver(job.puzzle, nodeCap);
    const grid = solver.solve();
    const outDir = join(outputRoot, job.id);
    mkdirSync(outDir, { recursive: true });
    writeFileSync(join(outDir, "solution.txt"), render(job.puzzle, grid));
    if (process.env.NONO_DEBUG) {
      let open = 0;
      for (const cell of grid) if (cell === UNKNOWN) open++;
      console.error(
        `${job.id} ${job.puzzle.width}x${job.puzzle.height} nodes=${solver.nodes} open=${open}`,
      );
    }
  }
}

main();
