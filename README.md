# Nonogram solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/cryptononim-ai/nonogram-solver-oni/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/cryptononim-ai/nonogram-solver-oni/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A deterministic Node 22 program (`main.ts`, no dependencies) that solves
the ten nonograms of a make.fun set in one run.

## How it works

- Each row and column clue is compiled into a small automaton whose
  states are (block index, current block run). A forward/backward pass
  over the line finds every value each cell can still take across all
  legal block placements, so any cell with a single surviving value is
  forced. Lines are re-queued whenever a perpendicular line changes a
  cell, until the board reaches a fixpoint.
- Small boards finish with probing search: the most constrained unknown
  cells are tried both ways on a copy and propagated; a value that
  contradicts forces its opposite, otherwise the cell whose two sides
  deduce the most becomes the branch point.
- Dense large boards barely move under propagation, so they go through
  min-sum belief propagation between row and column factors (the same
  automaton DP, now carrying costs), with progressive decimation of the
  most confident cells, from several seeded restarts.
- The best decoded board is polished by WalkSAT-style local search on
  total line energy — the sum over rows and columns of the Hamming
  distance to the nearest clue-satisfying line, with flip deltas
  maintained incrementally and breakout weights on stubborn lines.
- A near miss gets large-neighbourhood repair: cells whose row and
  column are both satisfied are trusted, the rest are freed (with a
  widening radius), propagated, and finished by search or another
  belief-propagation round on the freed region.
- Budgets are counted in search nodes and steps rather than seconds,
  and boards are attempted smallest first, so the output bytes are
  identical on every run.

## Input and output

Reads `/input/i001` … `/input/i010/puzzle.txt` (width, height, then row
clues top to bottom and column clues left to right) and writes
`/output/<id>/solution.txt` as `#` / `.` rows. `NONO_INPUT` and
`NONO_OUTPUT` override the roots for local testing; `NONO_DEBUG=1`
prints per-board node counts to stderr.
