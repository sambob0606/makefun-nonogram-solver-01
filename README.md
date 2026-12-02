# Nonogram Solver

[![make.fun bounty](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/sambob0606/makefun-nonogram-solver-01/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/sambob0606/makefun-nonogram-solver-01/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A nonogram solver for make.fun's "Build the best nonogram solver" bounty,
written as a single Node program (`main.ts`, no dependencies).

How it works:

- Exact line propagation: a dynamic program over each clue's block
  placements settles every cell all placements agree on, repeated over rows
  and columns to a fixed point.
- Probing: each unknown cell is tried both ways under propagation; a value
  that contradicts is ruled out and cells both trials agree on are settled.
- Depth-first search over the remaining cells, branching on a cell of a
  most-constrained line.
- For large puzzles, belief propagation over the row/column factors with
  decimation: cells the beliefs are sure of are fixed, exact propagation
  and probing validate the result, and the search branches when a batch
  leads to a contradiction.

All limits count line solves, never the clock, so two runs on the same
input write the same bytes.

Run locally:

```sh
MAKEFUN_INPUT_DIR=<input dir> MAKEFUN_OUTPUT_DIR=<output dir> node main.ts
```

Each instance `<id>` is read from `<input dir>/<id>/puzzle.txt` and answered
at `<output dir>/<id>/solution.txt`.
