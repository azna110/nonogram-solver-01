# Nonogram solver — propagation, probing and backtracking search

A nonogram (paint-by-numbers) solver written from scratch for make.fun's
"Build the best nonogram solver, 2 December 2026" bounty ($150 in USDC).

## How it works

- **Line solving (DP):** each row and column is analysed with two DP tables
  (prefix/suffix placement fits). From them every cell's forced value follows:
  a cell that can be empty in no placement is filled, one that can be filled
  in no placement is empty, and a line with no placement at all is a
  contradiction. The tables were checked against brute-force enumeration on
  thousands of random lines.
- **Propagation:** a worklist re-solves only the lines touching a changed
  cell, until a fixpoint.
- **Probing (lookahead-1):** when propagation stalls, each candidate cell is
  tried both ways with propagation; a value that contradicts forces the
  other value.
- **Backtracking search:** branches on the placements of the line with the
  fewest consistent placements (counted by a capped DP count); if every line
  still has many placements, it branches on a single cell. Branch order is
  deterministic.
- **Work budget, never the clock:** work is budgeted by counting elementary
  DP work, so two runs are byte-identical. The budget is shared across the
  whole set of 10 puzzles. If the budget runs out, a puzzle is still answered
  with a format-valid grid so the entry stays passed.

## Practice result

Practice set (kit): **600,000 / 1,000,000 (6/10 puzzles solved)** in ~17 s
for the whole set — 3× the house baseline line-guess 1.0.0 (200,000).

## Run

```sh
node main.ts
```

Reads `/input/<id>/puzzle.txt` (or `$MAKEFUN_INPUT_DIR`) and writes
`/output/<id>/solution.txt` (or `$MAKEFUN_OUTPUT_DIR`) for every instance.

## License

MIT — see LICENSE.
