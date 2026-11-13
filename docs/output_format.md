# LO/NLO Binary Search History (Version 2)

`one_level.out` and `two_level.out` write `<output_prefix>.bin`. Optimizer
calculations, acceptance decisions, best-tree tracking, and existing tree saves
retain their original precision and behavior. Only the trajectory's cost,
weight, and time are rounded to IEEE-754 float32. Other drivers retain their
existing output formats.

## Trajectory Records

All values are little-endian without padding:

| Field | Type | Meaning |
| --- | --- | --- |
| `attempt` | uint32 | Actual cumulative candidate attempts within this run/component, not the row number |
| `cost_log10` | float32 | Current full-tree contraction cost after acceptance/rejection |
| `weight_log10` | float32 | Weight of the current tree |
| `elapsed_s` | float32 | Cumulative optimization time within the restart |
| `accepted` | uint8 | Whether this attempt was accepted (0 or 1) |

An LO record occupies **17 bytes** (`<IfffB`). NLO appends:

| Field | Type | Meaning |
| --- | --- | --- |
| `window` | uint32 | Window-selection round; zero for the initial record |
| `other_cost_log10` | float32 | Previous cost if accepted; proposed cost if rejected |

An NLO record occupies **25 bytes** (`<IfffBIf`). Its before/proposed costs are:

```python
before = other_cost if accepted else current_cost
proposed = current_cost if accepted else other_cost
```

There are **no best-related fields in trajectory records**. The default is to
record every attempt. Set `log_interval_steps i N` to sample every N attempts;
`log_interval_s d S` additionally imposes a minimum time between samples.
The initial and final states are always recorded. Sampling does not change
optimization, best tracking, or checkpoint frequency. Attempts may therefore
have gaps. Rejected attempts are still counted. A saved acceptance flag refers
only to that attempt, not to the skipped interval. Window-local trial numbers
cannot in general be reconstructed from a sampled history and are not returned.

## Latest Best

`<output_prefix>.best.tsv` contains a header and **one numeric best record**:

`run`, `component`, `best_attempt`, `best_cost_log10`, `best_weight_log10`, `best_elapsed_s`.

`best_attempt` is the attempt at which the best was encountered; `best_elapsed_s`
is its time, not the time the file was written. This file does not contain the
current attempt count. Best values are tracked on every update in full precision,
including updates omitted by sampling. The file is atomically replaced when
dirty at periodic flushes (once per second of progress), checkpoints, and
completion. It adds **no tree saves**. The original periodic checkpoints and
final tree output remain unchanged. Across restarts/components, `run` and
`component` identify where the best full-tree state was encountered.

A cumulative minimum of sampled, float32 trajectory values is only a sampled
best curve. The separate best record retains the actual full-precision best.

## Container and Reading

The 24-byte file header is `<8sIIII`: magic `NSTLOG2\0`, version 2, kind
(1 = LO, 2 = NLO), `optimizer_trial` (0 for LO or unknown), reserved 0.
Each block has `<IIII`: run, component, first attempt, record count, followed by
1 to 256 records. Attempt numbers must start at zero in each scope and strictly
increase; they need not be consecutive. Readers reject truncated blocks.
Version 1 is rejected rather than silently interpreted as this layout.

```sh
python tools/search_history.py result/lo.bin
python tools/search_history.py result/nlo.bin --csv /tmp/nlo.csv
```

The default prints a compact summary, including the separate best file when
present. Import `iter_records(path)` and `read_best(path)` for analysis without
recreating CSVs. `step` is a compatibility alias for the explicit `attempt` in
the Python reader and C++ CSV exporter; it is not a row index.

## Migrating Existing Completed CSVs

```sh
search_history.out convert input.csv output.bin --trials 5 --expected-attempt 30000 --delete-source
```

The converter writes a temporary binary, flushes it to disk, and reads it back
to compare every retained field with the float32-rounded CSV values. The latest
best and its encounter time are recovered from the original full-precision CSV,
written to `output.best.tsv`, and read back for verification. Both outputs are
published durably without overwriting other files before the CSV is deleted.
The source must remain unchanged. On any validation failure, it is retained.
`verify input.csv output.bin --delete-source` resumes after an interrupted
publication. Existing trees, checkpoints, options, and `result.json` are not
modified. One copy of this description per experiment is sufficient.
