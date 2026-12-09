# genesis-analysis

Counters and power for each GPU kernel and annotated function, read from a dftracer genesis file.

It takes a dftracer run in three steps.

1. The raw run: one folder for each PAPI set, with the app traces and the `dftracer_service` traces.
2. The compacted run: `dftracer_split` joins the traces into equal chunks.
3. The genesis file: `dftracer_genesis_gen_dist` writes, for each call path, its time and the counters and power credited to it.

A notebook then reads the genesis file with the dftracer-utils `TraceViewer` and `DataFrame` and shows tables and plots.

## Install

You need [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer, on Linux or macOS.

```bash
git clone https://github.com/rayandrew/genesis-analysis.git
cd genesis-analysis
uv sync
```

The genesis step needs a dftracer-utils build that reads Variorum power records and names a PAPI set by its rocp_sdk counters.
dftracer-utils 0.0.14 skips such a run with `unknown host counter category cpu`.
Put that build's `bin` folder on `PATH` for the step below.

## Quickstart

Make the genesis file of the XSBench run on tuolumne (one MI300A node, 5 PAPI sets).

```bash
scripts/build_genesis.sh /p/lustre5/sinurat1/xsbench-1ms-sets/event_small_hash/nodes_1/ppn_1_agents/raw \
    data/xsbench xsbench tuolumne gpu_event_small_hash 1 1
```

```text
Verification: PASSED - all events present in output
Wrote 5 run(s) to data/xsbench/genesis.pfw.gz, skipped 0
```

Then open [`notebooks/xsbench_genesis.ipynb`](notebooks/xsbench_genesis.ipynb).
It shows the time, the counters and the power of each kernel and function.
Set `GENESIS_FILE` to read another genesis file.

```bash
uv run --with jupyterlab jupyter lab notebooks/xsbench_genesis.ipynb
```

## Tests

```bash
uv run pytest
```

## Older tutorials

The 13 tutorials on the genesis sweep of AMG and miniFE are at the tag [`v0-amg-tutorials`](https://github.com/rayandrew/genesis-analysis/tree/v0-amg-tutorials).
