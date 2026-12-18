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

## Laghos with GPU counters for each launch

[`notebooks/laghos_genesis.ipynb`](notebooks/laghos_genesis.ipynb) reads a Laghos run on tuolumne (Sedov, one rank) that has a time run, a CPU PAPI run, 5 GPU counter passes from dftracer's HIP counter mode and 10 timing runs next to 10 runs with no tool, all in one job on one node.
Every measurement of the Laghos runs comes from a dftracer trace, and so do the counters and power of the Mneme replays in the last section.
The other inputs are the MI300A peak rates from AMD, Mneme's record list, record checks and loop times and the `rocprofv3` counters of the same replays, which the notebook compares with dftracer.
`genesis/genesis.pfw.gz` holds the time, CPU and GPU counter runs, made with dftracer-utils 21214b4 (llnl-asr/dftracer-utils#175), which keys each record by call path and category.
`raw/<run>/` holds the app trace, the `dftracer_service` trace with power and GPU temperature and a wrapper trace with the wall time and the times Laghos printed, which the notebook reads through `genesis_analysis.traces`.
`mneme/` holds single-kernel replays of the top 7 kernels with [Mneme](https://github.com/Olympus-HPC/Mneme): the dftracer traces of the counter passes (`stage4/`), the `dftracer_service` trace of the power loops, Mneme's record list and checks, the tables and the scripts.
The run folder has a README and the job scripts.
Copy the inputs into `data/laghos-0ab9d3e/` (about 2.5 GB, without the app traces of the GPU passes, which the notebook does not read):

```bash
d=/usr/workspace/genesis-wisdom/dftracer-traces/ray/laghos/tuolumne/sedov_p1_dim3_rs2_tf015_pa/nodes_1/ppn_1/2026-12-17-0ab9d3e
rsync -a --exclude 'gpu_*/laghos_*' tuolumne:$d/ data/laghos-0ab9d3e/
uv run --with jupyterlab jupyter lab notebooks/laghos_genesis.ipynb
```

## Tests

```bash
uv run pytest
```

## Older tutorials

The 13 tutorials on the genesis sweep of AMG and miniFE are at the tag [`v0-amg-tutorials`](https://github.com/rayandrew/genesis-analysis/tree/v0-amg-tutorials).
