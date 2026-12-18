"""Tables over a genesis file from dftracer_genesis_gen_dist.

A genesis file holds one ``run`` record per PAPI set, one ``func`` record per
call path and category and one ``counter`` record per call path, category and
metric. Each PAPI set is
a separate execution, so a counter of a call path comes from the sets that
measured it and is averaged over them.
"""

import gzip
import html
import json
from pathlib import Path

from dftracer.utils import DataFrame, TraceViewer, col

KERNEL_CATS = ["KERNEL_DISPATCH"]
FUNCTION_CATS = ["C_APP", "CPP_APP"]
# Variorum's "other" family holds readings that are not watts.
POWER_PREFIXES = tuple(
    f"{family}.power." for family in ("node", "cpu", "gpu", "memory", "network")
)

# rocp_sdk level counters read how much is in flight now, and
# SQ_ACCUM_PREV_HIRES sums one of them, so the sum of their changes over a
# window is not a count. TCC_*_LEVEL_sum counters do add up, so they stay.
NO_TOTAL_MARKS = (
    "SQ_LEVEL_WAVES",
    "SQ_INST_LEVEL_",
    "SQ_IFETCH_LEVEL",
    "SQ_ACCUM_PREV",
)


def run_keys(path: str | Path) -> DataFrame:
    """One row per run with its keys: run, app, system, unique_input, nodes,
    ppn and papi_set.

    dftracer-utils 0.0.14 does not return ``run`` records from a scan, so this
    reads their lines directly. They are few.
    """
    keys = ("run", "app", "system", "unique_input", "nodes", "ppn", "papi_set")
    rows = []
    with gzip.open(path, "rt") as f:
        for line in f:
            if '"gtype":"run"' in line:
                r = json.loads(line)
                rows.append({k: r.get(k) for k in keys})
    return DataFrame.from_records(rows)


def load(path: str | Path) -> tuple[DataFrame, DataFrame]:
    """The ``func`` and ``counter`` records of a genesis file."""
    tv = TraceViewer(str(path))
    funcs = tv.filter(col("gtype") == "func").collect()
    counters = tv.filter(col("gtype") == "counter").collect()
    return funcs, counters


def calls(funcs: DataFrame, cats: list[str]) -> DataFrame:
    """Calls and time of each call name of the categories in one run, averaged
    over the runs."""
    k = funcs[funcs["cat"].isin(cats)]
    per_run = k.groupby(["name", "run"]).agg({"count": "sum", "dur.sum": "sum"})
    t = per_run.groupby("name").agg(
        {"count": "mean", "dur.sum": "mean", "run": "count"}
    )
    t = t.rename(columns={"count": "calls", "dur.sum": "time_us", "run": "runs"})
    t = t.with_columns(us_per_call=t["time_us"] / t["calls"])
    return t.sort_values("time_us", ascending=False)


def _of(counters: DataFrame, names: list[str], cats: list[str] | None):
    """Rows of the named calls, and of the categories when ``cats`` is given.
    A host call and a kernel can share a name, so a genesis file that keys
    records by (path, cat) needs ``cats`` to keep them apart."""
    keep = counters["name"].isin(names)
    if cats is None:
        return keep
    if "cat" not in counters.columns:
        raise ValueError("cats needs counter records with a cat field")
    return keep & counters["cat"].isin(cats)


def counters_of(
    counters: DataFrame, names: list[str], cats: list[str] | None = None
) -> DataFrame:
    """Each PAPI counter (CPU or rocp_sdk GPU) of the named calls: the total over
    a run, averaged over the runs whose PAPI set measured it. Counters with no
    total (``NO_TOTAL_MARKS``) are left out."""
    keep = (counters["scope"] == "pid") & _of(counters, names, cats)
    for mark in NO_TOTAL_MARKS:
        keep = keep & (counters["metric"].str_count(mark) == 0)
    c = counters[keep]
    per_run = c.groupby(["name", "metric", "run"]).agg({"v.sum": "sum"})
    t = per_run.groupby(["name", "metric"]).agg({"v.sum": "mean", "run": "count"})
    return t.rename(columns={"v.sum": "total", "run": "runs"})


def _gauges(
    counters: DataFrame,
    names: list[str],
    prefixes: tuple[str, ...],
    cats: list[str] | None,
) -> DataFrame:
    p = counters[
        _of(counters, names, cats)
        & (counters["scope"] == "host")
        & (counters["kind"] == "gauge")
    ]
    keep = p["metric"].str_starts_with(prefixes[0])
    for prefix in prefixes[1:]:
        keep = keep | p["metric"].str_starts_with(prefix)
    # A call has one record per call path, so weight each path by its count;
    # a plain mean lets a path with 1 launch count as much as one with 100,000.
    p = p[keep]
    if "v.avg" not in p.columns or "v.n" not in p.columns:
        raise ValueError("gauge records need v.avg and v.n")
    p = p.with_columns(weighted=p["v.avg"] * p["v.n"])
    p = p[["name", "metric", "run", "weighted", "v.n"]].drop_nulls()
    p = p[p["v.n"] > 0]
    per_run = p.groupby(["name", "metric", "run"]).agg(
        {"weighted": "sum", "v.n": "sum"}
    )
    per_run = per_run.with_columns(**{"v.avg": per_run["weighted"] / per_run["v.n"]})
    return per_run.groupby(["name", "metric"]).agg({"v.avg": "mean", "run": "count"})


def power(
    counters: DataFrame, names: list[str], cats: list[str] | None = None
) -> DataFrame:
    """Mean power in watts of each Variorum sensor while the named calls
    ran: the mean over the call paths of a run, weighted by each path's
    sample count, then the mean over the runs that have it (``runs``)."""
    t = _gauges(counters, names, POWER_PREFIXES, cats)
    return t.rename(columns={"v.avg": "watts", "run": "runs"})


def temperature(
    counters: DataFrame, names: list[str], cats: list[str] | None = None
) -> DataFrame:
    """Mean amdgpu temperature in degrees C of each GPU sensor while the named
    call paths ran, averaged as in ``power``."""
    t = _gauges(counters, names, ("gpu.temperature.",), cats)
    return t.rename(columns={"v.avg": "celsius", "run": "runs"})


def show(frame: DataFrame, digits: int = 4) -> str:
    """An HTML table of the frame for a notebook, with floats to ``digits``
    significant digits. DataFrame.to_html needs pandas."""

    def cell(v):
        return f"{v:.{digits}g}" if isinstance(v, float) else html.escape(str(v))

    head = "".join(f"<th>{html.escape(c)}</th>" for c in frame.columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{cell(v)}</td>" for v in row) + "</tr>"
        for row in frame.rows()
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
