"""Tables over raw dftracer traces: kernel launches from an app trace and
Variorum power samples from a ``dftracer_service`` trace.

Trace ``ts`` is in microseconds since the Unix epoch.
"""

from pathlib import Path

from dftracer.utils import DataFrame, TraceViewer, col

SIZE_KEYS = ["grid_x", "grid_y", "grid_z", "workgroup_x", "workgroup_y", "workgroup_z"]
POWER_CATS = ["node", "cpu", "gpu", "memory", "network"]


def dispatches(path: str | Path) -> DataFrame:
    """The ``KERNEL_DISPATCH`` records of an app trace: name, ts, dur,
    dispatch_id and the launch size."""
    k = TraceViewer(str(path)).filter(col("cat") == "KERNEL_DISPATCH").collect()
    k = k.rename(columns={f"args.{c}": c for c in ["dispatch_id"] + SIZE_KEYS})
    return k[["name", "ts", "dur", "dispatch_id"] + SIZE_KEYS]


def missing_ids(launches: DataFrame) -> list[int]:
    """Dispatch ids from 1 to the largest one that have no record."""
    ids = set(launches["dispatch_id"].to_list())
    return [i for i in range(1, max(ids) + 1) if i not in ids]


def kernel_phase(launches: DataFrame) -> tuple[int, int]:
    """Start of the first kernel and end of the last one, in microseconds."""
    ends = launches["ts"] + launches["dur"]
    return min(launches["ts"].to_list()), max(ends.to_list())


def launch_sizes(launches: DataFrame) -> DataFrame:
    """Launch count of each kernel name and launch size."""
    t = launches.groupby(["name"] + SIZE_KEYS).agg({"dispatch_id": "count"})
    return t.rename(columns={"dispatch_id": "launches"})


def power(path: str | Path) -> DataFrame:
    """Every Variorum power sample of a service trace, one row per sensor:
    ts, sensor (such as ``gpu.socket_3.GPU_3`` or ``node.total``) and watts."""
    p = (
        TraceViewer(str(path))
        .filter((col("name") == "power") & col("cat").is_in(POWER_CATS))
        .collect()
    )
    rows = []
    for record in p.to_dicts():
        for key, value in record.items():
            if not key.startswith("args.") or value is None:
                continue
            sensor = key.removeprefix("args.")
            if sensor.startswith("num_"):
                continue
            rows.append(
                {
                    "ts": record["ts"],
                    "sensor": f"{record['cat']}.{sensor}",
                    "watts": float(value),
                }
            )
    return DataFrame.from_records(rows)
