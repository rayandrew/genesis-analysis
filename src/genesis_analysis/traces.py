"""Tables over raw dftracer traces: kernel launches from an app trace, the
run record of the ``runwrap`` wrapper and the Variorum power and amdgpu
temperature samples of a ``dftracer_service`` trace.

Trace ``ts`` is in microseconds since the Unix epoch.
"""

from pathlib import Path

from dftracer.utils import DataFrame, TraceViewer, col

SIZE_KEYS = ["grid_x", "grid_y", "grid_z", "workgroup_x", "workgroup_y", "workgroup_z"]
SAMPLE_CATS = ["node", "cpu", "gpu", "memory", "network"]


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


def run_event(path: str | Path, name: str = "laghos_run") -> dict:
    """The one run record of a wrapper trace: ts, dur and its args without
    the ``args.`` prefix. A ``<key>_text`` arg holds the exact digits of a
    number that dftracer writes with 6 significant digits, so it replaces
    ``<key>`` here."""
    found = TraceViewer(str(path)).filter(col("name") == name).collect().to_dicts()
    if len(found) != 1:
        raise ValueError(f"{path}: {len(found)} {name} records, expected 1")
    event = {"ts": found[0]["ts"], "dur": found[0]["dur"]}
    for key, value in found[0].items():
        if key.startswith("args."):
            event[key.removeprefix("args.")] = value
    for key in [k for k in event if k.endswith("_text")]:
        try:
            value = float(event[key])
        except (TypeError, ValueError):
            continue
        event[key.removesuffix("_text")] = value
        del event[key]
    return event


def samples(path: str | Path, name: str) -> DataFrame:
    """Every sample of the service records called ``name`` (``power`` or
    ``temperature``), one row per sensor: ts, sensor (such as
    ``gpu.socket_3.GPU_3`` or ``gpu.socket_3.GPU_3.junction``) and value."""
    p = (
        TraceViewer(str(path))
        .filter((col("name") == name) & col("cat").is_in(SAMPLE_CATS))
        .collect()
    )
    rows = []
    for record in p.to_dicts():
        for key, value in record.items():
            sensor = key.removeprefix("args.")
            if (
                sensor == key
                or sensor.startswith("num_")
                or isinstance(value, (str, bool))
                or value is None
            ):
                continue
            rows.append(
                {
                    "ts": record["ts"],
                    "sensor": f"{record['cat']}.{sensor}",
                    "value": float(value),
                }
            )
    return DataFrame.from_records(rows)


def power(path: str | Path) -> DataFrame:
    """Variorum power samples in watts: ts, sensor and watts."""
    return samples(path, "power").rename(columns={"value": "watts"})


def temperature(path: str | Path) -> DataFrame:
    """amdgpu temperature samples in degrees C: ts, sensor and celsius."""
    return samples(path, "temperature").rename(columns={"value": "celsius"})
