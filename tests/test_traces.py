import gzip
import json

import pytest

from genesis_analysis import traces as t


def dispatch(i, name, ts, dur, grid=256, group=64):
    return {
        "id": i,
        "name": name,
        "cat": "KERNEL_DISPATCH",
        "type": 4,
        "pid": 1,
        "tid": 1,
        "ts": ts,
        "dur": dur,
        "ph": 1,
        "args": {
            "dispatch_id": i,
            "kernel_id": 1,
            "grid_x": grid,
            "grid_y": 1,
            "grid_z": 1,
            "workgroup_x": group,
            "workgroup_y": 1,
            "workgroup_z": 1,
        },
    }


def write(path, records):
    with gzip.open(path, "wt") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return path


@pytest.fixture
def app_trace(tmp_path):
    return write(
        tmp_path / "app.pfw.gz",
        [
            dispatch(1, "a", 100, 5),
            dispatch(2, "b", 110, 3),
            dispatch(4, "a", 120, 5, grid=512),
            dispatch(5, "a", 130, 20),
            {
                "name": "hipLaunchKernel",
                "cat": "HIP_RUNTIME_API",
                "ts": 90,
                "dur": 2,
                "ph": 1,
                "args": {},
            },
        ],
    )


def test_dispatches_keep_only_kernel_records(app_trace):
    k = t.dispatches(app_trace)
    assert sorted(k["dispatch_id"].to_list()) == [1, 2, 4, 5]
    assert set(k["name"].to_list()) == {"a", "b"}


def test_missing_ids_and_phase(app_trace):
    k = t.dispatches(app_trace)
    assert t.missing_ids(k) == [3]
    assert t.kernel_phase(k) == (100, 150)


def test_launch_sizes_count_each_size(app_trace):
    sizes = t.launch_sizes(t.dispatches(app_trace))
    rows = {(r["name"], r["grid_x"]): r["launches"] for r in sizes.to_dicts()}
    assert rows == {("a", 256): 2, ("a", 512): 1, ("b", 256): 1}


def test_power_one_row_per_sensor(tmp_path):
    path = write(
        tmp_path / "service.pfw.gz",
        [
            {
                "name": "power",
                "cat": "gpu",
                "type": 13,
                "ts": 1000,
                "ph": 2,
                "args": {"socket_0.GPU_0": 130, "num_gpus_per_socket": 1},
            },
            {
                "name": "power",
                "cat": "node",
                "type": 13,
                "ts": 1000,
                "ph": 2,
                "args": {"total": 460.5},
            },
            {
                "name": "cpu",
                "cat": "sys",
                "type": 7,
                "ts": 1000,
                "ph": 2,
                "args": {"user_pct": 3.0},
            },
        ],
    )
    p = t.power(path)
    rows = sorted((r["sensor"], r["watts"]) for r in p.to_dicts())
    assert rows == [("gpu.socket_0.GPU_0", 130.0), ("node.total", 460.5)]
