import gzip
import json

import pytest
from dftracer.utils import DataFrame

from genesis_analysis import genesis as g

KERNEL = "_Z6lookupv"


def func(run, name, cat, count, dur_sum):
    return {
        "gtype": "func",
        "run": run,
        "path": name,
        "name": name,
        "cat": cat,
        "depth": 0,
        "ts": 0,
        "count": count,
        "dur": {"min": 1.0, "max": 1.0, "sum": dur_sum, "avg": 1.0, "p50": 1.0},
    }


def counter(run, name, metric, scope, kind, **v):
    return {
        "gtype": "counter",
        "run": run,
        "path": name,
        "name": name,
        "metric": metric,
        "scope": scope,
        "kind": kind,
        "v": {"n": 1, "min": 0.0, "max": 0.0, "sum": 0.0, "avg": 0.0} | v,
    }


@pytest.fixture
def genesis_file(tmp_path):
    records = [
        func("r1", KERNEL, "KERNEL_DISPATCH", 1, 60.0),
        func("r1", KERNEL, "KERNEL_DISPATCH", 1, 40.0) | {"path": "main;" + KERNEL},
        func("r2", KERNEL, "KERNEL_DISPATCH", 2, 300.0),
        func("r1", "main", "CPP_APP", 1, 1000.0),
        func("r1", "read", "POSIX", 5, 10.0),
        counter("r1", KERNEL, "PAPI_TOT_CYC", "pid", "delta", sum=10.0),
        counter("r1", KERNEL, "PAPI_TOT_CYC", "pid", "delta", sum=4.0)
        | {"path": "main;" + KERNEL},
        counter("r2", KERNEL, "PAPI_TOT_CYC", "pid", "delta", sum=30.0),
        counter("r1", KERNEL, "rocp_sdk:::SQ_WAVES:device=0", "pid", "delta", sum=7.0),
        counter(
            "r1",
            KERNEL,
            "rocp_sdk:::TCC_EA0_RDREQ_LEVEL_sum:device=0",
            "pid",
            "delta",
            sum=6.0,
        ),
        counter(
            "r1", KERNEL, "rocp_sdk:::SQ_LEVEL_WAVES:device=0", "pid", "delta", sum=-5.0
        ),
        counter(
            "r1", KERNEL, "rocp_sdk:::SQ_IFETCH_LEVEL:device=0", "pid", "delta", sum=3.0
        ),
        counter(
            "r1",
            KERNEL,
            "rocp_sdk:::SQ_INST_LEVEL_VMEM:device=0",
            "pid",
            "delta",
            sum=-2.0,
        ),
        counter(
            "r1",
            KERNEL,
            "rocp_sdk:::SQ_ACCUM_PREV_HIRES:device=0",
            "pid",
            "delta",
            sum=8.0,
        ),
        counter("r1", KERNEL, "net-lo.bytes_sent", "host", "delta", sum=99.0),
        counter("r1", KERNEL, "node.power.total", "host", "gauge", avg=400.0),
        counter("r1", KERNEL, "node.power.total", "host", "gauge", avg=300.0)
        | {"path": "main;" + KERNEL},
        counter("r1", KERNEL, "other.power.flags", "host", "gauge", avg=1.0),
        counter("r2", KERNEL, "node.power.total", "host", "gauge", avg=500.0),
        counter("r1", KERNEL, "gpu.power.socket_0.GPU_0", "host", "gauge", avg=90.0),
        counter("r1", KERNEL, "cpu.user_pct", "host", "gauge", avg=50.0),
        counter("r1", KERNEL, "memory.power.socket_0", "host", "gauge", avg=20.0),
        counter("r1", KERNEL, "node.power.energy", "host", "delta", avg=9.0),
    ]
    runs = [
        {"gtype": "run", "run": r, "app": "xs", "nodes": 1, "ppn": 1, "papi_set": s}
        for r, s in [("r1", "A"), ("r2", "B")]
    ]
    path = tmp_path / "genesis.pfw.gz"
    with gzip.open(path, "wt") as f:
        for r in records + runs:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    return path


def test_run_keys_reads_every_run(genesis_file):
    keys = g.run_keys(genesis_file)
    assert keys["run"].to_list() == ["r1", "r2"]
    assert keys["papi_set"].to_list() == ["A", "B"]


def test_calls_average_each_run(genesis_file):
    funcs, _ = g.load(genesis_file)
    k = g.calls(funcs, g.KERNEL_CATS)
    assert k["name"].to_list() == [KERNEL]
    assert k["calls"].to_list() == [2.0]
    assert k["time_us"].to_list() == [200.0]
    assert k["runs"].to_list() == [2]
    assert k["us_per_call"].to_list() == [100.0]
    assert g.calls(funcs, g.FUNCTION_CATS)["name"].to_list() == ["main"]


def test_counters_keep_process_totals_only(genesis_file):
    _, counters = g.load(genesis_file)
    c = g.counters_of(counters, [KERNEL]).sort_values("metric")
    assert c["metric"].to_list() == [
        "PAPI_TOT_CYC",
        "rocp_sdk:::SQ_WAVES:device=0",
        "rocp_sdk:::TCC_EA0_RDREQ_LEVEL_sum:device=0",
    ]
    assert c["total"].to_list() == [22.0, 7.0, 6.0]
    assert c["runs"].to_list() == [2, 1, 1]


def test_power_keeps_power_sensors_only(genesis_file):
    _, counters = g.load(genesis_file)
    p = g.power(counters, [KERNEL]).sort_values("metric")
    assert p["metric"].to_list() == [
        "gpu.power.socket_0.GPU_0",
        "memory.power.socket_0",
        "node.power.total",
    ]
    assert p["watts"].to_list() == [90.0, 20.0, 425.0]
    assert p["runs"].to_list() == [1, 1, 2]


def test_show_escapes_and_rounds():
    out = g.show(DataFrame.from_records([{"name": "<k>", "v": 1.23456, "n": 3}]))
    assert "<th>name</th><th>v</th><th>n</th>" in out
    assert "<td>&lt;k&gt;</td><td>1.235</td><td>3</td>" in out


def test_cats_keep_a_kernel_apart_from_a_host_call(tmp_path):
    records = [
        counter("r1", KERNEL, "PAPI_TOT_CYC", "pid", "delta", sum=10.0)
        | {"cat": "KERNEL_DISPATCH"},
        counter("r1", KERNEL, "PAPI_TOT_CYC", "pid", "delta", sum=99.0)
        | {"cat": "HIP_RUNTIME_API"},
        counter("r1", KERNEL, "node.power.total", "host", "gauge", avg=400.0)
        | {"cat": "KERNEL_DISPATCH"},
        counter("r1", KERNEL, "node.power.total", "host", "gauge", avg=100.0)
        | {"cat": "HIP_RUNTIME_API"},
        counter(
            "r1",
            KERNEL,
            "gpu.temperature.socket_0.GPU_0.junction",
            "host",
            "gauge",
            avg=47.0,
        )
        | {"cat": "KERNEL_DISPATCH"},
        counter(
            "r1",
            KERNEL,
            "gpu.temperature.socket_0.GPU_0.junction",
            "host",
            "gauge",
            avg=40.0,
        )
        | {"cat": "HIP_RUNTIME_API"},
    ]
    path = tmp_path / "genesis.pfw.gz"
    with gzip.open(path, "wt") as f:
        for r in records:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    _, counters = g.load(path)
    cats = ["KERNEL_DISPATCH"]
    assert g.counters_of(counters, [KERNEL], cats)["total"].to_list() == [10.0]
    assert g.power(counters, [KERNEL], cats)["watts"].to_list() == [400.0]
    assert g.temperature(counters, [KERNEL], cats)["celsius"].to_list() == [47.0]
    assert g.counters_of(counters, [KERNEL])["total"].to_list() == [109.0]


def test_cats_need_a_cat_column(genesis_file):
    _, counters = g.load(genesis_file)
    with pytest.raises(ValueError, match="cat"):
        g.counters_of(counters, [KERNEL], ["KERNEL_DISPATCH"])


def test_gauges_weight_each_path_by_its_count(tmp_path):
    records = [
        counter("r1", KERNEL, "node.power.total", "host", "gauge", n=99, avg=400.0),
        counter("r1", KERNEL, "node.power.total", "host", "gauge", n=1, avg=300.0)
        | {"path": "hipMemcpy;" + KERNEL},
    ]
    path = tmp_path / "genesis.pfw.gz"
    with gzip.open(path, "wt") as f:
        for r in records:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    _, counters = g.load(path)
    assert g.power(counters, [KERNEL])["watts"].to_list() == [399.0]


def test_gauges_skip_paths_with_no_samples(tmp_path):
    records = [
        counter("r1", KERNEL, "node.power.total", "host", "gauge", n=1, avg=400.0),
        counter("r1", KERNEL, "node.power.total", "host", "gauge", n=1, avg=None)
        | {"path": "hipMemcpy;" + KERNEL},
        counter("r2", KERNEL, "node.power.total", "host", "gauge", n=0, avg=0.0),
    ]
    path = tmp_path / "genesis.pfw.gz"
    with gzip.open(path, "wt") as f:
        for r in records:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    _, counters = g.load(path)
    p = g.power(counters, [KERNEL])
    assert p["watts"].to_list() == [400.0]
    assert p["runs"].to_list() == [1]


def test_gauges_need_averages(tmp_path):
    record = counter("r1", KERNEL, "node.power.total", "host", "gauge", avg=None)
    path = tmp_path / "genesis.pfw.gz"
    with gzip.open(path, "wt") as f:
        f.write(json.dumps(record, separators=(",", ":")) + "\n")
    _, counters = g.load(path)
    with pytest.raises(ValueError, match="v.avg"):
        g.power(counters, [KERNEL])
