from pathlib import Path

from typer.testing import CliRunner

from railmap.cli import app
from railmap.topology.model import NumaNode, Topology
from tests import fakesys

LAPTOP = fakesys.FIXTURES / "laptop.json"


def run(*args: str):
    result = CliRunner().invoke(app, list(args))
    assert result.exception is None or isinstance(result.exception, SystemExit), result.exception
    return result


def test_plan_without_gpus_is_one_line(tmp_path: Path):
    snap = tmp_path / "no-gpus.json"
    Topology(source="sysfs", gpus=[], nics=[], numa_nodes=[NumaNode(0, [0, 1])]).save(snap)
    opt = ["--snapshot", str(snap)]
    for cmd in (["plan", *opt], ["env", "--local-rank", "0", *opt], ["exec", "--local-rank", "0", *opt, "--", "true"]):
        result = run(*cmd)
        assert result.exit_code == 1
        assert result.output.startswith("railmap: error: no GPUs in the topology"), result.output


def test_bad_local_rank_is_one_line():
    result = run("env", "--local-rank", "9", "--snapshot", str(LAPTOP))
    assert result.exit_code == 1
    assert result.output == "railmap: error: local rank 9 not in plan (plan has 1 ranks)\n"


def test_missing_snapshot_is_one_line(tmp_path: Path):
    result = run("show", "--snapshot", str(tmp_path / "nope.json"))
    assert result.exit_code == 1 and "No such file or directory" in result.output


def test_bad_topology_xml_is_one_line(tmp_path: Path):
    bad = tmp_path / "bad.xml"
    bad.write_text("<system>")
    result = run("show", "--topo-file", str(bad))
    assert result.exit_code == 1 and result.output.startswith("railmap: error: cannot parse topology XML")


def test_plan_still_works():
    result = run("plan", "--snapshot", str(LAPTOP))
    assert result.exit_code == 0 and "0000:01:00.0" in result.output
