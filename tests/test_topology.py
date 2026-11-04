from pathlib import Path

from railmap.placement.assign import assign
from railmap.topology import nccl_xml, sysfs
from railmap.topology.discover import BUNDLED_TOPO_DIR, discover, placement_nics
from railmap.topology.model import PathClass, Topology, classify, format_cpulist, parse_cpulist
from railmap.topology.nvml import NvmlGpu
from tests import fakesys

AZURE_XML = fakesys.FIXTURES / "azure-ndv5-topo.xml"


def test_cpulist_roundtrip():
    assert parse_cpulist("0-3,8,10-11\n") == [0, 1, 2, 3, 8, 10, 11]
    assert format_cpulist([11, 0, 1, 2, 3, 8, 10]) == "0-3,8,10-11"


def test_classify_sysfs_switch_levels():
    root = ["pci0000:00", "0000:00:01.0", "0000:01:00.0"]
    assert classify(root + ["0000:02:00.0"], root + ["0000:02:01.0"], 0, 0) is PathClass.PIX
    nested = root + ["0000:02:00.0", "0000:03:00.0", "0000:04:00.0"]
    assert classify(nested, root + ["0000:02:01.0"], 0, 0) is PathClass.PXB
    assert classify(["pci0000:00", "0000:00:01.0"], ["pci0000:00", "0000:00:1c.0"], 0, 0) is PathClass.PHB
    assert classify(["pci0000:00"], ["pci0000:80"], 0, 0) is PathClass.NODE
    assert classify(["pci0000:00"], ["pci0000:80"], 0, 1) is PathClass.SYS


def test_azure_xml_paths():
    topo = nccl_xml.parse(AZURE_XML)
    assert [g.bdf for g in topo.gpus] == [f"{d}:00:00.0" for d in fakesys.AZURE_GPUS]
    assert len(topo.nics) == 8
    assert [n.id for n in topo.numa_nodes] == [0, 1]
    assert topo.numa_nodes[0].cpus == list(range(48))
    assert topo.numa_nodes[1].cpus == list(range(48, 96))
    for i, g in enumerate(topo.gpus):
        for j, n in enumerate(topo.nics):
            want = PathClass.PIX if i == j else PathClass.PHB if i // 4 == j // 4 else PathClass.SYS
            assert topo.path(g, n) is want, (i, j)


def test_dgx_sysfs_paths(tmp_path: Path):
    fakesys.build_dgx(tmp_path)
    topo = sysfs.scan(tmp_path)
    assert len(topo.gpus) == 8 and len(topo.nics) == 8
    assert not topo.flattened
    g0 = topo.gpus[0]
    classes = [topo.path(g0, n) for n in topo.nics]
    assert classes == [PathClass.PIX, PathClass.PXB, PathClass.NODE, PathClass.NODE] + [PathClass.SYS] * 4
    nic = topo.nics[0]
    assert (nic.name, nic.link_layer, nic.rate_gbps, nic.state) == ("mlx5_0", "InfiniBand", 400.0, "ACTIVE")


def test_flattened_vm_uses_vendor_file(tmp_path: Path):
    fakesys.build_azure_vm(tmp_path)
    topo = discover(root=tmp_path, env={})
    assert topo.flattened and topo.topo_file == str(tmp_path / "opt/microsoft/ndv5-topo.xml")
    assert topo.warnings() == []
    assert [n.name for n in topo.nics] == [f"mlx5_ib{i}" for i in range(8)]
    assert any("mlx5_an0" in n for n in topo.notes)
    assert all(topo.path(g, topo.nics[g.index]) is PathClass.PIX for g in topo.gpus)


def test_flattened_vm_without_file_warns(tmp_path: Path):
    fakesys.build_azure_vm(tmp_path, with_topo_file=False)
    topo = discover(root=tmp_path, env={}, bundled_dir=None)
    assert topo.flattened and topo.topo_file is None
    assert topo.warnings()
    assert {topo.path(topo.gpus[0], n) for n in topo.nics if n.numa == 0} == {PathClass.NODE}


def test_flattened_vm_falls_back_to_bundled_copy(tmp_path: Path):
    fakesys.build_azure_vm(tmp_path, with_topo_file=False)
    topo = discover(root=tmp_path, env={})
    assert topo.topo_file == str(BUNDLED_TOPO_DIR / "ndv5-topo.xml")
    assert topo.warnings() == []
    assert any("railmap's copy of ndv5-topo.xml" in n for n in topo.notes)
    assert all(topo.path(g, topo.nics[g.index]) is PathClass.PIX for g in topo.gpus)


def test_host_vendor_file_beats_bundled_copy(tmp_path: Path):
    fakesys.build_azure_vm(tmp_path)
    assert discover(root=tmp_path, env={}).topo_file == str(tmp_path / "opt/microsoft/ndv5-topo.xml")


def test_bundled_files_match_upstream_layouts():
    assert nccl_xml.parse(BUNDLED_TOPO_DIR / "ndv5-topo.xml").gpus == nccl_xml.parse(AZURE_XML).gpus
    ndv4 = nccl_xml.parse(BUNDLED_TOPO_DIR / "ndv4-topo.xml")
    assert len(ndv4.gpus) == 8 and len(ndv4.nics) == 8 and [n.id for n in ndv4.numa_nodes] == [0, 1, 2, 3]


def test_env_topo_file_wins(tmp_path: Path):
    fakesys.build_azure_vm(tmp_path, with_topo_file=False)
    topo = discover(root=tmp_path, env={"NCCL_TOPO_FILE": str(AZURE_XML)})
    assert topo.topo_file == str(AZURE_XML)


def test_placement_nics_drops_slow_frontend(tmp_path: Path):
    fakesys.build_azure_vm(tmp_path, with_topo_file=False)
    names = {n.name for n in placement_nics(sysfs.scan(tmp_path))}
    assert "mlx5_an0" not in names and len(names) == 8


def test_laptop_snapshot_loads():
    topo = Topology.load(fakesys.FIXTURES / "laptop.json")
    assert len(topo.gpus) == 1 and topo.nics == []


def test_snapshot_roundtrip(tmp_path: Path):
    topo = nccl_xml.parse(AZURE_XML)
    topo.smt_siblings = {0: [0, 1], 1: [0, 1]}
    topo.save(tmp_path / "t.json")
    back = Topology.load(tmp_path / "t.json")
    assert back.gpus == topo.gpus and back.nics == topo.nics and back.smt_siblings == topo.smt_siblings


def test_gvisor_gpus_come_from_nvml(tmp_path: Path):
    fakesys.build_gvisor(tmp_path)
    topo = discover(root=tmp_path, env={}, nvml_info=fakesys.B300_NVML)
    assert topo.pci_hidden
    assert [(g.index, g.bdf, g.numa, g.name, g.pci_path) for g in topo.gpus] == [
        (0, "0000:86:00.0", 0, "NVIDIA B300 SXM6 AC", [])
    ]
    assert any("/sys/bus/pci lists no GPUs" in n for n in topo.notes)
    assert topo.warnings() == []
    assert [r.cpus for r in assign(topo).ranks] == [list(range(17))]


def test_nvml_gpus_in_pci_order_with_nvml_numa(tmp_path: Path):
    fakesys.add_numa(tmp_path, 0, "0-7")
    fakesys.add_numa(tmp_path, 1, "8-15")
    info = {"0000:c1:00.0": NvmlGpu("b", "GPU-b", 1), "0000:41:00.0": NvmlGpu("a", "GPU-a", -1)}
    topo = discover(root=tmp_path, env={}, nvml_info=info)
    assert [(g.index, g.bdf, g.numa) for g in topo.gpus] == [(0, "0000:41:00.0", -1), (1, "0000:c1:00.0", 1)]


def test_hidden_pci_with_nics_warns(tmp_path: Path):
    fakesys.build_gvisor(tmp_path)
    fakesys.add_ib(tmp_path, "rxe0", None, link_layer="Ethernet", parent="eth0")
    topo = discover(root=tmp_path, env={}, nvml_info=fakesys.B300_NVML, bundled_dir=None)
    assert topo.warnings() and "NVML" in topo.warnings()[0]


def test_hidden_pci_matches_bundled_file_by_nvml_addresses(tmp_path: Path):
    fakesys.add_numa(tmp_path, 0, "0-47")
    fakesys.add_numa(tmp_path, 1, "48-95")
    info = {f"{d}:00:00.0": NvmlGpu("NVIDIA H100 80GB HBM3", f"GPU-{d}") for d in fakesys.AZURE_GPUS}
    topo = discover(root=tmp_path, env={}, nvml_info=info)
    assert topo.topo_file == str(BUNDLED_TOPO_DIR / "ndv5-topo.xml") and topo.pci_hidden
    assert topo.warnings() == []
    assert any("no PCI tree visible" in n for n in topo.notes)
    assert {g.name for g in topo.gpus} == {"NVIDIA H100 80GB HBM3"}
    assert all(topo.path(g, topo.nics[g.index]) is PathClass.PIX for g in topo.gpus)


def test_nvml_names_sysfs_gpus(tmp_path: Path):
    fakesys.build_dgx(tmp_path)
    bdf = sysfs.scan(tmp_path).gpus[0].bdf
    topo = discover(root=tmp_path, env={}, nvml_info={bdf: NvmlGpu("NVIDIA H100", "GPU-0")})
    assert not topo.pci_hidden and topo.gpus[0].name == "NVIDIA H100"
    assert len(topo.gpus) == 1


def test_pci_hidden_survives_snapshot(tmp_path: Path):
    fakesys.build_gvisor(tmp_path)
    discover(root=tmp_path, env={}, nvml_info=fakesys.B300_NVML).save(tmp_path / "t.json")
    assert Topology.load(tmp_path / "t.json").pci_hidden
