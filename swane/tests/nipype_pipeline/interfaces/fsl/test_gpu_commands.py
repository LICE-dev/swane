"""The command each FSL interface runs on CUDA, Metal and CPU computers."""

import os

import pytest
from nipype.interfaces.fsl import BEDPOSTX5, ProbTrackX2

from swane.nipype_pipeline.interfaces.fsl.CustomBEDPOSTX5 import CustomBEDPOSTX5
from swane.nipype_pipeline.interfaces.fsl.CustomEddy import CustomEddy
from swane.resources import strings
from swane.tests.helpers.fsl_metal_env import (
    METAL_BEDPOSTX,
    UPSTREAM_METAL_TOOLS,
    fake_fsl,
    fake_metal_mac,
    set_platform,
)
from swane.utils.ToolReference import get_command_info

pytestmark = pytest.mark.skipif(
    os.name == "nt", reason="the stubs are POSIX executables"
)


def _cuda_computer(monkeypatch, root, tools):
    set_platform(monkeypatch, "Linux", "x86_64")
    # CustomEddy binds gpu_count at import
    monkeypatch.setattr(
        "swane.nipype_pipeline.interfaces.fsl.CustomEddy.gpu_count", lambda: 1
    )
    fake_fsl(monkeypatch, root, tools=tools, nvidia=True)


@pytest.mark.parametrize(
    "tools, expected", [(("eddy_cuda",), "eddy_cuda"), ((), "eddy")]
)
def test_eddy_on_cuda(monkeypatch, tmp_path, tools, expected):
    _cuda_computer(monkeypatch, tmp_path, tools)
    eddy = CustomEddy()
    eddy.inputs.use_cuda = True
    eddy.inputs.num_threads = 4
    assert eddy._cmd == expected
    assert eddy.inputs.num_threads == 1


def test_eddy_on_metal_keeps_its_threads(monkeypatch, tmp_path):
    fake_metal_mac(monkeypatch, tmp_path)
    eddy = CustomEddy()
    eddy.inputs.use_cuda = True
    eddy.inputs.num_threads = 4
    assert eddy._cmd == "eddy_metal"
    assert eddy.inputs.num_threads == 4
    assert eddy.inputs.environ["OMP_NUM_THREADS"] == "4"


def test_eddy_without_gpu_runs_on_the_cpu_next_to_the_metal_tools(
    monkeypatch, tmp_path
):
    fake_metal_mac(monkeypatch, tmp_path)
    eddy = CustomEddy()
    eddy.inputs.use_cuda = False
    eddy.inputs.num_threads = 4
    assert eddy._cmd == "eddy_openmp"
    assert eddy.inputs.num_threads == 4


@pytest.mark.parametrize(
    "fsl, expected",
    [
        ({}, "bedpostx_metal"),
        ({"tools": UPSTREAM_METAL_TOOLS, "bedpostx": METAL_BEDPOSTX}, "bedpostx"),
    ],
    ids=["swane_installer", "fsl_metal_package"],
)
def test_bedpostx_on_metal(monkeypatch, tmp_path, fsl, expected):
    fake_metal_mac(monkeypatch, tmp_path, **fsl)
    bedpostx = CustomBEDPOSTX5()
    bedpostx.inputs.use_gpu = True
    bedpostx.inputs.num_threads = 4
    assert bedpostx._cmd == expected
    assert bedpostx.inputs.num_threads == 1


def test_bedpostx_metal_wins_over_fsl_bedpostx_gpu(monkeypatch, tmp_path):
    """FSL's own bedpostx_gpu is the CUDA pipeline, also in macOS builds."""
    bin_dir = fake_metal_mac(monkeypatch, tmp_path)
    (bin_dir / "bedpostx_gpu").write_text("#!/bin/bash\n")
    (bin_dir / "bedpostx_gpu").chmod(0o755)
    assert CustomBEDPOSTX5(use_gpu=True)._cmd == "bedpostx_metal"


def test_bedpostx_back_to_the_cpu(monkeypatch, tmp_path):
    fake_metal_mac(monkeypatch, tmp_path)
    bedpostx = CustomBEDPOSTX5(use_gpu=True)
    bedpostx.inputs.use_gpu = False
    bedpostx.inputs.num_threads = 4
    assert bedpostx._cmd == "bedpostx"
    assert bedpostx.inputs.num_threads == 4


@pytest.mark.parametrize("use_gpu", [True, False])
def test_bedpostx_without_metal_is_nipype_one(monkeypatch, tmp_path, use_gpu):
    _cuda_computer(monkeypatch, tmp_path, ("bedpostx_gpu",))
    inputs = {}
    for name in ("dwi", "mask", "bvecs", "bvals"):
        path = tmp_path / ("%s.nii.gz" % name)
        path.write_text(name)
        inputs[name] = str(path)
    custom, stock = [
        interface(use_gpu=use_gpu, rician=True, n_fibres=2, **inputs)
        for interface in (CustomBEDPOSTX5, BEDPOSTX5)
    ]
    assert custom._cmd == ("bedpostx_gpu" if use_gpu else "bedpostx")
    assert custom.cmdline == stock.cmdline
    assert custom.inputs.environ == stock.inputs.environ
    assert custom.inputs.get_hashval() == stock.inputs.get_hashval()


def test_probtrackx_on_metal(monkeypatch, tmp_path):
    fake_metal_mac(monkeypatch, tmp_path)
    assert ProbTrackX2(use_gpu=True)._cmd == "probtrackx2_gpu"


def test_custom_bedpostx_keeps_the_name_and_references():
    assert strings.node_names["CustomBEDPOSTX5"] == strings.node_names["BEDPOSTX5"]
    assert get_command_info("CustomBEDPOSTX5") is get_command_info("BEDPOSTX5")
