"""Detection of the fsl-metal tools and the GPU gates built on it."""

import os

import pytest

from swane.tests.helpers.fsl_metal_env import (
    METAL_BEDPOSTX,
    SWANE_METAL_TOOLS,
    UPSTREAM_METAL_TOOLS,
    fake_metal_mac,
    set_platform,
)
from swane.utils import fsl_metal
from swane.utils.platform_and_tools_utils import is_apple_silicon
from swane.utils.ResourceManager import ResourceManager

pytestmark = pytest.mark.skipif(
    os.name == "nt", reason="the stubs are POSIX executables"
)


def _gates():
    return {
        "is_metal": ResourceManager.is_metal(),
        "is_gpu_supported": ResourceManager.is_gpu_supported(),
        "is_gpu_usable": ResourceManager.is_gpu_usable(),
    }


def test_tools_added_by_the_swane_installer(monkeypatch, tmp_path):
    fake_metal_mac(monkeypatch, tmp_path)
    assert fsl_metal.is_fsl_metal() is True
    assert fsl_metal.bedpostx_command() == "bedpostx_metal"


@pytest.mark.parametrize("missing", SWANE_METAL_TOOLS)
def test_a_partial_install_is_not_used(monkeypatch, tmp_path, missing):
    tools = [name for name in SWANE_METAL_TOOLS if name != missing]
    fake_metal_mac(monkeypatch, tmp_path, tools=tools)
    assert fsl_metal.is_fsl_metal() is False


def test_xfibres_must_be_executable(monkeypatch, tmp_path):
    bin_dir = fake_metal_mac(monkeypatch, tmp_path)
    (bin_dir / "xfibres_gpu").chmod(0o644)
    assert fsl_metal.is_fsl_metal() is False


def test_fsl_metal_own_package(monkeypatch, tmp_path):
    """It replaces FSL's bedpostx and adds no bedpostx_metal."""
    fake_metal_mac(
        monkeypatch, tmp_path, tools=UPSTREAM_METAL_TOOLS, bedpostx=METAL_BEDPOSTX
    )
    assert fsl_metal.is_fsl_metal() is True
    assert fsl_metal.bedpostx_command() == "bedpostx"


def test_classic_bedpostx_is_not_metal(monkeypatch, tmp_path):
    fake_metal_mac(monkeypatch, tmp_path, tools=UPSTREAM_METAL_TOOLS)
    assert fsl_metal.bedpostx_command() is None


@pytest.mark.parametrize(
    "system, machine", [("Darwin", "x86_64"), ("Linux", "x86_64"), ("Linux", "arm64")]
)
def test_only_native_apple_silicon(monkeypatch, tmp_path, system, machine):
    """x86_64 on Darwin is an Intel Mac or a Python under Rosetta."""
    fake_metal_mac(monkeypatch, tmp_path)
    set_platform(monkeypatch, system, machine)
    assert is_apple_silicon() is False
    assert fsl_metal.is_fsl_metal() is False
    assert not any(_gates().values())


def test_no_fsldir(monkeypatch, tmp_path):
    fake_metal_mac(monkeypatch, tmp_path)
    monkeypatch.delenv("FSLDIR")
    assert fsl_metal.is_fsl_metal() is False


def test_gates_on_apple_silicon_with_the_tools(monkeypatch, tmp_path):
    fake_metal_mac(monkeypatch, tmp_path)
    assert _gates() == {
        "is_metal": True,
        "is_gpu_supported": True,
        "is_gpu_usable": True,
    }


def test_gates_on_apple_silicon_without_the_tools(monkeypatch, tmp_path):
    fake_metal_mac(monkeypatch, tmp_path, tools=())
    assert _gates() == {
        "is_metal": False,
        "is_gpu_supported": True,
        "is_gpu_usable": False,
    }


def test_cuda_comes_before_metal(monkeypatch, tmp_path):
    fake_metal_mac(monkeypatch, tmp_path, nvidia=True)
    assert _gates() == {
        "is_metal": False,
        "is_gpu_supported": True,
        "is_gpu_usable": True,
    }
