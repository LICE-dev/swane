"""Resource limits MainWorkflow reads from the global configuration."""

import os
from collections import defaultdict
from types import SimpleNamespace

import pytest

from swane.config.ConfigManager import ConfigManager
from swane.config.config_enums import GlobalPrefCategoryList
from swane.nipype_pipeline.MainWorkflow import MainWorkflow
from swane.tests.helpers.fsl_metal_env import fake_fsl, fake_metal_mac, set_platform
from swane.utils.DataInputList import DataInputList

PERF = GlobalPrefCategoryList.PERFORMANCE


@pytest.fixture
def resources_owner(tmp_path):
    """Stands in for a MainWorkflow: only what set_resources_configuration reads."""
    global_config = ConfigManager(global_base_folder=str(tmp_path))
    return SimpleNamespace(
        global_config=global_config, subject_config=defaultdict(dict)
    )


@pytest.mark.parametrize("max_subj_gpu, expected", [("-1", 2), ("1", 1), ("3", 3)])
def test_max_gpu(monkeypatch, resources_owner, max_subj_gpu, expected):
    # A negative max_subj_gpu (hand-edited configuration) means every visible GPU
    monkeypatch.setattr("nipype.utils.gpu_count.gpu_count", lambda: 2)
    resources_owner.global_config[PERF]["max_subj_gpu"] = max_subj_gpu

    MainWorkflow.set_resources_configuration(resources_owner)

    assert resources_owner.max_gpu == expected


@pytest.mark.parametrize(
    "max_subj_cpu, expected", [("32", 7), ("7", 7), ("2", 2), ("-1", 7)]
)
def test_max_cpu_is_within_the_computer_cores(
    monkeypatch, resources_owner, max_subj_cpu, expected
):
    # A configuration from a computer with more cores (copied ~/.SWANe, shared
    # home, resized VM) never asks for more threads than this computer has
    from swane.utils.ResourceManager import ResourceManager

    monkeypatch.setattr(ResourceManager, "get_max_cpu", staticmethod(lambda: 7))
    resources_owner.global_config[PERF]["max_subj_cpu"] = max_subj_cpu

    MainWorkflow.set_resources_configuration(resources_owner)

    assert resources_owner.max_cpu == expected


posix_only = pytest.mark.skipif(
    os.name == "nt", reason="the stubs are POSIX executables"
)


def _nvidia(monkeypatch, root):
    set_platform(monkeypatch, "Linux", "x86_64")
    fake_fsl(monkeypatch, root, tools=(), nvidia=True)


def _no_gpu(monkeypatch, root):
    set_platform(monkeypatch, "Linux", "x86_64")
    fake_fsl(monkeypatch, root, tools=())


def _metal(monkeypatch, root):
    fake_metal_mac(monkeypatch, root)


def _mac_without_tools(monkeypatch, root):
    fake_metal_mac(monkeypatch, root, tools=())


@posix_only
@pytest.mark.parametrize("preference", ["true", "false"])
@pytest.mark.parametrize(
    "computer, usable",
    [(_nvidia, True), (_metal, True), (_mac_without_tools, False), (_no_gpu, False)],
)
def test_gpu_preference_reaches_the_dti_workflow(
    monkeypatch, tmp_path, resources_owner, computer, usable, preference
):
    computer(monkeypatch, tmp_path)
    resources_owner.global_config[PERF]["cuda"] = preference

    MainWorkflow.set_resources_configuration(resources_owner)

    enabled = resources_owner.subject_config[DataInputList.DTI]["cuda"]
    assert enabled == str(usable and preference == "true")


@posix_only
def test_max_gpu_on_metal_is_the_mac_gpu(monkeypatch, tmp_path, resources_owner):
    fake_metal_mac(monkeypatch, tmp_path)
    resources_owner.global_config[PERF]["max_subj_gpu"] = "-1"

    MainWorkflow.set_resources_configuration(resources_owner)

    assert resources_owner.max_gpu == 1
