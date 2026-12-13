"""Regression tests for MainWorkflow ASL/PET asymmetry_zscore wiring and sinks."""

from unittest.mock import MagicMock

import pytest
from nipype import Node
from nipype.interfaces.io import DataSink
from nipype.interfaces.utility import IdentityInterface

from swane.config.ConfigManager import ConfigManager
from swane.config.config_enums import FreesurferStep, GlobalPrefCategoryList
from swane.nipype_pipeline.MainWorkflow import MainWorkflow
from swane.nipype_pipeline.engine.CustomWorkflow import CustomWorkflow
from swane.utils.DataInputList import DataInputList as DIL
from swane.utils.SubjectInputStateList import (
    SubjectInputState,
    SubjectInputStateList,
)


def _build_main_for_func_map(tmp_path, freesurfer_step: FreesurferStep):
    subject_dir = tmp_path / "subject"
    dicom_dir = subject_dir / "dicom"
    for name in ("asl", "pet"):
        (dicom_dir / name).mkdir(parents=True)

    global_config = ConfigManager(global_base_folder=str(tmp_path))
    global_config[GlobalPrefCategoryList.SYNTH]["engine"] = "ANTS"
    subject_config = ConfigManager(
        subject_folder=str(subject_dir), global_config=global_config
    )
    subject_config[DIL.ASL]["ai"] = "false"
    subject_config[DIL.PET]["ai"] = "false"

    inputs = SubjectInputStateList(str(dicom_dir), global_config)
    for key in (DIL.ASL, DIL.PET):
        inputs.setdefault(key, SubjectInputState())
        inputs[key].loaded = True
        inputs[key].volumes = 1

    t1 = CustomWorkflow(name="ref", base_dir=str(subject_dir))
    t1_out = Node(
        IdentityInterface(fields=["reference", "ref_mask"]),
        name="outputnode",
    )
    t1.add_nodes([t1_out])

    fs = CustomWorkflow(name="freesurfer", base_dir=str(subject_dir))
    fs_out = Node(
        IdentityInterface(
            fields=["subjects_dir", "subject_id", "bgROI", "vol_label_file_nii"]
        ),
        name="outputnode",
    )
    fs.add_nodes([fs_out])

    main = CustomWorkflow.__new__(MainWorkflow)
    CustomWorkflow.__init__(main, name="test_main", base_dir=str(subject_dir))
    main.Result_DIR = "results"
    main.max_cpu = 1
    main.test_run = False
    main.freesurfer_step = freesurfer_step
    main.global_config = global_config
    main.subject_config = subject_config
    main.subject_input_state_list = inputs
    main.dependency_manager = MagicMock()
    main.t1 = t1
    main.freesurfer = fs
    main.add_nodes([t1, fs])

    main.launch_asl_analysis()
    main.launch_pet_analysis()
    return main


def _has_sink(
    sub_wf: CustomWorkflow, result_name: str, expected_container: str
) -> bool:
    sink = sub_wf.get_node("SaveResults_outputnode_%s" % result_name)
    if sink is None:
        return False
    assert isinstance(sink.interface, DataSink)
    assert sink.inputs.container == expected_container
    outputnode = sub_wf.get_node("outputnode")
    edge = sub_wf._graph.get_edge_data(outputnode, sink)
    return edge is not None and (result_name, "@file") in edge["connect"]


@pytest.mark.parametrize(
    "step,expect_surf",
    [
        (FreesurferStep.SYNTHSEG, False),
        (FreesurferStep.AUTORECON_PIAL, True),
        (FreesurferStep.RECONALL, True),
    ],
)
def test_main_workflow_wires_aparc_aseg_and_sinks_asymmetry_zscore(
    tmp_path, step, expect_surf
):
    main = _build_main_for_func_map(tmp_path, step)

    for wf_name in ("asl", "pet"):
        sub_wf = getattr(main, wf_name)
        edge = main._graph.get_edge_data(main.freesurfer, sub_wf)
        assert edge is not None
        assert (
            "outputnode.vol_label_file_nii",
            "inputnode.aparc_aseg",
        ) in edge["connect"]

        assert _has_sink(sub_wf, "asymmetry_zscore", "results")
        assert _has_sink(sub_wf, "asymmetry_zscore_surf_lh", "results") is expect_surf
        assert _has_sink(sub_wf, "asymmetry_zscore_surf_rh", "results") is expect_surf


def test_main_workflow_skips_asymmetry_zscore_when_freesurfer_disabled(tmp_path):
    main = _build_main_for_func_map(tmp_path, FreesurferStep.DISABLED)

    for wf_name in ("asl", "pet"):
        sub_wf = getattr(main, wf_name)
        assert not _has_sink(sub_wf, "asymmetry_zscore", "results")
        assert not _has_sink(sub_wf, "asymmetry_zscore_surf_lh", "results")
        assert not _has_sink(sub_wf, "asymmetry_zscore_surf_rh", "results")
