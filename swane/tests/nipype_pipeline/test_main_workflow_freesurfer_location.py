"""Tests for ``MainWorkflow.set_freesurfer_location`` and ``freesurfer_dir``."""

import os

import pytest
from nipype import Node
from nipype.interfaces.utility import IdentityInterface

from swane.config.ConfigManager import ConfigManager
from swane.config.config_enums import FreesurferStep, GlobalPrefCategoryList
from swane.nipype_pipeline.MainWorkflow import MainWorkflow
from swane.nipype_pipeline.engine.CustomWorkflow import CustomWorkflow
from swane.nipype_pipeline.workflows.workflow_constants import FS_DIR


def _build_main(tmp_path, step):
    subject_dir = tmp_path / "subject"
    subject_dir.mkdir()
    global_config = ConfigManager(global_base_folder=str(tmp_path))

    t1 = CustomWorkflow(name="ref", base_dir=str(subject_dir))
    t1.add_nodes(
        [
            Node(
                IdentityInterface(fields=["uncorrected_reference"]),
                name="outputnode",
            )
        ]
    )

    main = CustomWorkflow.__new__(MainWorkflow)
    CustomWorkflow.__init__(main, name="test_main", base_dir=str(subject_dir))
    main.Result_DIR = "results"
    main.max_cpu = 2
    main.test_run = False
    main.global_config = global_config
    main.freesurfer_step = step
    main.is_hippo_amyg_labels = False
    main.is_synthseg_fast = False
    main.t1 = t1
    main.add_nodes([t1])
    main.launch_freesurfer_analysis()
    return main, str(subject_dir)


def _recon1_subject_id(main):
    return main.freesurfer.get_node("recon_all_recon1").inputs.subject_id


def _inputnode_subjects_dir(main):
    return main.freesurfer.get_node("inputnode").inputs.subjects_dir


def test_default_location_is_subject_folder(tmp_path):
    main, subject_dir = _build_main(tmp_path, FreesurferStep.AUTORECON_PIAL)
    assert main.freesurfer_dir == os.path.join(subject_dir, FS_DIR)
    assert _inputnode_subjects_dir(main) == subject_dir
    assert _recon1_subject_id(main) == FS_DIR


def test_set_location_updates_recon_all(tmp_path):
    main, _ = _build_main(tmp_path, FreesurferStep.AUTORECON_PIAL)
    subjects_dir = str(tmp_path / "subjects")
    main.set_freesurfer_location(subjects_dir, "subj_12")

    assert main.freesurfer_dir == os.path.join(subjects_dir, "subj_12")
    assert _inputnode_subjects_dir(main) == subjects_dir
    assert _recon1_subject_id(main) == "subj_12"
    # later recon-all stages still take subject_id from recon1, unchanged
    graph = main.freesurfer._graph
    recon1 = main.freesurfer.get_node("recon_all_recon1")
    recon2 = main.freesurfer.get_node("recon_all_recon2")
    assert ("subject_id", "subject_id") in graph.get_edge_data(recon1, recon2)[
        "connect"
    ]


def test_set_location_on_synthseg_adds_nothing(tmp_path):
    main, _ = _build_main(tmp_path, FreesurferStep.SYNTHSEG)
    main.set_freesurfer_location(str(tmp_path / "subjects"), "subj_12")
    assert main.freesurfer.get_node("recon_all_recon1") is None
