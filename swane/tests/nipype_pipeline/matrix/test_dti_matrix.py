"""Settings matrix for
:func:`swane.nipype_pipeline.workflows.dti_preproc_workflow.dti_preproc_workflow`.

Sweeps the eddy-correction backend and the **GPU on/off** axis (the flagship GPU
dimension, with CUDA and with fsl-metal: ``eddy.use_cuda`` / command choice /
thread handling) and records
one golden graph snapshot per scenario under ``snapshots/dti_preproc/``.

CPU thread counts are made deterministic by passing an explicit ``max_cpu``
(hard cap: nodes reserve exactly that many cores, host-independent).

The ``tractography=True`` branch adds BEDPOSTX. The MNI-to-reference nonlinear
registration used to be built here too, but it is the same registration FLAT1
relies on (see ``test_nonlinear_reg_matrix.py``), so it now lives in the shared
``mni1`` workflow instantiated once by ``MainWorkflow`` and is out of scope for
this per-builder snapshot; ``dti_preproc_workflow`` no longer reads ``$FSLDIR``
MNI templates at construction time.
"""

from multiprocessing import Queue

import pytest

from swane.config.config_enums import DeskullEngine, GlobalPrefCategoryList
from swane.nipype_pipeline.engine.MonitoredMultiProcPlugin import (
    MonitoredMultiProcPlugin,
)
from swane.utils.DataInputList import DataInputList
from swane.utils.ResourceManager import ResourceManager
from swane.tests.nipype_pipeline.matrix.conftest import import_workflow_or_skip

dti_preproc_workflow = import_workflow_or_skip(
    "swane.nipype_pipeline.workflows.dti_preproc_workflow", "dti_preproc_workflow"
)

SUBDIR = "dti_preproc"
MAX_CPU = 4

# name -> (cuda, old_eddy, tractography)
SCENARIOS = {
    "new_eddy_cpu": (False, False, False),
    "new_eddy_cuda": (True, False, False),
    "old_eddy_correct": (False, True, False),
    "new_eddy_tractography": (False, False, True),
    # Apple Silicon with the fsl-metal tools (see _pin_gpu).
    "new_eddy_metal": (True, False, True),
}


def _pin_gpu(monkeypatch, scenario):
    """
    Makes the commands independent of the box: CustomEddy, CustomBEDPOSTX5 and
    the thread settings of eddy depend on the GPU and tools found (eddy_openmp
    on a GPU-less CI runner, eddy/eddy_cuda or eddy_metal elsewhere). Every
    scenario sees an NVIDIA GPU and no eddy_cuda binary, but the Metal one,
    which sees an Apple Silicon Mac with fsl-metal. The CPU scenarios never
    consult the GPU.
    """
    is_metal = scenario == "new_eddy_metal"
    eddy_module = "swane.nipype_pipeline.interfaces.fsl.CustomEddy"
    monkeypatch.setattr(eddy_module + ".gpu_count", lambda: 0 if is_metal else 1)
    monkeypatch.setattr(eddy_module + ".which", lambda name: None)
    monkeypatch.setattr(ResourceManager, "is_metal", staticmethod(lambda: is_metal))
    monkeypatch.setattr(
        "swane.nipype_pipeline.interfaces.fsl.CustomBEDPOSTX5.bedpostx_command",
        lambda: "bedpostx_metal",
    )


def _bool(value):
    return "true" if value else "false"


@pytest.mark.parametrize("scenario", list(SCENARIOS), ids=list(SCENARIOS))
def test_dti_matrix(
    scenario,
    subject_config,
    global_config,
    make_input_dir,
    graph_snapshot,
    monkeypatch,
):
    _pin_gpu(monkeypatch, scenario)
    cuda, old_eddy, tractography = SCENARIOS[scenario]
    section = subject_config[DataInputList.DTI]
    section["cuda"] = _bool(cuda)
    section["old_eddy_correct"] = _bool(old_eddy)
    section["tractography"] = _bool(tractography)
    synth = global_config[GlobalPrefCategoryList.SYNTH]
    # dti is not yet ported to ANTs -> FSL (old morph default); morph kept
    # only for the header echo. The b0 deskull follows ``deskull_engine``,
    # pinned to the application default (antspynet) rather than left implicit.
    synth["morph"] = "False"
    synth["engine"] = "FSL"
    synth["deskull_engine"] = DeskullEngine.ANTSPYNET.name

    wf = dti_preproc_workflow(
        "dti",
        dti_dir=make_input_dir(),
        config=section,
        synth_config=synth,
        max_cpu=MAX_CPU,
    )

    config_echo = {
        "cuda": section["cuda"],
        "old_eddy_correct": section["old_eddy_correct"],
        "tractography": section["tractography"],
        "max_cpu": MAX_CPU,
        "deskull_engine": synth["deskull_engine"],
        "synth_morph": synth["morph"],
    }
    graph_snapshot(
        wf,
        subdir=SUBDIR,
        name=scenario,
        config=config_echo,
        title="dti_preproc / %s" % scenario,
    )


def test_dti_metal_nodes_fit_one_gpu_slot(
    subject_config, global_config, make_input_dir, monkeypatch
):
    """Nipype wants a GPU slot for each thread of a GPU node and aborts the whole
    workflow when a node exceeds max_subj_gpu (1 by default): the Metal nodes
    have one thread, and eddy_metal is told so (by itself it takes every core).
    """
    _pin_gpu(monkeypatch, "new_eddy_metal")
    section = subject_config[DataInputList.DTI]
    section["cuda"] = "true"
    section["old_eddy_correct"] = "false"
    section["tractography"] = "true"
    wf = dti_preproc_workflow(
        "dti",
        dti_dir=make_input_dir(),
        config=section,
        synth_config=global_config[GlobalPrefCategoryList.SYNTH],
        max_cpu=MAX_CPU,
    )

    eddy = wf.get_node("dti_eddy")
    assert eddy.interface._cmd == "eddy_metal"
    assert eddy.inputs.args == "--nthr=1"
    assert eddy.n_procs == 1
    assert eddy.is_gpu_node()
    bedpostx = wf.get_node("dti_bedpostx")
    assert bedpostx.interface._cmd == "bedpostx_metal"
    assert bedpostx.n_procs == 1
    assert bedpostx.is_gpu_node()

    plugin = MonitoredMultiProcPlugin(
        plugin_args={
            "n_procs": MAX_CPU,
            "memory_gb": 16,
            "n_gpu_procs": 1,
            "queue": Queue(),
        }
    )
    try:
        plugin._prerun_check(wf._graph)  # must not raise
    finally:
        plugin.pool.shutdown(wait=False, cancel_futures=True)


def test_dti_matrix_test_run(
    subject_config, global_config, make_input_dir, graph_snapshot
):
    """test_run=True with tractography on: exercises Eddy niter=1 and
    BEDPOSTX5's cut MCMC parameters (n_fibres/n_jumps/burn_in/sample_every),
    both unvalidated end-to-end yet -- see prerelease/TODO.md.
    """
    section = subject_config[DataInputList.DTI]
    section["cuda"] = "false"
    section["old_eddy_correct"] = "false"
    section["tractography"] = "true"
    synth = global_config[GlobalPrefCategoryList.SYNTH]
    # dti is not yet ported to ANTs -> FSL (old morph default); morph kept
    # only for the header echo.
    synth["morph"] = "False"
    synth["engine"] = "FSL"
    synth["deskull_engine"] = DeskullEngine.ANTSPYNET.name

    wf = dti_preproc_workflow(
        "dti",
        dti_dir=make_input_dir(),
        config=section,
        synth_config=synth,
        max_cpu=MAX_CPU,
        test_run=True,
    )

    config_echo = {
        "cuda": "false",
        "old_eddy_correct": "false",
        "tractography": "true",
        "max_cpu": MAX_CPU,
        "deskull_engine": synth["deskull_engine"],
        "synth_morph": synth["morph"],
        "test_run": True,
    }
    graph_snapshot(
        wf,
        subdir=SUBDIR,
        name="test_run",
        config=config_echo,
        title="dti_preproc / test_run",
    )


# ---------------------------------------------------------------------------
# Construction asserts for the engine flip (Phase 3, Session D / Task 5),
# updated for the reference-space tractography revert (nitransforms bridge).
#
# dti_preproc now follows resolve_registration_engine(synth_config,
# allow_synth=False) with SYNTH -> ANTS. The diff<->ref outputnode contract is an
# FSL .mat pair (diff2ref_mat/ref2diff_mat): on FSL/Synth the FLIRT .mat and
# its ConvertXFM inverse pass straight through; on ANTs the ITK affine is
# bridged through AffineToFSL (nitransforms), since probtrackx only accepts a
# single FSL transform per slot. The betted b0 is exposed as nodif_brain, and
# the LTAConvert SYNTH special-case stays deleted. These are graph-shape
# asserts, independent of the byte snapshots.
# ---------------------------------------------------------------------------


def _iface(node):
    return type(node.interface).__name__


def _incoming(wf, dst_node):
    conns = []
    for src, dst, data in wf._graph.edges(data=True):
        if dst is dst_node:
            for src_field, dst_field in data.get("connect", []):
                conns.append((src, src_field, dst_field))
    return conns


def _node_by_name(wf, name):
    return next(n for n in wf._graph.nodes() if n.name == name)


def _node_by_prefix(wf, prefix):
    # The deskull node name gets a "_bet"/"_synthstrip"/"_antspynet" suffix
    # depending on the ``deskull_engine``, which is orthogonal to the
    # registration engine tested here.
    return next(n for n in wf._graph.nodes() if n.name.startswith(prefix))


def _build_engine(engine_name, subject_config, global_config, make_input_dir):
    section = subject_config[DataInputList.DTI]
    section["cuda"] = "false"
    section["old_eddy_correct"] = "false"
    section["tractography"] = "false"
    synth = global_config[GlobalPrefCategoryList.SYNTH]
    synth["engine"] = engine_name
    return dti_preproc_workflow(
        "dti",
        dti_dir=make_input_dir(),
        config=section,
        synth_config=synth,
        max_cpu=MAX_CPU,
    )


def test_dti_ants_construction(subject_config, global_config, make_input_dir):
    wf = _build_engine("ANTS", subject_config, global_config, make_input_dir)
    ifaces = [_iface(n) for n in wf._graph.nodes()]
    # diff -> ref registration follows the ANTs engine.
    assert "AntsRegistration" in ifaces
    assert "FLIRT" not in ifaces
    # LTAConvert special-case is gone under every engine.
    assert "LTAConvert" not in ifaces
    # ANTs' ITK affine is bridged to FSL via nitransforms.
    assert "AffineToFSL" in ifaces

    outputnode = _node_by_name(wf, "outputnode")
    ants_reg = _node_by_name(wf, "dif2ref_antsreg")
    dif2ref_to_fsl = _node_by_name(wf, "dif2ref_to_fsl")
    deskull = _node_by_prefix(wf, "dti_deskull")
    inc = _incoming(wf, outputnode)
    dst_fields = {df for _, _, df in inc}

    # ANTs' forward transform list feeds AffineToFSL, whose FSL-format outputs
    # (single .mat each) reach the outputnode.
    ants_inc = _incoming(wf, dif2ref_to_fsl)
    assert (ants_reg, "fwd_transforms", "in_transform") in ants_inc
    assert (deskull, "out_file", "source_file") in ants_inc
    assert (dif2ref_to_fsl, "out_fsl", "diff2ref_mat") in inc
    assert (dif2ref_to_fsl, "out_fsl_inverse", "ref2diff_mat") in inc
    # Betted b0 exposed for probtrackx seed_ref.
    assert (deskull, "out_file", "nodif_brain") in inc
    # Old abstraction transform-list contract is gone.
    assert "diff2ref_transforms" not in dst_fields
    assert "ref2diff_transforms" not in dst_fields
    assert "diff2ref_which_to_invert" not in dst_fields
    assert "ref2diff_which_to_invert" not in dst_fields

    # FA apply follows the engine too (kept as-is, boundary single-field path).
    fa_apply = _node_by_name(wf, "fa_2_ref_ants_apply")
    assert _iface(fa_apply) == "AntsApplyTransforms"
    assert (fa_apply, "out_file", "FA") in inc


def test_dti_fsl_construction(subject_config, global_config, make_input_dir):
    wf = _build_engine("FSL", subject_config, global_config, make_input_dir)
    ifaces = [_iface(n) for n in wf._graph.nodes()]
    # diff -> ref registration is FLIRT on the FSL engine.
    assert "FLIRT" in ifaces
    assert "AntsRegistration" not in ifaces
    assert "LTAConvert" not in ifaces
    # FSL never needs the nitransforms bridge: FLIRT's .mat is already FSL.
    assert "AffineToFSL" not in ifaces

    outputnode = _node_by_name(wf, "outputnode")
    flirt = _node_by_name(wf, "dif2ref_flirt")
    inv_xfm = _node_by_name(wf, "dif2ref_invwarp")
    deskull = _node_by_prefix(wf, "dti_deskull")
    inc = _incoming(wf, outputnode)
    dst_fields = {df for _, _, df in inc}

    # FLIRT .mat and its ConvertXFM inverse pass straight through to the FSL
    # mat contract.
    assert (flirt, "out_matrix_file", "diff2ref_mat") in inc
    assert (inv_xfm, "out_file", "ref2diff_mat") in inc
    assert (deskull, "out_file", "nodif_brain") in inc
    # Old abstraction transform-list contract is gone.
    assert "diff2ref_transforms" not in dst_fields
    assert "ref2diff_transforms" not in dst_fields
    assert "diff2ref_which_to_invert" not in dst_fields
    assert "ref2diff_which_to_invert" not in dst_fields


def test_dti_synth_falls_back_to_ants(subject_config, global_config, make_input_dir):
    wf = _build_engine("SYNTH", subject_config, global_config, make_input_dir)
    ifaces = [_iface(n) for n in wf._graph.nodes()]
    # SYNTH -> FSL for the diff -> ref registration (no SynthMorph, no LTAConvert).
    assert "AntsRegistration" in ifaces
    assert "AffineToFSL" in ifaces
    assert "SynthMorphReg" not in ifaces
    assert "LTAConvert" not in ifaces
    assert "FLIRT" not in ifaces

    outputnode = _node_by_name(wf, "outputnode")
    dst_fields = {df for _, _, df in _incoming(wf, outputnode)}
    assert {"diff2ref_mat", "ref2diff_mat", "nodif_brain"} <= dst_fields
    assert "diff2ref_transforms" not in dst_fields
    assert "ref2diff_transforms" not in dst_fields


def test_eddy_uses_max_cpu_budget(subject_config, global_config, make_input_dir):
    """The hard cap restricts eddy to MAX_CPU."""
    section = subject_config[DataInputList.DTI]
    section["cuda"] = "false"
    section["old_eddy_correct"] = "false"
    section["tractography"] = "false"

    wf = dti_preproc_workflow(
        "dti",
        dti_dir=make_input_dir(),
        config=section,
        synth_config=global_config[GlobalPrefCategoryList.SYNTH],
        max_cpu=MAX_CPU,
    )
    eddy = wf.get_node("dti_eddy")
    assert eddy.inputs.args == "--nthr=%d" % MAX_CPU

    hashed_inputs, host_cpu_hash = eddy.inputs.get_hashval()
    assert "args" not in dict(hashed_inputs)

    eddy.inputs.args = "--nthr=1"
    _, single_cpu_hash = eddy.inputs.get_hashval()
    assert single_cpu_hash == host_cpu_hash
