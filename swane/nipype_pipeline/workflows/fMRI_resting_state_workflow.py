from nipype import Node, IdentityInterface, Function
from configparser import SectionProxy
from swane.nipype_pipeline.engine.CustomWorkflow import CustomWorkflow
from swane.nipype_pipeline.workflows.fMRI_preproc_workflow import fMRI_preproc_workflow
from swane.nipype_pipeline.workflows.fMRI_resting_state_fsl import build_fsl_resting
from swane.nipype_pipeline.interfaces.utils import (
    apply_registration_node,
    resolve_registration_engine,
)
from swane.config.config_enums import SliceTiming, FmriEngine


def fMRI_resting_state_workflow(
    name: str,
    dicom_dir: str,
    config: SectionProxy,
    synth_config: SectionProxy,
    base_dir: str = "/",
    max_cpu: int = 0,
    test_run: bool = False,
) -> CustomWorkflow:
    """
    fMRI resting state anlysis

    Parameters
    ----------
    name : str
        The workflow name.
    dicom_dir : path
        The directory path of the DICOM files.
    config: SectionProxy
        workflow settings.
    synth_config: SectionProxy
        The Synth-tools configuration section used to resolve the registration
        engine. The fMRI engine preference is ignored: resting state always
        runs on FSL (MELODIC). EPI avoids SynthMorph, so SYNTH falls back to ANTS; the resolved
        engine drives the shared func->ref registration, the ref->atlas
        registration and every apply below.
    base_dir : path, optional
        The base directory path relative to parent workflow. The default is "/".
    max_cpu : int, optional
        Per-subject CPU budget passed to the registration nodes. The default is 0.
    test_run : bool, optional
        If True, speed up the ref-to-atlas registration for prerelease test
        runs at the cost of accuracy. ic_dim is never touched: the
        phantom dataset used for testing is built to yield a specific
        component count. The default is False.

    Input Node Fields
    ----------
    reference_brain : path
        Betted T13D.

    Output Node Fields
    ----------
    thresh_zstat_files : path
        Thresholded component maps in reference space
        (``r-thresh_zstatNN``), MELODIC's thresholded maps resampled.
    aroma_classification : path
        ICA-AROMA classification overview (AROMA enabled only). Exposed for
        possible future uses; MainWorkflow deliberately does not save it in the
        results folder.
    ic_mix : path
        Mixing matrix of the final ICA.
    ic_ft_mix : path
        Power spectrum of each final IC timecourse (``melodic_FTmix``).
    ic_tr_file : path
        Text file (``ica_tr.txt``) holding the TR in seconds, so the result
        viewer can put the timecourse and spectrum axes in seconds and Hz.

    Returns
    -------
    workflow : CustomWorkflow
        The fMRI workflow. This function builds the shared preprocessing (FSL
        path) and the MELODIC analysis
        (``fMRI_resting_state_fsl.build_fsl_resting``), which uses the
        ICA-AROMA module ``fMRI_resting_state_aroma``.

    """

    TR = config.getfloat_safe("tr")
    n_vols = config.getint_safe("n_vols")
    del_start_vols = config.getint_safe("del_start_vols")
    del_end_vols = config.getint_safe("del_end_vols")
    run_aroma = config.getboolean_safe("aroma")
    hpcutoff = 100

    # The EPI registration engine, resolved once for the shared func->ref
    # registration built by fMRI_preproc_workflow, the ref->atlas registration
    # and every apply below. EPI avoids SynthMorph, so SYNTH falls back to
    # ANTS.
    engine = resolve_registration_engine(synth_config, allow_synth=False)

    workflow = fMRI_preproc_workflow(
        name=name,
        dicom_dir=dicom_dir,
        TR=TR,
        slice_timing=SliceTiming.UNKNOWN,
        n_vols=n_vols,
        hpcutoff=hpcutoff,
        del_start_vols=del_start_vols,
        del_end_vols=del_end_vols,
        synth_config=synth_config,
        base_dir=base_dir,
        max_cpu=max_cpu,
        test_run=test_run,
        fmri_engine=FmriEngine.FSL,
    )

    # Output Node
    outputnode = Node(
        IdentityInterface(
            fields=[
                "thresh_zstat_files",
                "aroma_classification",
                "ic_mix",
                "ic_ft_mix",
                "ic_tr_file",
            ]
        ),
        name="outputnode",
    )

    inputnode = workflow.get_node("inputnode")

    ica_output = build_fsl_resting(
        workflow=workflow,
        name=name,
        config=config,
        synth_config=synth_config,
        engine=engine,
        test_run=test_run,
        max_cpu=max_cpu,
        hpcutoff=hpcutoff,
    )

    if run_aroma:
        # Only on the output node for possible future uses: MainWorkflow
        # deliberately does not sink it in the results folder, so the overview
        # stays in the Nipype working directory.
        workflow.connect(
            workflow.get_node("aroma_classification"),
            "classification_overview",
            outputnode,
            "aroma_classification",
        )

    zstats_2_ref = apply_registration_node(
        name="zstats",
        engine=engine,
        workflow=workflow,
        # The func->ref transform comes from the wrapper fMRI_preproc exposes:
        # on ANTs registration= feeds the whole ordered transform list plus its
        # which_to_invert flags (wire_transforms), while the FSL/Synth paths
        # keep reading the single-file .mat view.
        warp=[workflow.reg_2_ref.out_registered_node, workflow.reg_2_ref.warp],
        registration=workflow.reg_2_ref,
        moving=[ica_output, "thresh_zstat_files"],
        reference=[inputnode, "reference_brain"],
        out_file=[ica_output, ("thresh_zstat_files", registered_file_name)],
        non_linear=False,
        name_prefix="Zstat maps",
        name_suffix="to reference",
        iterfield=["in_file", "out_file"],
    )

    workflow.connect(zstats_2_ref, "out_file", outputnode, "thresh_zstat_files")
    workflow.connect(ica_output, "ic_mix", outputnode, "ic_mix")
    workflow.connect(ica_output, "mel_ft_mix", outputnode, "ic_ft_mix")

    # The TR of the analysed series, saved next to the IC results for the
    # Slicer viewer (time axis in seconds, spectrum axis in Hz).
    write_tr = Node(
        Function(
            input_names=["TR"],
            output_names=["out_file"],
            function=write_tr_file,
        ),
        name="%s_write_tr" % name,
    )
    write_tr.long_name = "save TR"
    workflow.connect(workflow.get_node("%s_getTR" % name), "TR", write_tr, "TR")
    workflow.connect(write_tr, "out_file", outputnode, "ic_tr_file")

    return workflow


def write_tr_file(TR):
    """
    Write the TR, in seconds, to ``ica_tr.txt`` in the node directory.

    Parameters
    ----------
    TR : float
        Repetition time in seconds.

    Returns
    -------
    str
        Absolute path of the written file.
    """
    import os

    out_file = os.path.abspath("ica_tr.txt")
    with open(out_file, "w") as tr_file:
        tr_file.write("%r\n" % float(TR))
    return out_file


# Function to generate the name for the file of registered output zstats
def registered_file_name(in_file_names):
    """
    Adds prefix 'r-' and use 2 digid number at end.
    Example: 'zstat1.nii.gz' -> 'r-zstat01.nii.gz'
    """
    from os.path import basename
    import re

    out_files = []
    for f in in_file_names:
        base_name = basename(f)
        # Search for a number before the .nii or .nii.gz extension
        m = re.search(r"(\d+)(\.nii(?:\.gz)?)$", base_name)
        if m:
            num = int(m.group(1))
            ext = m.group(2)
            new_name = re.sub(r"\d+(\.nii(?:\.gz)?)$", f"{num:02d}{ext}", base_name)
        else:
            new_name = base_name
        out_files.append("r-" + new_name)
    return out_files
