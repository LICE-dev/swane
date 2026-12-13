from nipype.interfaces.freesurfer import SampleToSurface
from swane.nipype_pipeline.interfaces.niimath import (
    IsotropicSmooth,
    ApplyMask,
    ImageMaths,
)
from nipype.pipeline.engine import Node
from swane.nipype_pipeline.workflows.tractography_workflow import SIDES
from swane.nipype_pipeline.engine.CustomWorkflow import CustomWorkflow
from swane.nipype_pipeline.interfaces.dcm2nii.CustomDcm2niix import CustomDcm2niix
from swane.nipype_pipeline.interfaces.geometry.ForceOrient import ForceOrient
from swane.nipype_pipeline.interfaces.stats.AsymmetryIndex import AsymmetryIndex
from swane.nipype_pipeline.interfaces.stats.AsymmetryZscore import AsymmetryZscore
from swane.nipype_pipeline.interfaces.stats.Zscore import Zscore
from nipype.interfaces.utility import IdentityInterface, Function
from configparser import SectionProxy
from swane import resources
from swane.config.config_enums import BetweenModFlirtCost, FreesurferStep
from swane.nipype_pipeline.interfaces.utils import (
    apply_registration_node,
    get_registration_node,
    resolve_registration_engine,
)


def func_map_workflow(
    name: str,
    dicom_dir: str,
    freesurfer_step: FreesurferStep,
    config: SectionProxy,
    synth_config: SectionProxy,
    base_dir: str = "/",
    max_cpu: int = 0,
    test_run: bool = False,
) -> CustomWorkflow:
    """
    Analysis for PET or ASL:
        - registration to reference;
        - z-score and asymmetry index maps;
        - projection on FreeSurfer pial surface.

    Parameters
    ----------
    name : str
        The workflow name.
    dicom_dir : path
        The file path of the DICOM files.
    freesurfer_step : FreesurferStep
        reconall step available.
    config: SectionProxy
        workflow settings.
    synth_config: SectionProxy
        FreeSurfer Synth tools settings.
    base_dir : path, optional
        The base directory path relative to parent workflow. The default is "/".
    max_cpu : int, optional
        If greater than 0, limit the core usage of Synth tools. The default is 0.
    test_run : bool, optional
        If True, speed up the underlying registrations for prerelease test
        runs at the cost of accuracy. The default is False.

    Input Node Fields
    ----------
    reference : path
        The reference image for the registration.
    brain_mask : path
        The brain mask from T13D bet command.
    freesurfer_subjects_dir : path
        The directory from FreeSurfer analysis.
    freesurfer_subject_id :
        The subject id from FreeSurfer analysis.
    bgROI : path
        Basal ganglia and thalami ROI.
    aparc_aseg : path
        If FreeSurfer parcellation is available, aparc+aseg segmentation in reference space.
    ref_2_sym_warp : path
        Nonlinear registration warp from T13D to symmetric atlas.
    ref_2_sym_invwarp : path
        Nonlinear registration inverse warp from symmetric atlas to T13D.

    Returns
    -------
    workflow : CustomWorkflow
        The func map workflow.

    Output Node Fields
    ----------
    registered_file : string
        Functional map in T13D reference space.
    surf_lh : path
        If FreeSurfer is available, functional map projection on LH pial surface.
    surf_rh : path
        If FreeSurfer is available, functional map projection on RH pial surface.
    zscore : path
        If FreeSurfer is available, internal z-score statistics compared to basal ganglia.
    zscore_surf_lh : list of strings
        If FreeSurfer is available, z-score projection on LH pial surface.
    zscore_surf_rh : list of strings
        If FreeSurfer is available, z-score projection on RH pial surface.
    asymmetry_zscore : path
        If FreeSurfer parcellation is available, cortical contralateral z-score map.
    asymmetry_zscore_surf_lh : path
        If FreeSurfer surface is available, asymmetry z-score projection on LH pial surface.
    asymmetry_zscore_surf_rh : path
        If FreeSurfer surface is available, asymmetry z-score projection on RH pial surface.
    ai : path
        If AI is enabled, asymmetry index map.
    ai_surf_lh : path
        If FreeSurfer is available, asymmetry index projection on LH pial surface.
    ai_surf_rh : path
        If FreeSurfer is available, asymmetry index projection on RH pial surface.

    """

    workflow = CustomWorkflow(name=name, base_dir=base_dir)

    engine = resolve_registration_engine(synth_config)

    # Input Node
    inputnode = Node(
        IdentityInterface(
            fields=[
                "reference",
                "brain_mask",
                "freesurfer_subjects_dir",
                "freesurfer_subject_id",
                "bgROI",
                "aparc_aseg",
                "ref_2_sym_warp",
                "ref_2_sym_invwarp",
            ]
        ),
        name="inputnode",
    )

    # Output Node
    outputnode = Node(
        IdentityInterface(
            fields=[
                "registered_file",
                "surf_lh",
                "surf_rh",
                "zscore",
                "zscore_surf_lh",
                "zscore_surf_rh",
                "asymmetry_zscore",
                "asymmetry_zscore_surf_lh",
                "asymmetry_zscore_surf_rh",
                "ai",
                "ai_surf_lh",
                "ai_surf_rh",
            ]
        ),
        name="outputnode",
    )

    # NODE 1: Conversion dicom -> nifti
    conversion = Node(CustomDcm2niix(), name="%s_conv" % name)
    conversion.inputs.out_filename = name
    conversion.inputs.bids_format = False
    conversion.inputs.source_dir = dicom_dir
    conversion.inputs.name_conflicts = 1
    conversion.inputs.merge_imgs = 2

    # NODE 2: Orienting in radiological convention
    reorient = Node(ForceOrient(), name="%s_reOrient" % name)
    workflow.connect(conversion, "converted_files", reorient, "in_file")

    # NODE 3: Gaussian smoothing
    smooth = Node(IsotropicSmooth(), name="%s_smooth" % name)
    smooth.long_name = "smoothing"
    smooth.inputs.sigma = 2
    workflow.connect(reorient, "out_file", smooth, "in_file")

    if config.getenum_safe("cost_func") is BetweenModFlirtCost.MUTUAL_INFORMATION:
        cost = "mutualinfo"
    elif (
        config.getenum_safe("cost_func")
        is BetweenModFlirtCost.NORMALIZED_MUTUAL_INFORMATION
    ):
        cost = "normmi"
    else:
        cost = "corratio"

    reg_wrap = get_registration_node(
        name="%s_2_ref" % name,
        name_prefix=name,
        name_suffix="to reference",
        engine=engine,
        workflow=workflow,
        moving=[reorient, "out_file"],
        moving_brain=[reorient, "out_file"],
        reference=[inputnode, "reference"],
        is_volumetric=True,
        flirt_cost=cost,
        non_linear=False,
        test_run=test_run,
        max_cpu=max_cpu,
        limit_synth_cores=synth_config.getboolean_safe("limit_cores"),
    )

    smooth_2_ref = apply_registration_node(
        name="%s_smooth_2_ref_flirt" % name,
        name_prefix="Smoothed %s" % name,
        name_suffix="to reference",
        engine=engine,
        workflow=workflow,
        warp=[reg_wrap.out_registered_node, reg_wrap.warp],
        registration=reg_wrap,
        moving=[smooth, "out_file"],
        reference=[inputnode, "reference"],
        non_linear=False,
    )
    workflow.connect(smooth_2_ref, "out_file", outputnode, "registered_file_brain")

    # NODE 6: Scalp removal
    mask = Node(ApplyMask(), name="%s_mask" % name)
    mask.long_name = name + " %s"
    mask.inputs.out_file = "r-%s.nii.gz" % name
    workflow.connect(smooth_2_ref, "out_file", mask, "in_file")
    workflow.connect(inputnode, "brain_mask", mask, "mask_file")

    workflow.connect(mask, "out_file", outputnode, "registered_file")

    if freesurfer_step.has_surface():
        # NODE 7: Projection of the map on FreeSurfer pial surface
        for side in SIDES:
            func_surf = Node(SampleToSurface(), name="%s_surf_%s" % (name, side))
            func_surf.long_name = side + " " + name + " %s"
            func_surf.inputs.hemi = side
            func_surf.inputs.out_file = "%s_surf_%s.mgz" % (name, side)
            func_surf.inputs.cortex_mask = True
            func_surf.inputs.reg_header = True
            func_surf.inputs.sampling_method = "point"
            func_surf.inputs.sampling_range = 0.5
            func_surf.inputs.sampling_units = "frac"
            workflow.connect(mask, "out_file", func_surf, "source_file")
            workflow.connect(
                inputnode, "freesurfer_subjects_dir", func_surf, "subjects_dir"
            )
            workflow.connect(
                inputnode, "freesurfer_subject_id", func_surf, "subject_id"
            )

            workflow.connect(func_surf, "out_file", outputnode, "surf_%s" % side)

    if freesurfer_step.has_parcellation():
        # NODE 8: z-score calculation
        zscore = Node(Zscore(), name="%s_zscore" % name)
        zscore.long_name = "internal zscore"
        zscore.inputs.out_file = "r-%s_zscore.nii.gz" % name
        workflow.connect(mask, "out_file", zscore, "in_file")
        workflow.connect(inputnode, "bgROI", zscore, "ROI_file")

        workflow.connect(zscore, "out_file", outputnode, "zscore")

        # NODE 9: cortical contralateral z-score (asymmetry z-score)
        asymmetry_zscore = Node(AsymmetryZscore(), name="%s_asymmetry_zscore" % name)
        asymmetry_zscore.long_name = "asymmetry zscore"
        asymmetry_zscore.inputs.out_file = "r-%s_asymmetry_zscore.nii.gz" % name
        workflow.connect(mask, "out_file", asymmetry_zscore, "in_file")
        workflow.connect(inputnode, "aparc_aseg", asymmetry_zscore, "seg_file")

        workflow.connect(asymmetry_zscore, "out_file", outputnode, "asymmetry_zscore")

        if freesurfer_step.has_surface():
            # NODE 10: Projection of z-score on FreeSurfer pial surface
            for side in SIDES:
                zscore_surf_lh = Node(
                    SampleToSurface(), name="%s_zscore_surf_%s" % (name, side)
                )
                zscore_surf_lh.long_name = side + " zscore %s"
                zscore_surf_lh.inputs.hemi = side
                zscore_surf_lh.inputs.out_file = "%s_zscore_surf_%s.mgz" % (name, side)
                zscore_surf_lh.inputs.cortex_mask = True
                zscore_surf_lh.inputs.reg_header = True
                zscore_surf_lh.inputs.sampling_method = "point"
                zscore_surf_lh.inputs.sampling_range = 0.5
                zscore_surf_lh.inputs.sampling_units = "frac"
                workflow.connect(zscore, "out_file", zscore_surf_lh, "source_file")
                workflow.connect(
                    inputnode, "freesurfer_subjects_dir", zscore_surf_lh, "subjects_dir"
                )
                workflow.connect(
                    inputnode, "freesurfer_subject_id", zscore_surf_lh, "subject_id"
                )

                workflow.connect(
                    zscore_surf_lh, "out_file", outputnode, "zscore_surf_%s" % side
                )

                asym_zscore_surf = Node(
                    SampleToSurface(),
                    name="%s_asymmetry_zscore_surf_%s" % (name, side),
                )
                asym_zscore_surf.long_name = side + " asymmetry zscore %s"
                asym_zscore_surf.inputs.hemi = side
                asym_zscore_surf.inputs.out_file = "%s_asymmetry_zscore_surf_%s.mgz" % (
                    name,
                    side,
                )
                asym_zscore_surf.inputs.cortex_mask = True
                asym_zscore_surf.inputs.reg_header = True
                asym_zscore_surf.inputs.sampling_method = "point"
                asym_zscore_surf.inputs.sampling_range = 0.5
                asym_zscore_surf.inputs.sampling_units = "frac"
                workflow.connect(
                    asymmetry_zscore, "out_file", asym_zscore_surf, "source_file"
                )
                workflow.connect(
                    inputnode,
                    "freesurfer_subjects_dir",
                    asym_zscore_surf,
                    "subjects_dir",
                )
                workflow.connect(
                    inputnode, "freesurfer_subject_id", asym_zscore_surf, "subject_id"
                )

                workflow.connect(
                    asym_zscore_surf,
                    "out_file",
                    outputnode,
                    "asymmetry_zscore_surf_%s" % side,
                )

    is_ai = config.getboolean_safe("ai")

    if is_ai:
        from swane.utils.templates import get_swane_template

        sym_template = get_swane_template(
            name="MNI152NLin2009cSym", resolution=1, desc="brain", enforce_las=True
        )

        func_2_sym_warp = apply_registration_node(
            name="%s_2_sym_warp" % name,
            name_prefix=name,
            name_suffix="to symmetric atlas",
            engine=engine,
            workflow=workflow,
            warp=[inputnode, "ref_2_sym_warp"],
            moving=[smooth_2_ref, "out_file"],
            reference=sym_template,
            non_linear=True,
        )

        # NODE 12: RL swap of image in symmetric atlas
        def swap_rl(in_file):
            import os
            import numpy as np
            import nibabel as nib

            img = nib.load(in_file)
            # flip along the x (right-left) axis keeping the affine unchanged,
            # i.e. the anatomy is mirrored in the same voxel space.
            # set_data_dtype avoids any residual rescaling on write
            flipped = np.flip(img.get_fdata(dtype=np.float32), axis=0)
            hdr = img.header.copy()
            hdr.set_data_dtype(np.float32)
            out_file = os.path.abspath("sym_swapped.nii.gz")
            nib.save(nib.Nifti1Image(flipped, img.affine, hdr), out_file)
            return out_file

        sym_swap = Node(
            Function(
                input_names=["in_file"],
                output_names=["out_file"],
                function=swap_rl,
            ),
            name="%s_sym_swap" % name,
        )
        sym_swap.long_name = "right-left flip"
        workflow.connect(func_2_sym_warp, "out_file", sym_swap, "in_file")

        # NODE 13: Asymmetry index calculation
        ai = Node(AsymmetryIndex(), name="%s_ai" % name)
        ai.long_name = "Asymmetry Index (AI)"
        ai.inputs.out_file = "r-%s_ai.nii.gz" % name
        workflow.connect(func_2_sym_warp, "out_file", ai, "in_file")
        workflow.connect(sym_swap, "out_file", ai, "swapped_file")

        # NODE 14: AI thresholding
        ai_threshold = Node(ImageMaths(), name="%s_ai_threshold" % name)
        ai_threshold.long_name = name + " AI thresholding"
        threshold = config.getint_safe("ai_threshold")
        threshold = abs(threshold / 100)
        ai_threshold.inputs.op_string = "-thr %f -uthr %f" % (-threshold, threshold)
        workflow.connect(ai, "out_file", ai_threshold, "in_file")

        ai_2_ref = apply_registration_node(
            name="%s_ai_2_ref" % name,
            name_prefix="AI",
            name_suffix="to reference",
            engine=engine,
            workflow=workflow,
            warp=[inputnode, "ref_2_sym_invwarp"],
            moving=[ai_threshold, "out_file"],
            reference=[inputnode, "reference"],
            non_linear=True,
        )

        # NODE 16: AI scalp removal
        ai_mask = Node(ApplyMask(), name="%s_ai_mask" % name)
        ai_mask.long_name = name + " AI %s"
        ai_mask.inputs.out_file = "r-%s_ai.nii.gz" % name
        workflow.connect(ai_2_ref, "out_file", ai_mask, "in_file")
        workflow.connect(inputnode, "brain_mask", ai_mask, "mask_file")

        workflow.connect(ai_mask, "out_file", outputnode, "ai")

        if freesurfer_step.has_surface():
            for side in SIDES:
                # NODE 17: Projection of AI on FreeSurfer pial surface
                ai_surf = Node(SampleToSurface(), name="%s_ai_surf_%s" % (name, side))
                ai_surf.long_name = side + " AI %s"
                ai_surf.inputs.hemi = side
                ai_surf.inputs.out_file = "%s_ai_surf_%s.mgz" % (name, side)
                ai_surf.inputs.cortex_mask = True
                ai_surf.inputs.reg_header = True
                ai_surf.inputs.sampling_method = "point"
                ai_surf.inputs.sampling_range = 0.5
                ai_surf.inputs.sampling_units = "frac"
                workflow.connect(ai_mask, "out_file", ai_surf, "source_file")
                workflow.connect(
                    inputnode, "freesurfer_subjects_dir", ai_surf, "subjects_dir"
                )
                workflow.connect(
                    inputnode, "freesurfer_subject_id", ai_surf, "subject_id"
                )

                workflow.connect(ai_surf, "out_file", outputnode, "ai_surf_%s" % side)

    return workflow
