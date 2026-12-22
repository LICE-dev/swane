from datetime import datetime
import os
import re
from os.path import abspath

from swane.patches.nipype_patches import apply_patches

apply_patches()

from swane import resources

from swane.utils.ResourceManager import ResourceManager
from swane.nipype_pipeline.workflows.workflow_constants import RESULT_DIR, FS_DIR
from swane.config.ConfigManager import ConfigManager
from swane.utils.SubjectInputStateList import SubjectInputStateList
from swane.utils.DataInputList import DataInputList as DIL, FMRI_NUM
from swane.config.config_enums import (
    Planes,
    BlockDesign,
    GlobalPrefCategoryList,
    FreesurferStep,
    DeskullModality,
    TractographyEngine,
)
from swane.nipype_pipeline.engine.CustomWorkflow import CustomWorkflow
from swane.nipype_pipeline.workflows.linear_reg_workflow import linear_reg_workflow
from swane.nipype_pipeline.workflows.fMRI_task_workflow import fMRI_task_workflow
from swane.nipype_pipeline.workflows.fMRI_resting_state_workflow import (
    fMRI_resting_state_workflow,
)
from swane.nipype_pipeline.workflows.nonlinear_reg_workflow import (
    nonlinear_reg_workflow,
)
from swane.nipype_pipeline.workflows.ref_workflow import ref_workflow
from swane.nipype_pipeline.workflows.freesurfer_workflow import freesurfer_workflow
from swane.nipype_pipeline.workflows.flat1_workflow import flat1_workflow
from swane.nipype_pipeline.workflows.func_map_workflow import func_map_workflow
from swane.nipype_pipeline.workflows.venous_mr_workflow import venous_mr_workflow
from swane.nipype_pipeline.workflows.ct_angiography_workflow import (
    ct_angiography_workflow,
)
from swane.nipype_pipeline.workflows.dti_preproc_workflow import dti_preproc_workflow
from swane.nipype_pipeline.workflows.dipy_dti_preproc_workflow import (
    dipy_dti_preproc_workflow,
)
from swane.nipype_pipeline.interfaces.dipy.DipyAtlasSLR import default_atlas_dir
from swane.nipype_pipeline.workflows.dipy_bundle_workflow import (
    dipy_bundle_workflow,
    DIPY_TRACT_ATLAS,
)
from swane.nipype_pipeline.workflows.seeg_ct_workflow import seeg_ct_workflow
from swane.nipype_pipeline.workflows.tractography_workflow import (
    tractography_workflow,
    SIDES,
)
from swane.config.preference_list import TRACTS
from swane.utils.DependencyManager import DependencyManager
from swane.utils.slicer_isolation import extension_module_dirs

DEBUG = False


# TODO error manager implementation
class MainWorkflow(CustomWorkflow):
    Result_DIR: str = RESULT_DIR

    is_resource_monitor: bool = False
    test_run: bool = False
    max_cpu: int = -1
    max_gpu: int = -1

    memory_gb: float = -1
    freesurfer_step: FreesurferStep = FreesurferStep.DISABLED
    is_hippo_amyg_labels: bool = False
    is_synthseg_fast: bool = False
    # recon-all output location; launch_freesurfer_analysis defaults it to
    # <base_dir>/FS, Subject.start_workflow may move it (set_freesurfer_location)
    freesurfer_subjects_dir: str = None
    freesurfer_subject_id: str = FS_DIR
    is_flat1: bool = False
    is_tractography: bool = False
    is_tissue_segmentation: bool = False
    is_slicer: bool = False
    is_fsl: bool = False
    t1: CustomWorkflow
    freesurfer: CustomWorkflow = None
    sym: CustomWorkflow
    flair: CustomWorkflow
    mni1: CustomWorkflow
    flat1: CustomWorkflow
    flair2d: CustomWorkflow
    t2_cor: CustomWorkflow
    mdc: CustomWorkflow
    asl: CustomWorkflow
    pet: CustomWorkflow
    ct_angiography: CustomWorkflow
    venous_mr: CustomWorkflow
    fMRI_restingf_state: CustomWorkflow
    fMRI: CustomWorkflow
    dti_preproc: CustomWorkflow
    seeg_ct_dir: CustomWorkflow
    name: str
    base_dir: str
    global_config: ConfigManager
    subject_config: ConfigManager
    dependency_manager: DependencyManager
    subject_input_state_list: SubjectInputStateList

    def __init__(
        self,
        name: str,
        base_dir: str,
        global_config: ConfigManager,
        subject_config: ConfigManager,
        dependency_manager: DependencyManager,
        subject_input_state_list: SubjectInputStateList,
        test_run: bool = False,
    ):
        """
        Create the Workflows and their sub-workflows based on the list of available data inputs

        Parameters
        ----------
        name : str
        base_dir : str
        global_config : ConfigManager
            The app global configurations.
        subject_config : ConfigManager
            The subject specific configurations.
        dependency_manager: DependencyManager
            The state of application dependency
        subject_input_state_list : SubjectInputStateList
            The list of all available input data from the DICOM directory.
        test_run : bool, optional
            If True, tweak heavy node parameters to speed up prerelease test
            runs at the cost of accuracy, without overriding options the user
            has explicitly configured. The default is False.

        """

        super().__init__(name, base_dir)

        self.test_run = test_run
        self.global_config = global_config
        self.subject_config = subject_config
        self.dependency_manager = dependency_manager
        self.subject_input_state_list = subject_input_state_list

        if not subject_input_state_list.is_ref_loaded:
            return

        self.set_resources_configuration()
        self.set_analyses_request()

        self.launch_3dt1_analysis()
        self.launch_freesurfer_analysis()
        self.launch_3dflair_analysis()
        self.launch_flat1_analysis()
        self.launch_2dflair_analysis()
        self.launch_t2cor_analysis()
        self.launch_mdc_analysis()
        self.launch_asl_analysis()
        self.launch_pet_analysis()
        self.launch_ct_angiography_analysis()
        self.launch_venous_mr_analysis()
        self.launch_seeg_ct_analysis()
        self.launch_dti_analysis()
        self.launch_fMRI_task_analysis()
        self.launch_fMRI_resting_state_analysis()

        # Remove reference to original variables to prevent crash during subprocess spawn in MacOS
        # Maybe this can be solved setting fork subprocess method too
        self.global_config = None
        self.subject_config = None
        self.dependency_manager = None
        self.subject_input_state_list = None

    def set_resources_configuration(self):
        # CPU cores and memory management
        self.is_resource_monitor = self.global_config.getboolean_safe(
            GlobalPrefCategoryList.PERFORMANCE, "resource_monitor"
        )
        self.max_cpu = self.global_config.getint_safe(
            GlobalPrefCategoryList.PERFORMANCE, "max_subj_cpu"
        )
        # A configuration from another computer (copied ~/.SWANe, shared home,
        # resized VM) can hold more cores than this one: never oversubscribe
        if self.max_cpu < 1 or self.max_cpu > ResourceManager.get_max_cpu():
            self.max_cpu = ResourceManager.get_max_cpu()

        # GPU management
        self.max_gpu = self.global_config.getint_safe(
            GlobalPrefCategoryList.PERFORMANCE, "max_subj_gpu"
        )
        if self.max_gpu < 0:
            from nipype.utils.gpu_count import gpu_count

            # The GPU of an Apple Silicon Mac is not among the NVIDIA ones
            self.max_gpu = 1 if ResourceManager.is_metal() else gpu_count()

        # RAM management
        self.memory_gb = self.global_config.getfloat_safe(
            GlobalPrefCategoryList.PERFORMANCE, "ram_gb"
        )

        try:
            # propagate global GPU setting in workflow setting: "cuda" means GPU,
            # with CUDA or with fsl-metal (see ResourceManager.is_metal)
            self.subject_config[DIL.DTI]["cuda"] = str(
                ResourceManager.is_gpu_usable()
                and self.global_config.getboolean_safe(
                    GlobalPrefCategoryList.PERFORMANCE, "cuda"
                )
            )
        except:
            self.subject_config[DIL.DTI]["cuda"] = "false"

        # self.subject_config.sections()

    def set_analyses_request(self):
        # Check for FreeSurfer requirement and request
        if self.dependency_manager.is_freesurfer():
            self.freesurfer_step = self.subject_config.get_workflow_freesurfer_pref()
            self.is_hippo_amyg_labels = (
                self.dependency_manager.is_freesurfer_matlab()
                and self.subject_config.get_workflow_hippo_pref()
            )
            self.is_synthseg_fast = (
                self.subject_config.get_workflow_synthseg_fast_pref()
            )

        # Check for FLAT1 requirement and request
        self.is_flat1 = (
            self.subject_config.getboolean_safe(DIL.T13D, "flat1")
            and self.subject_input_state_list[DIL.FLAIR3D].loaded
        )
        # Check for Tractography request
        self.is_tractography = self.subject_config.getboolean_safe(
            DIL.DTI, "tractography"
        )
        # Check if Slicer is installed to allow CT angiography segmente_endocranium
        self.is_slicer = self.dependency_manager.is_slicer(self.global_config)
        # Resting state fMRI runs on FSL (MELODIC) only
        self.is_fsl = self.dependency_manager.is_fsl()
        # The reference tissue segmentation runs once in ref_workflow, only if
        # at least one consumer will be built.
        self.is_tissue_segmentation = self.is_tissue_segmentation_needed()

    def is_tissue_segmentation_needed(self) -> bool:
        """
        Whether a consumer of the shared reference tissue segmentation will be
        built. Mirrors the gates of launch_flat1_analysis and
        launch_dipy_dti_analysis (tractography branch).
        """
        if self.is_flat1:
            return True

        if (
            self.subject_input_state_list[DIL.DTI].loaded
            and self.is_tractography
            and self.global_config.getenum_safe(
                GlobalPrefCategoryList.SYNTH, "tractography_engine"
            )
            == TractographyEngine.DIPY_RECOBUNDLES
        ):
            return True

        return False

    def launch_3dt1_analysis(self):
        ref_dir = self.subject_input_state_list.get_dicom_dir(DIL.T13D)
        self.t1 = ref_workflow(
            name=DIL.T13D.value.workflow_name,
            dicom_dir=ref_dir,
            config=self.subject_config[DIL.T13D],
            synth_config=self.global_config[GlobalPrefCategoryList.SYNTH],
            deskull_modality=DeskullModality.T1,
            max_cpu=self.max_cpu,
            test_run=self.test_run,
            tissue_segmentation=self.is_tissue_segmentation,
        )
        self.t1.long_name = "3D T1w analysis"
        self.add_nodes([self.t1])

        self.t1.sink_result(
            save_path=self.base_dir,
            result_node="outputnode",
            result_name="reference",
            sub_folder=self.Result_DIR,
        )
        self.t1.sink_result(
            save_path=self.base_dir,
            result_node="outputnode",
            result_name="reference_brain",
            sub_folder=self.Result_DIR,
        )

    def ensure_sym_registration(self) -> None:
        """
        Build the shared nonlinear registration to the symmetric atlas ("sym")
        once. It feeds the asymmetry index for both PET and ASL, so it is
        created lazily by the first requester; a second attempt would make
        nipype raise on a duplicate node, hence the idempotency guard.
        """
        if getattr(self, "sym", None) is not None:
            return

        # Non linear registration for Asymmetry Index
        self.sym = nonlinear_reg_workflow(
            name="sym",
            synth_config=self.global_config[GlobalPrefCategoryList.SYNTH],
            max_cpu=self.max_cpu,
            test_run=self.test_run,
        )
        self.sym.long_name = "Symmetric atlas registration"

        sym_inputnode = self.sym.get_node("inputnode")
        from swane.utils.templates import get_swane_template

        sym_inputnode.inputs.atlas = get_swane_template(
            name="MNI152NLin2009cSym", resolution=1, desc="brain", enforce_las=True
        )
        self.connect(
            self.t1, "outputnode.reference_brain", self.sym, "inputnode.in_file"
        )

    @property
    def freesurfer_dir(self) -> str:
        """
        Returns
        -------
        The recon-all subject folder
        """
        return os.path.join(
            self.freesurfer_subjects_dir or self.base_dir, self.freesurfer_subject_id
        )

    def set_freesurfer_location(self, subjects_dir: str, subject_id: str):
        """
        Move the recon-all output to subjects_dir/subject_id.

        Called after workflow generation, once the subject decided where its
        FreeSurfer run lives. The graph is touched only when the FreeSurfer
        workflow runs recon-all.

        Parameters
        ----------
        subjects_dir: str
            The FreeSurfer SUBJECTS_DIR
        subject_id: str
            The FreeSurfer subject name
        """
        self.freesurfer_subjects_dir = subjects_dir
        self.freesurfer_subject_id = subject_id
        freesurfer = getattr(self, "freesurfer", None)
        if freesurfer is None or not self.freesurfer_step.has_surface():
            return
        freesurfer.get_node("inputnode").inputs.subjects_dir = subjects_dir
        freesurfer.get_node("recon_all_recon1").inputs.subject_id = subject_id

    def launch_freesurfer_analysis(self):
        if self.freesurfer_step == FreesurferStep.DISABLED:
            return

        # FreeSurfer analysis
        self.freesurfer = freesurfer_workflow(
            name="freesurfer",
            step=self.freesurfer_step,
            is_hippo_amyg_labels=self.is_hippo_amyg_labels,
            synthseg_fast=self.is_synthseg_fast,
            max_cpu=self.max_cpu,
            synth_config=self.global_config[GlobalPrefCategoryList.SYNTH],
            test_run=self.test_run,
        )
        self.freesurfer.long_name = "Freesurfer analysis"

        freesurfer_inputnode = self.freesurfer.get_node("inputnode")
        self.freesurfer_subjects_dir = self.base_dir
        freesurfer_inputnode.inputs.subjects_dir = self.freesurfer_subjects_dir
        self.connect(
            self.t1,
            "outputnode.uncorrected_reference",
            self.freesurfer,
            "inputnode.reference",
        )

        if self.freesurfer_step.has_surface():
            self.freesurfer.sink_result(
                save_path=self.base_dir,
                result_node="outputnode",
                result_name="pial",
                sub_folder=self.Result_DIR,
            )
            self.freesurfer.sink_result(
                save_path=self.base_dir,
                result_node="outputnode",
                result_name="white",
                sub_folder=self.Result_DIR,
            )
        if self.freesurfer_step.has_parcellation():
            self.freesurfer.sink_result(
                save_path=self.base_dir,
                result_node="outputnode",
                result_name="vol_label_file",
                sub_folder=self.Result_DIR,
            )
        if self.is_hippo_amyg_labels:
            regex_subs = [("-T1.*.mgz", ".mgz")]
            self.freesurfer.sink_result(
                save_path=self.base_dir,
                result_node="outputnode",
                result_name="lh_hippoAmygLabels",
                sub_folder=os.path.join(self.Result_DIR, "segmentHA"),
                regexp_substitutions=regex_subs,
            )
            self.freesurfer.sink_result(
                save_path=self.base_dir,
                result_node="outputnode",
                result_name="rh_hippoAmygLabels",
                sub_folder=os.path.join(self.Result_DIR, "segmentHA"),
                regexp_substitutions=regex_subs,
            )

    def launch_3dflair_analysis(self):
        if not self.subject_input_state_list[DIL.FLAIR3D].loaded:
            return

        # 3D Flair analysis
        flair_dir = self.subject_input_state_list.get_dicom_dir(DIL.FLAIR3D)
        self.flair = linear_reg_workflow(
            name=DIL.FLAIR3D.value.workflow_name,
            dicom_dir=flair_dir,
            config=self.subject_config[DIL.FLAIR3D],
            synth_config=self.global_config[GlobalPrefCategoryList.SYNTH],
            bias_field_correction=True,
            deskull_modality=DeskullModality.FLAIR,
            max_cpu=self.max_cpu,
            test_run=self.test_run,
        )
        self.flair.long_name = "3D Flair analysis"
        self.add_nodes([self.flair])

        flair_inputnode = self.flair.get_node("inputnode")
        flair_inputnode.inputs.output_name = "flair"
        self.connect(self.t1, "outputnode.reference", self.flair, "inputnode.reference")
        self.connect(
            self.t1,
            "outputnode.reference_brain",
            self.flair,
            "inputnode.reference_brain",
        )

        self.flair.sink_result(
            save_path=self.base_dir,
            result_node="outputnode",
            result_name="registered_file",
            sub_folder=self.Result_DIR,
        )

        self.flair.sink_result(
            save_path=self.base_dir,
            result_node="outputnode",
            result_name="registered_file_brain",
            sub_folder=self.Result_DIR,
        )

    def ensure_mni1_registration(self) -> str:
        """
        Build the shared nonlinear registration to the MNI1mm atlas (``mni1``)
        once. It feeds both FLAT1 and DTI tractography, so it is created lazily
        by the first requester; a second attempt would make nipype raise on a
        duplicate node, hence the idempotency guard.

        Returns
        -------
        mni1_path : str
            The MNI1mm brain atlas path (also needed as a FLAT1 input).
        """
        from swane.utils.templates import get_swane_template

        mni1_path = get_swane_template(
            name="MNI152NLin6Asym", resolution=1, desc="brain", enforce_las=True
        )

        if getattr(self, "mni1", None) is not None:
            return mni1_path

        # Non linear registration to MNI1mm Atlas (shared by FLAT1 and DTI)
        self.mni1 = nonlinear_reg_workflow(
            name="mni1",
            synth_config=self.global_config[GlobalPrefCategoryList.SYNTH],
            max_cpu=self.max_cpu,
            test_run=self.test_run,
        )
        self.mni1.long_name = "MNI atlas registration"

        mni1_inputnode = self.mni1.get_node("inputnode")
        mni1_inputnode.inputs.atlas = mni1_path
        self.connect(
            self.t1, "outputnode.reference_brain", self.mni1, "inputnode.in_file"
        )

        return mni1_path

    def launch_flat1_analysis(self):
        if not self.is_flat1:
            return

        mni1_path = self.ensure_mni1_registration()

        # FLAT1 analysis
        self.flat1 = flat1_workflow(
            name="FLAT1",
            mni1_dir=mni1_path,
            synth_config=self.global_config[GlobalPrefCategoryList.SYNTH],
        )
        self.flat1.long_name = "FLAT1 analysis"

        self.connect(
            self.t1,
            "outputnode.uncorrected_reference_brain",
            self.flat1,
            "inputnode.reference_brain",
        )
        self.connect(
            self.t1,
            "outputnode.tissue_pve",
            self.flat1,
            "inputnode.tissue_pve",
        )
        self.connect(
            self.t1,
            "outputnode.tissue_restored",
            self.flat1,
            "inputnode.tissue_restored",
        )
        self.connect(
            self.flair,
            "outputnode.uncorrected_registered_file_brain",
            self.flat1,
            "inputnode.flair_brain",
        )
        self.connect(
            self.mni1,
            "outputnode.fieldcoeff_file",
            self.flat1,
            "inputnode.ref_2_mni1_warp",
        )
        self.connect(
            self.mni1,
            "outputnode.inverse_warp",
            self.flat1,
            "inputnode.ref_2_mni1_inverse_warp",
        )

        self.flat1.sink_result(
            save_path=self.base_dir,
            result_node="outputnode",
            result_name="extension_z",
            sub_folder=self.Result_DIR,
        )
        self.flat1.sink_result(
            save_path=self.base_dir,
            result_node="outputnode",
            result_name="junction_z",
            sub_folder=self.Result_DIR,
        )
        self.flat1.sink_result(
            save_path=self.base_dir,
            result_node="outputnode",
            result_name="binary_flair",
            sub_folder=self.Result_DIR,
        )

    def launch_2dflair_analysis(self):
        for plane in Planes:
            if (
                DIL["FLAIR2D_%s" % plane.name] in self.subject_input_state_list
                and self.subject_input_state_list[DIL["FLAIR2D_%s" % plane.name]].loaded
            ):
                flair_dir = self.subject_input_state_list.get_dicom_dir(
                    DIL["FLAIR2D_%s" % plane.name]
                )
                self.flair2d = linear_reg_workflow(
                    name=DIL["FLAIR2D_%s" % plane.name].value.workflow_name,
                    dicom_dir=flair_dir,
                    config=None,
                    is_volumetric=False,
                    synth_config=self.global_config[GlobalPrefCategoryList.SYNTH],
                    deskull_modality=DeskullModality.FLAIR,
                    max_cpu=self.max_cpu,
                    test_run=self.test_run,
                )
                self.flair2d.long_name = "2D %s FLAIR analysis" % plane.value
                self.add_nodes([self.flair2d])

                flair2d_inputnode = self.flair2d.get_node("inputnode")
                flair2d_inputnode.inputs.output_name = "flair2d_%s" % plane.value
                self.connect(
                    self.t1, "outputnode.reference", self.flair2d, "inputnode.reference"
                )
                self.connect(
                    self.t1,
                    "outputnode.reference_brain",
                    self.flair2d,
                    "inputnode.reference_brain",
                )

                self.flair2d.sink_result(
                    save_path=self.base_dir,
                    result_node="outputnode",
                    result_name="registered_file_brain",
                    sub_folder=self.Result_DIR,
                )

    def launch_t2cor_analysis(self):
        if (
            not DIL.T2_COR in self.subject_input_state_list
            or not self.subject_input_state_list[DIL.T2_COR].loaded
        ):
            return

        t2_cor_dir = self.subject_input_state_list.get_dicom_dir(DIL.T2_COR)
        self.t2_cor = linear_reg_workflow(
            name=DIL.T2_COR.value.workflow_name,
            dicom_dir=t2_cor_dir,
            config=None,
            is_volumetric=True,  # perform better with volumetric settings
            is_partial_coverage=True,
            synth_config=self.global_config[GlobalPrefCategoryList.SYNTH],
            deskull_modality=DeskullModality.T2,
            max_cpu=self.max_cpu,
            test_run=self.test_run,
        )
        self.t2_cor.long_name = "2D coronal T2 analysis"
        self.add_nodes([self.t2_cor])

        t2_cor_inputnode = self.t2_cor.get_node("inputnode")
        t2_cor_inputnode.inputs.output_name = "t2_cor"
        self.connect(
            self.t1, "outputnode.reference", self.t2_cor, "inputnode.reference"
        )
        self.connect(
            self.t1,
            "outputnode.reference_brain",
            self.t2_cor,
            "inputnode.reference_brain",
        )
        self.connect(
            self.t1, "outputnode.ref_mask", self.t2_cor, "inputnode.brain_mask"
        )

        self.t2_cor.sink_result(
            save_path=self.base_dir,
            result_node="outputnode",
            result_name="registered_file",
            sub_folder=self.Result_DIR,
        )

        self.t2_cor.sink_result(
            save_path=self.base_dir,
            result_node="outputnode",
            result_name="registered_file_brain",
            sub_folder=self.Result_DIR,
        )

    def launch_mdc_analysis(self):
        if not self.subject_input_state_list[DIL.MDC].loaded:
            return

        # MDC analysis
        mdc_dir = self.subject_input_state_list.get_dicom_dir(DIL.MDC)
        self.mdc = linear_reg_workflow(
            name=DIL.MDC.value.workflow_name,
            dicom_dir=mdc_dir,
            config=self.subject_config[DIL.MDC],
            synth_config=self.global_config[GlobalPrefCategoryList.SYNTH],
            bias_field_correction=True,
            deskull_modality=DeskullModality.T1,
            max_cpu=self.max_cpu,
            test_run=self.test_run,
        )
        self.mdc.long_name = "Post-contrast 3D T1w analysis"
        self.add_nodes([self.mdc])

        mdc_inputnode = self.mdc.get_node("inputnode")
        mdc_inputnode.inputs.output_name = "mdc"
        self.connect(
            self.t1, "outputnode.reference_brain", self.mdc, "inputnode.reference_brain"
        )
        self.connect(self.t1, "outputnode.reference", self.mdc, "inputnode.reference")

        self.mdc.sink_result(
            save_path=self.base_dir,
            result_node="outputnode",
            result_name="registered_file",
            sub_folder=self.Result_DIR,
        )

        self.mdc.sink_result(
            save_path=self.base_dir,
            result_node="outputnode",
            result_name="registered_file_brain",
            sub_folder=self.Result_DIR,
        )

    def launch_asl_analysis(self):
        if not self.subject_input_state_list[DIL.ASL].loaded:
            return

        # ASL analysis
        asl_dir = self.subject_input_state_list.get_dicom_dir(DIL.ASL)
        self.asl = func_map_workflow(
            name=DIL.ASL.value.workflow_name,
            dicom_dir=asl_dir,
            freesurfer_step=self.freesurfer_step,
            config=self.subject_config[DIL.ASL],
            synth_config=self.global_config[GlobalPrefCategoryList.SYNTH],
            max_cpu=self.max_cpu,
            test_run=self.test_run,
        )
        self.asl.long_name = "Arterial Spin Labelling analysis"

        self.connect(self.t1, "outputnode.reference", self.asl, "inputnode.reference")
        self.connect(self.t1, "outputnode.ref_mask", self.asl, "inputnode.brain_mask")

        self.asl.sink_result(
            save_path=self.base_dir,
            result_node="outputnode",
            result_name="registered_file",
            sub_folder=self.Result_DIR,
        )

        if self.freesurfer_step.has_surface():
            self.connect(
                self.freesurfer,
                "outputnode.subjects_dir",
                self.asl,
                "inputnode.freesurfer_subjects_dir",
            )
            self.connect(
                self.freesurfer,
                "outputnode.subject_id",
                self.asl,
                "inputnode.freesurfer_subject_id",
            )
            self.asl.sink_result(
                save_path=self.base_dir,
                result_node="outputnode",
                result_name="surf_lh",
                sub_folder=self.Result_DIR,
            )
            self.asl.sink_result(
                save_path=self.base_dir,
                result_node="outputnode",
                result_name="surf_rh",
                sub_folder=self.Result_DIR,
            )
        if self.freesurfer_step.has_parcellation():
            self.connect(
                self.freesurfer, "outputnode.bgROI", self.asl, "inputnode.bgROI"
            )

            self.asl.sink_result(
                save_path=self.base_dir,
                result_node="outputnode",
                result_name="zscore",
                sub_folder=self.Result_DIR,
            )

            if self.freesurfer_step.has_surface():
                self.asl.sink_result(
                    save_path=self.base_dir,
                    result_node="outputnode",
                    result_name="zscore_surf_lh",
                    sub_folder=self.Result_DIR,
                )
                self.asl.sink_result(
                    save_path=self.base_dir,
                    result_node="outputnode",
                    result_name="zscore_surf_rh",
                    sub_folder=self.Result_DIR,
                )

        if self.subject_config.getboolean_safe(DIL.ASL, "ai"):
            self.ensure_sym_registration()
            self.connect(
                self.sym,
                "outputnode.fieldcoeff_file",
                self.asl,
                "inputnode.ref_2_sym_warp",
            )
            self.connect(
                self.sym,
                "outputnode.inverse_warp",
                self.asl,
                "inputnode.ref_2_sym_invwarp",
            )

            self.asl.sink_result(
                save_path=self.base_dir,
                result_node="outputnode",
                result_name="ai",
                sub_folder=self.Result_DIR,
            )

            if self.freesurfer_step.has_surface():
                self.asl.sink_result(
                    save_path=self.base_dir,
                    result_node="outputnode",
                    result_name="ai_surf_lh",
                    sub_folder=self.Result_DIR,
                )
                self.asl.sink_result(
                    save_path=self.base_dir,
                    result_node="outputnode",
                    result_name="ai_surf_rh",
                    sub_folder=self.Result_DIR,
                )

    def launch_pet_analysis(self):
        if not self.subject_input_state_list[
            DIL.PET
        ].loaded:  # and check_input['ct_brain']:
            return

        # PET analysis
        pet_dir = self.subject_input_state_list.get_dicom_dir(DIL.PET)
        self.pet = func_map_workflow(
            name=DIL.PET.value.workflow_name,
            dicom_dir=pet_dir,
            freesurfer_step=self.freesurfer_step,
            config=self.subject_config[DIL.PET],
            synth_config=self.global_config[GlobalPrefCategoryList.SYNTH],
            max_cpu=self.max_cpu,
            test_run=self.test_run,
        )
        self.pet.long_name = "Pet analysis"

        self.connect(self.t1, "outputnode.reference", self.pet, "inputnode.reference")
        self.connect(self.t1, "outputnode.ref_mask", self.pet, "inputnode.brain_mask")

        self.pet.sink_result(
            save_path=self.base_dir,
            result_node="outputnode",
            result_name="registered_file",
            sub_folder=self.Result_DIR,
        )

        if self.freesurfer_step.has_surface():
            self.connect(
                self.freesurfer,
                "outputnode.subjects_dir",
                self.pet,
                "inputnode.freesurfer_subjects_dir",
            )
            self.connect(
                self.freesurfer,
                "outputnode.subject_id",
                self.pet,
                "inputnode.freesurfer_subject_id",
            )
            self.pet.sink_result(
                save_path=self.base_dir,
                result_node="outputnode",
                result_name="surf_lh",
                sub_folder=self.Result_DIR,
            )
            self.pet.sink_result(
                save_path=self.base_dir,
                result_node="outputnode",
                result_name="surf_rh",
                sub_folder=self.Result_DIR,
            )

        if self.freesurfer_step.has_parcellation():
            self.connect(
                self.freesurfer, "outputnode.bgROI", self.pet, "inputnode.bgROI"
            )
            self.pet.sink_result(
                save_path=self.base_dir,
                result_node="outputnode",
                result_name="zscore",
                sub_folder=self.Result_DIR,
            )

            if self.freesurfer_step.has_surface():
                self.pet.sink_result(
                    save_path=self.base_dir,
                    result_node="outputnode",
                    result_name="zscore_surf_lh",
                    sub_folder=self.Result_DIR,
                )
                self.pet.sink_result(
                    save_path=self.base_dir,
                    result_node="outputnode",
                    result_name="zscore_surf_rh",
                    sub_folder=self.Result_DIR,
                )

        if self.subject_config.getboolean_safe(DIL.PET, "ai"):
            self.ensure_sym_registration()
            self.connect(
                self.sym,
                "outputnode.fieldcoeff_file",
                self.pet,
                "inputnode.ref_2_sym_warp",
            )
            self.connect(
                self.sym,
                "outputnode.inverse_warp",
                self.pet,
                "inputnode.ref_2_sym_invwarp",
            )

            self.pet.sink_result(
                save_path=self.base_dir,
                result_node="outputnode",
                result_name="ai",
                sub_folder=self.Result_DIR,
            )

            if self.freesurfer_step.has_surface():
                self.pet.sink_result(
                    save_path=self.base_dir,
                    result_node="outputnode",
                    result_name="ai_surf_lh",
                    sub_folder=self.Result_DIR,
                )
                self.pet.sink_result(
                    save_path=self.base_dir,
                    result_node="outputnode",
                    result_name="ai_surf_rh",
                    sub_folder=self.Result_DIR,
                )

    def launch_ct_angiography_analysis(self):
        if (
            not self.is_slicer
            or not DIL.CT_ANGIOGRAPHY in self.subject_input_state_list
            or not self.subject_input_state_list[DIL.CT_ANGIOGRAPHY].loaded
            or not self.subject_input_state_list[DIL.CT_ANGIOGRAPHY2].loaded
        ):
            return

        # CT angiography analysis
        ct_angiography_dir = self.subject_input_state_list.get_dicom_dir(
            DIL.CT_ANGIOGRAPHY
        )
        contrast_ct_dir = [
            self.subject_input_state_list.get_dicom_dir(DIL.CT_ANGIOGRAPHY2)
        ]
        if self.subject_input_state_list[DIL.CT_ANGIOGRAPHY3].loaded:
            contrast_ct_dir.append(
                self.subject_input_state_list.get_dicom_dir(DIL.CT_ANGIOGRAPHY3)
            )
        if self.subject_input_state_list[DIL.CT_ANGIOGRAPHY4].loaded:
            contrast_ct_dir.append(
                self.subject_input_state_list.get_dicom_dir(DIL.CT_ANGIOGRAPHY4)
            )
        self.ct_angiography = ct_angiography_workflow(
            DIL.CT_ANGIOGRAPHY.value.workflow_name,
            ct_angiography_dir=ct_angiography_dir,
            config=self.subject_config[DIL.CT_ANGIOGRAPHY],
            synth_config=self.global_config[GlobalPrefCategoryList.SYNTH],
            contrast_ct_dir=contrast_ct_dir,
            slicer_path=self.global_config.get_slicer_path(),
            slicer_module_paths=extension_module_dirs(
                self.global_config.get_slicer_extensions_state(),
                DependencyManager.SLICER_MODULES,
            ),
            max_cpu=self.max_cpu,
            test_run=self.test_run,
        )
        self.ct_angiography.long_name = "CT angiography analysis"

        self.connect(
            self.t1,
            "outputnode.reference_brain",
            self.ct_angiography,
            "inputnode.reference_brain",
        )
        self.connect(
            self.t1, "outputnode.reference", self.ct_angiography, "inputnode.reference"
        )

        self.ct_angiography.sink_result(
            save_path=self.base_dir,
            result_node="outputnode",
            result_name="veins",
            sub_folder=self.Result_DIR,
        )
        self.ct_angiography.sink_result(
            save_path=self.base_dir,
            result_node="outputnode",
            result_name="basal",
            sub_folder=self.Result_DIR,
            regexp_substitutions=[
                (rf"[^{re.escape(os.sep)}]+$", "r-ct_noncontrast.nii.gz")
            ],
        )

    def launch_venous_mr_analysis(self):
        if (
            not DIL.VENOUS_MR in self.subject_input_state_list
            or not self.subject_input_state_list[DIL.VENOUS_MR].loaded
            or not self.subject_input_state_list[DIL.VENOUS_MR].volumes
            + self.subject_input_state_list[DIL.VENOUS_MR2].volumes
            == 2
        ):
            return

        # Venous MRA analysis
        venous_mr_dir = self.subject_input_state_list.get_dicom_dir(DIL.VENOUS_MR)
        venous2_mr_dir = None
        if self.subject_input_state_list[DIL.VENOUS_MR2].loaded:
            venous2_mr_dir = self.subject_input_state_list.get_dicom_dir(DIL.VENOUS_MR2)
        self.venous_mr = venous_mr_workflow(
            DIL.VENOUS_MR.value.workflow_name,
            venous_mr_dir=venous_mr_dir,
            config=self.subject_config[DIL.VENOUS_MR],
            venous2_mr_dir=venous2_mr_dir,
            synth_config=self.global_config[GlobalPrefCategoryList.SYNTH],
            deskull_modality=DeskullModality.VENOUS,
            max_cpu=self.max_cpu,
            test_run=self.test_run,
        )
        self.venous_mr.long_name = "Venous MRA analysis"

        self.connect(
            self.t1,
            "outputnode.reference_brain",
            self.venous_mr,
            "inputnode.reference_brain",
        )
        self.connect(
            self.t1, "outputnode.reference", self.venous_mr, "inputnode.reference"
        )

        self.venous_mr.sink_result(
            save_path=self.base_dir,
            result_node="outputnode",
            result_name="veins",
            sub_folder=self.Result_DIR,
        )

    def launch_seeg_ct_analysis(self):
        if (
            not DIL.SEEG_CT in self.subject_input_state_list
            or not self.subject_input_state_list[DIL.SEEG_CT].loaded
        ):
            return

        # SEEG CT analysis
        seeg_ct_dir = self.subject_input_state_list.get_dicom_dir(DIL.SEEG_CT)
        self.seeg_ct_dir = seeg_ct_workflow(
            DIL.SEEG_CT.value.workflow_name,
            seeg_ct_dir=seeg_ct_dir,
            config=self.subject_config[DIL.SEEG_CT],
            synth_config=self.global_config[GlobalPrefCategoryList.SYNTH],
            max_cpu=self.max_cpu,
            test_run=self.test_run,
        )
        self.seeg_ct_dir.long_name = "SEEG CT analysis"

        self.connect(
            self.t1,
            "outputnode.reference_brain",
            self.seeg_ct_dir,
            "inputnode.reference_brain",
        )
        self.connect(
            self.t1, "outputnode.reference", self.seeg_ct_dir, "inputnode.reference"
        )
        self.connect(
            self.t1, "outputnode.ref_mask", self.seeg_ct_dir, "inputnode.brain_mask"
        )

        self.seeg_ct_dir.sink_result(
            save_path=self.base_dir,
            result_node="outputnode",
            result_name="electrodes",
            sub_folder=self.Result_DIR,
        )

    def launch_dti_analysis(self):
        if not self.subject_input_state_list[DIL.DTI].loaded:
            return

        # DTI analysis
        dti_dir = self.subject_input_state_list.get_dicom_dir(DIL.DTI)

        tractography_engine = self.global_config.getenum_safe(
            GlobalPrefCategoryList.SYNTH, "tractography_engine"
        )
        if tractography_engine == TractographyEngine.DIPY_RECOBUNDLES:
            self.launch_dipy_dti_analysis(dti_dir)
            return

        self.dti_preproc = dti_preproc_workflow(
            name=DIL.DTI.value.workflow_name,
            dti_dir=dti_dir,
            config=self.subject_config[DIL.DTI],
            max_cpu=self.max_cpu,
            synth_config=self.global_config[GlobalPrefCategoryList.SYNTH],
            deskull_modality=DeskullModality.NODIF,
            test_run=self.test_run,
        )
        self.dti_preproc.long_name = "Diffusion Tensor Imaging preprocessing"
        self.connect(
            self.t1,
            "outputnode.reference_brain",
            self.dti_preproc,
            "inputnode.reference_brain",
        )
        self.connect(
            self.t1, "outputnode.reference", self.dti_preproc, "inputnode.reference"
        )

        self.dti_preproc.sink_result(
            save_path=self.base_dir,
            result_node="outputnode",
            result_name="FA",
            sub_folder=self.Result_DIR,
        )

        if self.is_tractography:
            # The MNI->reference nonlinear warp is the same registration FLAT1
            # relies on: reuse the shared mni1 workflow instead of recomputing
            # it inside dti_preproc. It must run whenever tractography is on,
            # even if no tract is selected.
            self.ensure_mni1_registration()

            for tract in TRACTS.keys():
                try:
                    if not self.subject_config.getboolean_safe(DIL.DTI, tract):
                        continue
                except:
                    continue

                tract_workflow = tractography_workflow(
                    name=tract,
                    config=self.subject_config[DIL.DTI],
                    synth_config=self.global_config[GlobalPrefCategoryList.SYNTH],
                    test_run=self.test_run,
                )
                if tract_workflow is not None:
                    tract_workflow.long_name = TRACTS[tract][0] + " tractography"
                    self.connect(
                        self.dti_preproc,
                        "outputnode.fsamples",
                        tract_workflow,
                        "inputnode.fsamples",
                    )
                    self.connect(
                        self.dti_preproc,
                        "outputnode.nodiff_mask_file",
                        tract_workflow,
                        "inputnode.mask",
                    )
                    self.connect(
                        self.dti_preproc,
                        "outputnode.phsamples",
                        tract_workflow,
                        "inputnode.phsamples",
                    )
                    self.connect(
                        self.dti_preproc,
                        "outputnode.thsamples",
                        tract_workflow,
                        "inputnode.thsamples",
                    )
                    self.connect(
                        self.t1,
                        "outputnode.reference_brain",
                        tract_workflow,
                        "inputnode.reference_brain",
                    )
                    self.connect(
                        self.dti_preproc,
                        "outputnode.diff2ref_mat",
                        tract_workflow,
                        "inputnode.diff2ref_mat",
                    )
                    self.connect(
                        self.dti_preproc,
                        "outputnode.ref2diff_mat",
                        tract_workflow,
                        "inputnode.ref2diff_mat",
                    )
                    self.connect(
                        self.mni1,
                        "outputnode.inverse_warp",
                        tract_workflow,
                        "inputnode.mni2ref_warp",
                    )

                    for side in SIDES:
                        tract_workflow.sink_result(
                            save_path=self.base_dir,
                            result_node="outputnode",
                            result_name="waytotal_%s" % side,
                            sub_folder=os.path.join(self.Result_DIR, "dti"),
                        )
                        tract_workflow.sink_result(
                            save_path=self.base_dir,
                            result_node="outputnode",
                            result_name="fdt_paths_%s" % side,
                            sub_folder=os.path.join(self.Result_DIR, "dti"),
                        )

    def launch_dipy_dti_analysis(self, dti_dir):
        # dipy tractography engine: preprocessing to a global tractogram. New
        # dipy nodes implement HARD_CAP only, so the factory takes no
        # get_registration_node bounds its nipype-aware branch to max_cpu.
        self.dti_preproc = dipy_dti_preproc_workflow(
            name=DIL.DTI.value.workflow_name,
            dti_dir=dti_dir,
            config=self.subject_config[DIL.DTI],
            synth_config=self.global_config[GlobalPrefCategoryList.SYNTH],
            deskull_modality=DeskullModality.NODIF,
            max_cpu=self.max_cpu,
            test_run=self.test_run,
        )
        self.dti_preproc.long_name = "Diffusion Tensor Imaging preprocessing"
        self.connect(
            self.t1,
            "outputnode.reference_brain",
            self.dti_preproc,
            "inputnode.reference_brain",
        )
        self.connect(
            self.t1, "outputnode.reference", self.dti_preproc, "inputnode.reference"
        )

        self.dti_preproc.sink_result(
            save_path=self.base_dir,
            result_node="outputnode",
            result_name="FA",
            sub_folder=self.Result_DIR,
        )

        if self.is_tractography:
            # WM seed mask from the shared reference tissue segmentation.
            self.connect(
                self.t1,
                "outputnode.tissue_pve",
                self.dti_preproc,
                "inputnode.tissue_pve",
            )
            # Global tractogram outputs consumed by the per-tract bundle
            # workflows. The shared RecoBundles build ran once inside the preproc
            # workflow (chunker -> build MapNode); each tract below only
            # recognises from it, so the build is never repeated per tract.
            for result_name in ("tractogram", "tractogram_atlas", "atlas2native"):
                self.dti_preproc.sink_result(
                    save_path=self.base_dir,
                    result_node="outputnode",
                    result_name=result_name,
                    sub_folder=os.path.join(self.Result_DIR, "dti"),
                )

            atlas_dir = default_atlas_dir()
            num_threads = self.max_cpu if self.max_cpu and self.max_cpu > 0 else 1

            def add_bundle_workflow(tract, long_label):
                """Instantiate one per-tract dipy bundle workflow consuming the
                shared build, and sink its two reference-space .vtp results."""
                bundle_workflow = dipy_bundle_workflow(
                    name=tract,
                    num_threads=num_threads,
                )
                if bundle_workflow is None:
                    return
                bundle_workflow.long_name = long_label
                bundle_workflow.get_node("inputnode").inputs.atlas_dir = atlas_dir
                self.connect(
                    self.dti_preproc,
                    "outputnode.recobundles_builds",
                    bundle_workflow,
                    "inputnode.recobundles_builds",
                )
                self.connect(
                    self.dti_preproc,
                    "outputnode.recobundles_chunks",
                    bundle_workflow,
                    "inputnode.recobundles_chunks",
                )
                self.connect(
                    self.dti_preproc,
                    "outputnode.atlas2native",
                    bundle_workflow,
                    "inputnode.atlas2native",
                )
                # The confidence flag is the .conf.json sidecar the recovery
                # node always writes (low_confidence true/false), so a re-run
                # overwrites the sidecar of an earlier one.
                if tract == "fx":
                    for result_name in ("bundle_bilateral", "flag_bilateral"):
                        bundle_workflow.sink_result(
                            save_path=self.base_dir,
                            result_node="outputnode",
                            result_name=result_name,
                            sub_folder=os.path.join(self.Result_DIR, "dti"),
                        )
                else:
                    for side in SIDES:
                        for result_name in ("bundle_%s" % side, "flag_%s" % side):
                            bundle_workflow.sink_result(
                                save_path=self.base_dir,
                                result_node="outputnode",
                                result_name=result_name,
                                sub_folder=os.path.join(self.Result_DIR, "dti"),
                            )

            # The TRACTS checkboxes are shared with the FSL engine; only the
            # tracts with an HCP842 atlas counterpart get a dipy bundle workflow
            # (atr/str/cbd/cbp/cbt -- greyed on dipy -- and the non-bilateral
            # fma/fmi/mcp/ac have no counterpart, so dipy_bundle_workflow returns
            # None for them and they are skipped).
            for tract in TRACTS.keys():
                if tract not in DIPY_TRACT_ATLAS:
                    continue
                try:
                    if not self.subject_config.getboolean_safe(DIL.DTI, tract):
                        continue
                except Exception:
                    continue
                add_bundle_workflow(tract, TRACTS[tract][0] + " tractography")

            # The cingulum is a dipy-only checkbox (not in the shared TRACTS
            # list; greyed on FSL), mapping to the atlas C_L/C_R bundles.
            try:
                cingulum_selected = self.subject_config.getboolean_safe(
                    DIL.DTI, "cingulum"
                )
            except Exception:
                cingulum_selected = False
            if cingulum_selected:
                add_bundle_workflow("cingulum", "Cingulum tractography")

    def launch_fMRI_task_analysis(self):
        # Check for Task FMRI sequences
        for y in range(FMRI_NUM):

            if (
                not DIL["FMRI_%d" % y] in self.subject_input_state_list
                or not self.subject_input_state_list[DIL["FMRI_%d" % y]].loaded
            ):
                continue

            dicom_dir = self.subject_input_state_list.get_dicom_dir(DIL["FMRI_%d" % y])
            self.fMRI = fMRI_task_workflow(
                name=DIL["FMRI_%d" % y].value.workflow_name,
                dicom_dir=dicom_dir,
                config=self.subject_config[DIL["FMRI_%d" % y]],
                base_dir=self.base_dir,
                synth_config=self.global_config[GlobalPrefCategoryList.SYNTH],
                max_cpu=self.max_cpu,
                test_run=self.test_run,
            )
            self.fMRI.long_name = "Task fMRI analysis - %d" % y
            self.connect(
                self.t1,
                "outputnode.reference_brain",
                self.fMRI,
                "inputnode.reference_brain",
            )
            for thresh_i in range(1, 4):
                self.fMRI.sink_result(
                    save_path=self.base_dir,
                    result_node="outputnode",
                    result_name="threshold_file_cont1_thresh%d" % thresh_i,
                    sub_folder=os.path.join(self.Result_DIR, "fMRI"),
                    remove_mapnode_subdir=True,
                )
                if (
                    self.subject_config.getenum_safe(DIL["FMRI_%d" % y], "block_design")
                    == BlockDesign.RARB
                ):
                    self.fMRI.sink_result(
                        save_path=self.base_dir,
                        result_node="outputnode",
                        result_name="threshold_file_cont2_thresh%d" % thresh_i,
                        sub_folder=os.path.join(self.Result_DIR, "fMRI"),
                        remove_mapnode_subdir=True,
                    )

    def launch_fMRI_resting_state_analysis(self):
        # Check for Resting state FMRI sequences
        if (
            not self.is_fsl
            or not DIL.FMRI_RS in self.subject_input_state_list
            or not self.subject_input_state_list[DIL.FMRI_RS].loaded
        ):
            return

        dicom_dir = self.subject_input_state_list.get_dicom_dir(DIL.FMRI_RS)
        self.fMRI_resting_state = fMRI_resting_state_workflow(
            name=DIL.FMRI_RS.value.workflow_name,
            dicom_dir=dicom_dir,
            config=self.subject_config[DIL.FMRI_RS],
            base_dir=self.base_dir,
            synth_config=self.global_config[GlobalPrefCategoryList.SYNTH],
            max_cpu=self.max_cpu,
            test_run=self.test_run,
        )
        self.fMRI_resting_state.long_name = "Resting state fMRI analysis"
        self.connect(
            self.t1,
            "outputnode.reference_brain",
            self.fMRI_resting_state,
            "inputnode.reference_brain",
        )
        # The ICA-AROMA classification overview ("aroma_classification" on the
        # output node) is deliberately not saved in the results folder.
        self.fMRI_resting_state.sink_result(
            save_path=self.base_dir,
            result_node="outputnode",
            result_name="thresh_zstat_files",
            sub_folder=os.path.join(self.Result_DIR, "fMRI_resting_state"),
            remove_mapnode_subdir=True,
        )

        self.fMRI_resting_state.sink_result(
            save_path=self.base_dir,
            result_node="outputnode",
            result_name="ic_mix",
            sub_folder=os.path.join(self.Result_DIR, "fMRI_resting_state"),
            regexp_substitutions=[(r"melodic_mix$", "ica_mix")],
        )

        self.fMRI_resting_state.sink_result(
            save_path=self.base_dir,
            result_node="outputnode",
            result_name="ic_ft_mix",
            sub_folder=os.path.join(self.Result_DIR, "fMRI_resting_state"),
            regexp_substitutions=[(r"melodic_FTmix$", "ica_ftmix")],
        )

        self.fMRI_resting_state.sink_result(
            save_path=self.base_dir,
            result_node="outputnode",
            result_name="ic_tr_file",
            sub_folder=os.path.join(self.Result_DIR, "fMRI_resting_state"),
        )
