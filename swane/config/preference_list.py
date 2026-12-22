import os
from swane.utils.DataInputList import DataInputList, FMRI_NUM
from swane import __version__
from swane.utils.ResourceManager import ResourceManager

from swane.resources import strings
from swane.config.PreferenceEntry import PreferenceEntry
from swane.utils.LicenseReference import TOOL_IDS as LICENSE_TOOL_IDS
from swane.config.config_enums import *
from swane.config.dependency_policy import FSL_MANDATORY, default_engines
from swane.nipype_pipeline.workflows.workflow_constants import DIPY_TRACT_ATLAS

try:
    base_dir = os.path.abspath(os.path.join(os.environ["FSLDIR"], "data/xtract_data"))
    human_path = os.path.join(base_dir, "Human")
    HUMAN_path = os.path.join(base_dir, "HUMAN")

    if os.path.exists(human_path):
        # For FSL Version < 6.0.7
        XTRACT_DATA_DIR = human_path
    elif os.path.exists(HUMAN_path):
        # For FSL Version >= 6.0.7
        XTRACT_DATA_DIR = HUMAN_path
    else:
        XTRACT_DATA_DIR = ""
except:
    XTRACT_DATA_DIR = ""
DEFAULT_N_SAMPLES = 5000

TRACTS = {
    "af": ["Arcuate Fasciculus", "true", 0],
    "ar": ["Acoustic Radiation", "false", 0],
    "atr": ["Anterior Thalamic Radiation", "false", 0],
    "cbd": ["Cingulum subsection : Dorsal", "false", 0],
    "cbp": ["Cingulum subsection : Peri-genual", "false", 0],
    "cbt": ["Cingulum subsection : Temporal", "false", 0],
    "cst": ["Corticospinal Tract", "true", 0],
    "fa": ["Frontal Aslant", "false", 0],
    # TODO: fsl tract workflow does not handle non-bilateral tacts, so they are disabled for now
    # "fma": ["Forceps Major", "false", 0],
    # "fmi": ["Forceps Minor", "false", 0],
    # "mcp": ["Middle Cerebellar Peduncle", "false", 0],
    # "ac": ["Anterior Commissure", "false", 0],
    "fx": ["Fornix", "false", 0],
    "ilf": ["Inferior Longitudinal Fasciculus", "false", 0],
    "ifo": ["Inferior Fronto-Occipital Fasciculus", "false", 0],
    "mdlf": ["Middle Longitudinal Fasciculus", "false", 0],
    "or": ["Optic Radiation", "true", 0],
    "str": ["Superior Thalamic Radiation", "false", 0],
    "uf": ["Uncinate Fasciculus", "false", 0],
    "vof": ["Vertical Occipital Fasciculus", "false", 0],
}
structure_file = os.path.join(XTRACT_DATA_DIR, "structureList")
if os.path.exists(structure_file):
    with open(structure_file, "r") as file:
        for line in file.readlines():
            split = line.split(" ")
            tract_name = split[0][:-2]
            if tract_name in tuple(TRACTS.keys()):
                try:
                    TRACTS[tract_name][2] = int(float(split[1]) * 1000)
                except:
                    TRACTS[tract_name][2] = DEFAULT_N_SAMPLES

for k in list(TRACTS.keys()):
    if TRACTS[k][2] == 0:
        if k in DIPY_TRACT_ATLAS:
            # Not in the XTRACT data (e.g. FSL is not installed): the dipy engine
            # does not need it, and the FSL engine skips tracts whose XTRACT
            # protocol is missing.
            TRACTS[k][2] = DEFAULT_N_SAMPLES
        else:
            del TRACTS[k]

from psutil import virtual_memory
import math

# WORKFLOW_TYPES = ["Structural Workflow", "Morpho-Functional Workflow"]
# SLICER_EXTENSIONS = ["mrb", "mrml"]

# WORKFLOWS PREFERENCE LIST
WF_PREFERENCES = {}

category = DataInputList.T13D
WF_PREFERENCES[category] = {}
WF_PREFERENCES[category]["wf_type"] = PreferenceEntry(
    input_type=InputTypes.ENUM,
    hidden=True,
    label="Default workflow",
    value_enum=WorkflowTypes,
    default=WorkflowTypes.STRUCTURAL,
)
WF_PREFERENCES[category]["bet_bias_correction"] = PreferenceEntry(
    input_type=InputTypes.BOOLEAN,
    label="Bias reduction for skull removal",
    tooltip="Increase time with better results",
    default="false",
    pref_requirement={
        GlobalPrefCategoryList.SYNTH: [("deskull_engine", DeskullEngine.BET)]
    },
    pref_requirement_fail_tooltip="Only used when the brain extraction engine is FSL BET",
)
WF_PREFERENCES[category]["bet_thr"] = PreferenceEntry(
    input_type=InputTypes.FLOAT,
    label="Threshold value for skull removal",
    default=0.3,
    tooltip="Accepted values from 0 to 1, higher values are considered equal 1",
    range=[0, 1],
    pref_requirement={
        GlobalPrefCategoryList.SYNTH: [("deskull_engine", DeskullEngine.BET)]
    },
    pref_requirement_fail_tooltip="Only used when the brain extraction engine is FSL BET",
)
WF_PREFERENCES[category]["antspynet_thr"] = PreferenceEntry(
    input_type=InputTypes.FLOAT,
    label="antspynet brain-extraction threshold",
    default=0.5,
    tooltip="Probability threshold for the antspynet brain mask (0 to 1)",
    range=[0, 1],
    pref_requirement={
        GlobalPrefCategoryList.SYNTH: [("deskull_engine", DeskullEngine.ANTSPYNET)]
    },
    pref_requirement_fail_tooltip="Only used when the brain extraction engine is antspynet",
)
WF_PREFERENCES[category]["flat1"] = PreferenceEntry(
    input_type=InputTypes.BOOLEAN,
    label="FLAT1 analysis",
    default="true",
    input_requirement=[DataInputList.FLAIR3D],
    input_requirement_fail_tooltip="Requires both 3D T1w and 3D Flair",
    section=True,
)
WF_PREFERENCES[category]["freesurfer_step"] = PreferenceEntry(
    input_type=InputTypes.ENUM,
    label="FreeSurfer analysis step",
    value_enum=FreesurferStep,
    default=FreesurferStep.DISABLED,
    dependency="is_freesurfer",
    dependency_fail_tooltip="Requires Freesurfer analysis",
    option_dependency={
        FreesurferStep.SYNTHSEG: [
            "is_freesurfer_synth",
            "Synth tools recon-all requires FreeSurfer 8.1.0",
        ]
    },
    option_pref_requirement={
        FreesurferStep.SYNTHSEG: {
            GlobalPrefCategoryList.PERFORMANCE: [
                ("ram_gb", ResourceManager.synth_seg_ram_requirements())
            ]
        },
    },
    option_pref_requirement_fail_tooltip={
        FreesurferStep.SYNTHSEG: "SynthStrip requires at least %.1f GB RAM"
        % ResourceManager.synth_seg_ram_requirements(),
    },
    section=True,
)

WF_PREFERENCES[category]["hippo_amyg_labels"] = PreferenceEntry(
    input_type=InputTypes.BOOLEAN,
    label="FreeSurfer hippocampal and amygdala subfields",
    default="false",
    dependency="is_freesurfer_matlab",
    dependency_fail_tooltip="Matlab Runtime not detected",
    pref_requirement={
        DataInputList.T13D: [
            (
                "freesurfer_step",
                [
                    FreesurferStep.RECONALL,
                    FreesurferStep.AUTORECON_PIAL,
                ],
            )
        ]
    },
    pref_requirement_fail_tooltip="Requires Freesurfer Surfaces",
)

WF_PREFERENCES[category]["synthseg_fast"] = PreferenceEntry(
    input_type=InputTypes.BOOLEAN,
    label="Use SynthSeg fast mode",
    tooltip="Faster and uses less RAM, but is less accurate.",
    default="false",
    pref_requirement={
        DataInputList.T13D: [("freesurfer_step", FreesurferStep.SYNTHSEG)]
    },
    pref_requirement_fail_tooltip="Requires FreeSurfer analysis step set to SynthSeg",
)

category = DataInputList.FLAIR3D
WF_PREFERENCES[category] = {}
WF_PREFERENCES[category]["bet_bias_correction"] = WF_PREFERENCES[DataInputList.T13D][
    "bet_bias_correction"
]
WF_PREFERENCES[category]["bet_thr"] = PreferenceEntry(
    input_type=InputTypes.FLOAT,
    label="Threshold value for skull removal",
    default=0.5,
    tooltip="Accepted values from 0 to 1, higher values are considered equal 1",
    range=[0, 1],
    pref_requirement={
        GlobalPrefCategoryList.SYNTH: [("deskull_engine", DeskullEngine.BET)]
    },
    pref_requirement_fail_tooltip="Only used when the brain extraction engine is FSL BET",
)
WF_PREFERENCES[category]["antspynet_thr"] = PreferenceEntry(
    input_type=InputTypes.FLOAT,
    label="antspynet brain-extraction threshold",
    default=0.5,
    tooltip="Probability threshold for the antspynet brain mask (0 to 1)",
    range=[0, 1],
    pref_requirement={
        GlobalPrefCategoryList.SYNTH: [("deskull_engine", DeskullEngine.ANTSPYNET)]
    },
    pref_requirement_fail_tooltip="Only used when the brain extraction engine is antspynet",
)

category = DataInputList.MDC
WF_PREFERENCES[category] = {}
WF_PREFERENCES[category]["bet_bias_correction"] = WF_PREFERENCES[DataInputList.T13D][
    "bet_bias_correction"
]
WF_PREFERENCES[category]["bet_thr"] = PreferenceEntry(
    input_type=InputTypes.FLOAT,
    label="Threshold value for skull removal",
    default=0.5,
    tooltip="Accepted values from 0 to 1, higher values are considered equal 1",
    range=[0, 1],
    pref_requirement={
        GlobalPrefCategoryList.SYNTH: [("deskull_engine", DeskullEngine.BET)]
    },
    pref_requirement_fail_tooltip="Only used when the brain extraction engine is FSL BET",
)
WF_PREFERENCES[category]["antspynet_thr"] = PreferenceEntry(
    input_type=InputTypes.FLOAT,
    label="antspynet brain-extraction threshold",
    default=0.5,
    tooltip="Probability threshold for the antspynet brain mask (0 to 1)",
    range=[0, 1],
    pref_requirement={
        GlobalPrefCategoryList.SYNTH: [("deskull_engine", DeskullEngine.ANTSPYNET)]
    },
    pref_requirement_fail_tooltip="Only used when the brain extraction engine is antspynet",
)

category = DataInputList.VENOUS_MR
WF_PREFERENCES[category] = {}
WF_PREFERENCES[category]["bet_thr"] = PreferenceEntry(
    input_type=InputTypes.FLOAT,
    label="Threshold value for skull removal",
    default=0.4,
    tooltip="Accepted values from 0 to 1, higher values are considered equal 1",
    range=[0, 1],
    pref_requirement={
        GlobalPrefCategoryList.SYNTH: [("deskull_engine", DeskullEngine.BET)]
    },
    pref_requirement_fail_tooltip="Only used when the brain extraction engine is FSL BET",
)
WF_PREFERENCES[category]["antspynet_thr"] = PreferenceEntry(
    input_type=InputTypes.FLOAT,
    label="antspynet brain-extraction threshold",
    default=0.5,
    tooltip="Probability threshold for the antspynet brain mask (0 to 1)",
    range=[0, 1],
    pref_requirement={
        GlobalPrefCategoryList.SYNTH: [("deskull_engine", DeskullEngine.ANTSPYNET)]
    },
    pref_requirement_fail_tooltip="Only used when the brain extraction engine is antspynet",
)
WF_PREFERENCES[category]["vein_detection_mode"] = PreferenceEntry(
    input_type=InputTypes.ENUM,
    label="Venous volume detection mode",
    value_enum=VeinDetectionMode,
    default=VeinDetectionMode.KURTOSIS,
)
WF_PREFERENCES[category]["vein_segment_threshold"] = PreferenceEntry(
    input_type=InputTypes.FLOAT,
    label="Threshold (%) for 3DSlicer Vein Segment",
    default=97.5,
    range=[0.1, 100],
    decimals=1,
    suffix="%",
)

category = DataInputList.ASL
WF_PREFERENCES[category] = {}
WF_PREFERENCES[category]["cost_func"] = PreferenceEntry(
    input_type=InputTypes.ENUM,
    label="FLIRT between modalities cost function",
    value_enum=BetweenModFlirtCost,
    default=BetweenModFlirtCost.NORMALIZED_MUTUAL_INFORMATION,
    pref_requirement={
        GlobalPrefCategoryList.SYNTH: [("engine", RegistrationEngine.FSL)]
    },
    pref_requirement_fail_tooltip="Only used when the registration engine is FSL",
)
WF_PREFERENCES[category]["ai"] = PreferenceEntry(
    input_type=InputTypes.BOOLEAN,
    label="Asymmetry Index map for ASL",
    default="true",
)
WF_PREFERENCES[category]["ai_threshold"] = PreferenceEntry(
    input_type=InputTypes.INT,
    label="Threshold for Asymmetry Index map outliers removal",
    tooltip="100 for no thresholding, suggested 80-90",
    default=85,
    range=[0, 100],
    suffix="%",
    pref_requirement={DataInputList.ASL: [("ai", True)]},
    pref_requirement_fail_tooltip="Requires ASL Asymmetry Index",
)

category = DataInputList.PET
WF_PREFERENCES[category] = {}
WF_PREFERENCES[category]["cost_func"] = PreferenceEntry(
    input_type=InputTypes.ENUM,
    label="FLIRT between modalities cost function",
    value_enum=BetweenModFlirtCost,
    default=BetweenModFlirtCost.MUTUAL_INFORMATION,
    pref_requirement={
        GlobalPrefCategoryList.SYNTH: [("engine", RegistrationEngine.FSL)]
    },
    pref_requirement_fail_tooltip="Only used when the registration engine is FSL",
)
WF_PREFERENCES[category]["ai"] = PreferenceEntry(
    input_type=InputTypes.BOOLEAN,
    label="Asymmetry Index map for PET",
    default="true",
)
WF_PREFERENCES[category]["ai_threshold"] = PreferenceEntry(
    input_type=InputTypes.INT,
    label="Threshold for Asymmetry Index map outliers removal",
    tooltip="100 for no thresholding, suggested 80-90",
    default=85,
    range=[0, 100],
    suffix="%",
    pref_requirement={DataInputList.PET: [("ai", True)]},
    pref_requirement_fail_tooltip="Requires PET Asymmetry Index",
)
category = DataInputList.SEEG_CT
WF_PREFERENCES[category] = {}
WF_PREFERENCES[category]["electrode_threshold"] = PreferenceEntry(
    input_type=InputTypes.INT,
    label="Threshold for electrode identification",
    range=[0, 4000],
    suffix="HU",
    default=2000,
)
WF_PREFERENCES[category]["erode_kernel_size"] = PreferenceEntry(
    input_type=InputTypes.FLOAT,
    label="Kernel dimension for brain mask erosion",
    tooltip="Increase this value if final electrode mask includes skull",
    default=5,
    suffix="mm",
    range=[1, 20],
)
category = DataInputList.CT_ANGIOGRAPHY
WF_PREFERENCES[category] = {}
WF_PREFERENCES[category]["skull_threshold"] = PreferenceEntry(
    input_type=InputTypes.INT,
    label="Threshold for skull identification",
    tooltip="To use 3D Slicer automatic threshold use -1",
    range=[-1, 4000],
    suffix="HU",
    default=-1,
    special_value_text="Auto",
)
WF_PREFERENCES[category]["segment_endocranium_kernel"] = PreferenceEntry(
    input_type=InputTypes.FLOAT,
    label="Kernel size for skull smoothing",
    default=3.0,
    suffix="mm",
    tooltip="Size of the morphological smoothing kernel (larger = smoother, slower)",
    range=[1, 10],
)
WF_PREFERENCES[category]["segment_endocranium_iteration"] = PreferenceEntry(
    input_type=InputTypes.INT,
    label="Iteration for brain extraction",
    default=6,
    tooltip="Number of shrink-wrap iterations (higher = more accurate, slower)",
    range=[1, 15],
)
WF_PREFERENCES[category]["segment_endocranium_oversampling"] = PreferenceEntry(
    input_type=InputTypes.FLOAT,
    label="Mesh oversampling factor for brain extraction",
    default=1.5,
    tooltip="Surface remeshing resolution (higher = more detail, slower)",
    range=[1, 5],
)
WF_PREFERENCES[category]["vein_segment_threshold"] = PreferenceEntry(
    input_type=InputTypes.FLOAT,
    label="Threshold (%) for 3DSlicer Vein Segment",
    default=97.5,
    range=[0.1, 100],
    decimals=1,
    suffix="%",
)
category = DataInputList.DTI
WF_PREFERENCES[category] = {}
WF_PREFERENCES[category]["old_eddy_correct"] = PreferenceEntry(
    input_type=InputTypes.BOOLEAN,
    label="Use older but faster fsl eddy_correct",
    default="false",
    pref_requirement={
        GlobalPrefCategoryList.SYNTH: [
            ("tractography_engine", TractographyEngine.FSL_XTRACT)
        ]
    },
    pref_requirement_fail_tooltip="dipy always uses nlmeans",
)
WF_PREFERENCES[category]["tractography"] = PreferenceEntry(
    input_type=InputTypes.BOOLEAN,
    label="DTI tractography",
    default="true",
)
WF_PREFERENCES[category]["tractography_threshold"] = PreferenceEntry(
    input_type=InputTypes.FLOAT,
    label="Threshold for 3DSlicer DTI Tract",
    tooltip="This value is multiplied by the tract waytotal for threshold calculation",
    default=0.0035,
    range=[0.0001, 1],
    decimals=4,
    pref_requirement={
        DataInputList.DTI: [("tractography", True)],
        GlobalPrefCategoryList.SYNTH: [
            ("tractography_engine", TractographyEngine.FSL_XTRACT)
        ],
    },
    pref_requirement_fail_tooltip="Requires tractography enabled and the FSL tractography engine",
)
WF_PREFERENCES[category]["track_procs"] = PreferenceEntry(
    input_type=InputTypes.INT,
    label="Parallel processes for each side tractography",
    default=5,
    range=[1, 10],
    pref_requirement={
        DataInputList.DTI: [("tractography", True)],
        GlobalPrefCategoryList.SYNTH: [
            ("tractography_engine", TractographyEngine.FSL_XTRACT)
        ],
    },
    pref_requirement_fail_tooltip="Requires tractography enabled and the FSL tractography engine",
)
WF_PREFERENCES[category]["cingulum"] = PreferenceEntry(
    input_type=InputTypes.BOOLEAN,
    label="Cingulum",
    default="false",
    pref_requirement={
        GlobalPrefCategoryList.SYNTH: [
            ("tractography_engine", TractographyEngine.DIPY_RECOBUNDLES)
        ]
    },
    pref_requirement_fail_tooltip="Only used with the dipy tractography engine",
)
WF_PREFERENCES[category]["seed_density"] = PreferenceEntry(
    input_type=InputTypes.INT,
    label="Seed density for tractography",
    tooltip="Seed density in the WM mask: seeds are placed at random with a total count of this many per reference voxel volume of masked white matter (higher means more streamlines)",
    default=2,
    range=[1, 10],
    pref_requirement={
        GlobalPrefCategoryList.SYNTH: [
            ("tractography_engine", TractographyEngine.DIPY_RECOBUNDLES)
        ]
    },
    pref_requirement_fail_tooltip="Only used with the dipy tractography engine",
)
WF_PREFERENCES[category]["max_angle"] = PreferenceEntry(
    input_type=InputTypes.FLOAT,
    label="Maximum tracking angle",
    tooltip="Maximum allowed angle between consecutive tracking steps",
    default=20.0,
    range=[1, 90],
    decimals=1,
    suffix="°",
    pref_requirement={
        GlobalPrefCategoryList.SYNTH: [
            ("tractography_engine", TractographyEngine.DIPY_RECOBUNDLES)
        ]
    },
    pref_requirement_fail_tooltip="Only used with the dipy tractography engine",
)
WF_PREFERENCES[category]["step_size"] = PreferenceEntry(
    input_type=InputTypes.FLOAT,
    label="Tracking step size",
    tooltip="Step size (mm) used by the probabilistic tracker",
    default=0.2,
    range=[0.05, 2.0],
    decimals=2,
    suffix=" mm",
    pref_requirement={
        GlobalPrefCategoryList.SYNTH: [
            ("tractography_engine", TractographyEngine.DIPY_RECOBUNDLES)
        ]
    },
    pref_requirement_fail_tooltip="Only used with the dipy tractography engine",
)


def tract_preference_entry(tract: str) -> PreferenceEntry:
    """Build the subject boolean of a TRACTS entry; a tract with no dipy atlas
    counterpart also requires the FSL tractography engine."""
    tract_pref_requirement = {DataInputList.DTI: [("tractography", True)]}
    tract_pref_requirement_fail_tooltip = "Tractography disabled"
    if tract not in DIPY_TRACT_ATLAS:
        tract_pref_requirement[GlobalPrefCategoryList.SYNTH] = [
            ("tractography_engine", TractographyEngine.FSL_XTRACT)
        ]
        tract_pref_requirement_fail_tooltip = (
            "Requires tractography enabled and FSL tractography engine"
        )
    return PreferenceEntry(
        input_type=InputTypes.BOOLEAN,
        label=TRACTS[tract][0],
        default=TRACTS[tract][1],
        pref_requirement=tract_pref_requirement,
        pref_requirement_fail_tooltip=tract_pref_requirement_fail_tooltip,
    )


for tract in TRACTS.keys():
    WF_PREFERENCES[category][tract] = tract_preference_entry(tract)

for x in range(FMRI_NUM):
    category = DataInputList["FMRI" + "_%s" % x]
    WF_PREFERENCES[category] = {}
    WF_PREFERENCES[category]["task_a_name"] = PreferenceEntry(
        input_type=InputTypes.TEXT,
        label="Task A name",
        default="Task_A",
    )
    WF_PREFERENCES[category]["block_design"] = PreferenceEntry(
        input_type=InputTypes.ENUM,
        label="Block design",
        value_enum=BlockDesign,
        default=BlockDesign.RARA,
    )
    WF_PREFERENCES[category]["task_b_name"] = PreferenceEntry(
        input_type=InputTypes.TEXT,
        label="Task B name",
        default="Task_B",
        pref_requirement={
            DataInputList["FMRI" + "_%s" % x]: [("block_design", BlockDesign.RARB)]
        },
        pref_requirement_fail_tooltip="Requires rArBrArB... block design",
    )
    WF_PREFERENCES[category]["task_duration"] = PreferenceEntry(
        input_type=InputTypes.INT,
        label="Tasks duration (sec)",
        default=30,
        suffix="s",
        range=[1, 500],
    )
    WF_PREFERENCES[category]["rest_duration"] = PreferenceEntry(
        input_type=InputTypes.INT,
        label="Rest duration (sec)",
        default=30,
        suffix="s",
        range=[0, 500],
    )
    WF_PREFERENCES[category]["tr"] = PreferenceEntry(
        input_type=InputTypes.FLOAT,
        label="Repetition Time (TR)",
        tooltip="Set -1 for automatic detection",
        default="-1.0",
        suffix="s",
        range=[-1, 1000],
        special_value_text="Auto",
    )
    WF_PREFERENCES[category]["n_vols"] = PreferenceEntry(
        input_type=InputTypes.INT,
        label="Number of volumes",
        tooltip="Set -1 for automatic detection",
        default="-1",
        range=[-1, 1000],
        special_value_text="Auto",
    )
    WF_PREFERENCES[category]["slice_timing"] = PreferenceEntry(
        input_type=InputTypes.ENUM,
        label="Slice timing",
        value_enum=SliceTiming,
        default=SliceTiming.UNKNOWN,
    )
    WF_PREFERENCES[category]["del_start_vols"] = PreferenceEntry(
        input_type=InputTypes.INT,
        label="Delete start volumes",
        default=0,
        range=[0, 500],
    )
    WF_PREFERENCES[category]["del_end_vols"] = PreferenceEntry(
        input_type=InputTypes.INT,
        label="Delete end volumes",
        default=0,
        range=[0, 500],
    )

category = DataInputList.FMRI_RS
WF_PREFERENCES[category] = {}
WF_PREFERENCES[category]["tr"] = PreferenceEntry(
    input_type=InputTypes.FLOAT,
    label="Repetition Time (TR)",
    tooltip="Set -1 for automatic detection",
    default="-1.0",
    suffix="s",
    range=[-1, 1000],
    special_value_text="Auto",
)
WF_PREFERENCES[category]["n_vols"] = PreferenceEntry(
    input_type=InputTypes.INT,
    label="Number of volumes",
    tooltip="Set -1 for automatic detection",
    default="-1",
    range=[-1, 1000],
    special_value_text="Auto",
)
WF_PREFERENCES[category]["del_start_vols"] = PreferenceEntry(
    input_type=InputTypes.INT,
    label="Delete start volumes",
    default=0,
    range=[0, 500],
)
WF_PREFERENCES[category]["del_end_vols"] = PreferenceEntry(
    input_type=InputTypes.INT,
    label="Delete end volumes",
    default=0,
    range=[0, 500],
)
WF_PREFERENCES[category]["ic_dim"] = PreferenceEntry(
    input_type=InputTypes.INT,
    label="Independent Components to estimate",
    tooltip="Set 0 for automatic detection",
    default=0,
    range=[0, 200],
    special_value_text="Auto",
)
WF_PREFERENCES[category]["melodic_thr"] = PreferenceEntry(
    input_type=InputTypes.FLOAT,
    label="Threshold for mixture model estimation",
    tooltip="Use 0.5 for alternative hypothesis or a greate value to exclude more false-positives",
    default=0.50,
    decimals=2,
    range=[0, 1],
)
WF_PREFERENCES[category]["aroma"] = PreferenceEntry(
    input_type=InputTypes.BOOLEAN,
    label="ICA-AROMA denoising",
    default="true",
)

# Preference keys renamed across a SWANe version: {section: {old_key: new_key}}.
# ConfigManager migrates them in place on load so that existing subject and
# global config files keep working.
RENAMED_PREFERENCES = {str(DataInputList.FMRI_RS): {"melodic_dim": "ic_dim"}}

# Global and subject configuration files written by a SWANe version older than
# this one (or with no readable last_swane_version) are discarded and replaced
# by the defaults at load. Raise it in a release whose changes cannot be
# migrated; never above __version__, or every start would reset again.
PREF_RESET_BEFORE_VERSION = "0.2.5"

GLOBAL_PREFERENCES = {}

category = GlobalPrefCategoryList.MAIN
GLOBAL_PREFERENCES[category] = {}
GLOBAL_PREFERENCES[category]["main_working_directory"] = PreferenceEntry(
    input_type=InputTypes.DIRECTORY,
    label="Main working directory",
    box_text="Select the main working directory",
    default="",
    restart=True,
)
GLOBAL_PREFERENCES[category]["subjects_prefix"] = PreferenceEntry(
    input_type=InputTypes.TEXT,
    hidden=True,
    default="subj_",
)
GLOBAL_PREFERENCES[category]["slicer_path"] = PreferenceEntry(
    input_type=InputTypes.FILE,
    label="3D Slicer path",
    box_text="Select 3D Slicer executable",
    default="",
    restart=True,
    validate_on_change=True,
)
GLOBAL_PREFERENCES[category]["slicer_version"] = PreferenceEntry(
    input_type=InputTypes.TEXT,
    hidden=True,
    default="",
)
GLOBAL_PREFERENCES[category]["slicer_extensions_state"] = PreferenceEntry(
    input_type=InputTypes.TEXT,
    hidden=True,
    default="",
)
GLOBAL_PREFERENCES[category]["last_pid"] = PreferenceEntry(
    input_type=InputTypes.INT,
    hidden=True,
    default=-1,
)
GLOBAL_PREFERENCES[category]["last_swane_version"] = PreferenceEntry(
    input_type=InputTypes.TEXT,
    hidden=True,
    default=__version__,
)
# One acceptance per tool of the license consent gate (LicenseReference.TOOL_IDS)
for _license_tool in LICENSE_TOOL_IDS:
    GLOBAL_PREFERENCES[category]["accepted_license_" + _license_tool] = PreferenceEntry(
        input_type=InputTypes.TEXT,
        label="Accepted license version for " + _license_tool,
        default="",
        hidden=True,
    )
GLOBAL_PREFERENCES[category]["slicer_scene_ext"] = PreferenceEntry(
    input_type=InputTypes.ENUM,
    hidden=True,
    value_enum=SlicerExtensions,
    default=SlicerExtensions.MRB,
)
GLOBAL_PREFERENCES[category]["default_dicom_folder"] = PreferenceEntry(
    input_type=InputTypes.TEXT,
    hidden=True,
    default="dicom",
)
GLOBAL_PREFERENCES[category]["default_wf_type"] = PreferenceEntry(
    input_type=InputTypes.ENUM,
    label="Default workflow",
    value_enum=WorkflowTypes,
    default=WorkflowTypes.STRUCTURAL,
)
GLOBAL_PREFERENCES[category]["shutdown"] = PreferenceEntry(
    input_type=InputTypes.BOOLEAN,
    hidden=True,
    label=strings.menu_shutdown_pref,
    default="false",
    default_at_startup=True,
)
GLOBAL_PREFERENCES[category]["auto_import"] = PreferenceEntry(
    input_type=InputTypes.BOOLEAN,
    label=strings.menu_auto_import,
    default="true",
)
GLOBAL_PREFERENCES[category]["freesurfer_subjects_dir"] = PreferenceEntry(
    input_type=InputTypes.BOOLEAN,
    label="Save FreeSurfer subjects in the system SUBJECTS_DIR",
    tooltip="When enabled, recon-all output of new subjects goes to the "
    "SUBJECTS_DIR set in the environment instead of the subject folder. "
    "Existing FreeSurfer runs keep their location.",
    default="false",
    dependency="is_freesurfer",
    dependency_fail_tooltip="FreeSurfer not detected",
)
category = GlobalPrefCategoryList.PERFORMANCE
GLOBAL_PREFERENCES[category] = {}
GLOBAL_PREFERENCES[category]["max_subj"] = PreferenceEntry(
    input_type=InputTypes.INT,
    label="Subject tab limit",
    default=1,
    range=[1, ResourceManager.MAX_PARALLEL_SUBJECTS],
)
GLOBAL_PREFERENCES[category]["max_subj_cpu"] = PreferenceEntry(
    input_type=InputTypes.INT,
    label="CPU core limit per subject",
    tooltip="Applies to each subject tab, whatever the number of tabs. "
    "To use all CPU cores set value equal to -1",
    default=ResourceManager.get_default_cpu(),
    range=[-1, ResourceManager.get_max_cpu()],
    special_value_text="No limit",
    section=True,
)
GLOBAL_PREFERENCES[category]["ram_gb"] = PreferenceEntry(
    input_type=InputTypes.FLOAT,
    label="Estimated RAM allocation per subject",
    tooltip="Applies to each subject tab, whatever the number of tabs",
    default=ResourceManager.get_default_ram(),
    range=[
        ResourceManager.get_minimum_subject_ram(),
        ResourceManager.get_maximum_ram(),
    ],
    suffix="GB",
    decimals=2,
    section=True,
)
# The key keeps its original name (a persisted contract): it enables the GPU,
# with CUDA or with the FSL Metal tools.
GLOBAL_PREFERENCES[category]["cuda"] = PreferenceEntry(
    input_type=InputTypes.BOOLEAN,
    label="Enable GPU acceleration",
    tooltip="Runs the FSL diffusion tools on the GPU: NVIDIA CUDA, or Apple "
    "Silicon with the FSL Metal tools (without them the CPU is used)",
    default="false",
    resource="is_gpu_supported",
    resource_fail_tooltip="No NVIDIA or Apple Silicon GPU detected",
    section=True,
)
GLOBAL_PREFERENCES[category]["max_subj_gpu"] = PreferenceEntry(
    input_type=InputTypes.INT,
    label="GPU process limit per subject",
    tooltip="The limit should be equal or lesser than the number of physical GPU",
    default=1,
    range=[1, 5],
    pref_requirement={GlobalPrefCategoryList.PERFORMANCE: [("cuda", True)]},
    pref_requirement_fail_tooltip="Requires GPU acceleration",
)
GLOBAL_PREFERENCES[category]["resource_monitor"] = PreferenceEntry(
    input_type=InputTypes.BOOLEAN,
    label="Enable resource monitor",
    default="false",
    section=True,
)
category = GlobalPrefCategoryList.SYNTH
GLOBAL_PREFERENCES[category] = {}
DEFAULT_ENGINES = default_engines(FSL_MANDATORY)
GLOBAL_PREFERENCES[category]["deskull_engine"] = PreferenceEntry(
    input_type=InputTypes.ENUM,
    label="Brain extraction engine",
    value_enum=DeskullEngine,
    default=DEFAULT_ENGINES["deskull_engine"],
    option_dependency={
        DeskullEngine.ANTSPYNET: [
            "is_antspynet",
            "antspynet brain extraction requires the antspynet package",
        ],
        DeskullEngine.SYNTHSTRIP: [
            "is_freesurfer_synth",
            "SynthStrip requires FreeSurfer 8.1.0",
        ],
        DeskullEngine.BET: [
            "is_fsl",
            "FSL BET requires the FSL software suite",
        ],
    },
    option_pref_requirement={
        DeskullEngine.ANTSPYNET: {
            GlobalPrefCategoryList.PERFORMANCE: [
                ("ram_gb", ResourceManager.antspynet_ram_requirements())
            ]
        },
        DeskullEngine.SYNTHSTRIP: {
            GlobalPrefCategoryList.PERFORMANCE: [
                ("ram_gb", ResourceManager.synth_strip_ram_requirements())
            ]
        },
    },
    option_pref_requirement_fail_tooltip={
        DeskullEngine.ANTSPYNET: "antspynet brain extraction requires at least %.1f GB RAM"
        % ResourceManager.antspynet_ram_requirements(),
        DeskullEngine.SYNTHSTRIP: "SynthStrip requires at least %.1f GB RAM"
        % ResourceManager.synth_strip_ram_requirements(),
    },
    section=True,
)
GLOBAL_PREFERENCES[category]["engine"] = PreferenceEntry(
    input_type=InputTypes.ENUM,
    label="Registration engine",
    value_enum=RegistrationEngine,
    default=DEFAULT_ENGINES["engine"],
    option_dependency={
        RegistrationEngine.SYNTH: [
            "is_freesurfer_synth",
            "SynthMorph requires FreeSurfer 8.1.0",
        ],
        RegistrationEngine.ANTS: [
            "is_antspyx",
            "ANTs registration requires the antspyx package",
        ],
        RegistrationEngine.FSL: [
            "is_fsl",
            "FSL FLIRT/FNIRT requires the FSL software suite",
        ],
    },
    option_pref_requirement={
        RegistrationEngine.SYNTH: {
            GlobalPrefCategoryList.PERFORMANCE: [
                ("ram_gb", ResourceManager.synth_morph_ram_requirements())
            ]
        },
        RegistrationEngine.ANTS: {
            GlobalPrefCategoryList.PERFORMANCE: [
                ("ram_gb", ResourceManager.ants_ram_requirements())
            ]
        },
    },
    option_pref_requirement_fail_tooltip={
        RegistrationEngine.SYNTH: "SynthMorph requires at least %.1f GB RAM"
        % ResourceManager.synth_morph_ram_requirements(),
        RegistrationEngine.ANTS: "ANTs registration requires at least %.1f GB RAM"
        % ResourceManager.ants_ram_requirements(),
    },
    section=True,
)
GLOBAL_PREFERENCES[category]["tractography_engine"] = PreferenceEntry(
    input_type=InputTypes.ENUM,
    label="Tractography engine",
    value_enum=TractographyEngine,
    default=DEFAULT_ENGINES["tractography_engine"],
    option_dependency={
        TractographyEngine.DIPY_RECOBUNDLES: [
            "is_dipy",
            "dipy tractography requires the dipy package",
        ],
        TractographyEngine.FSL_XTRACT: [
            "is_fsl",
            "FSL XTRACT/probtrackx2 requires the FSL software suite",
        ],
    },
    option_pref_requirement={
        TractographyEngine.DIPY_RECOBUNDLES: {
            GlobalPrefCategoryList.PERFORMANCE: [
                ("ram_gb", ResourceManager.dipy_tractography_ram_requirements())
            ]
        },
    },
    option_pref_requirement_fail_tooltip={
        TractographyEngine.DIPY_RECOBUNDLES: "dipy tractography requires at least %.1f GB RAM"
        % ResourceManager.dipy_tractography_ram_requirements(),
    },
    section=True,
)
GLOBAL_PREFERENCES[category]["segmentation_engine"] = PreferenceEntry(
    input_type=InputTypes.ENUM,
    label="Segmentation engine",
    value_enum=SegmentationEngine,
    default=DEFAULT_ENGINES["segmentation_engine"],
    option_dependency={
        SegmentationEngine.ANTS: [
            "is_antspyx",
            "Atropos segmentation requires the antspyx package",
        ],
        SegmentationEngine.FSL: [
            "is_fsl",
            "FSL FAST requires the FSL software suite",
        ],
    },
    option_pref_requirement={
        SegmentationEngine.ANTS: {
            GlobalPrefCategoryList.PERFORMANCE: [
                ("ram_gb", ResourceManager.atropos_ram_requirements())
            ]
        },
    },
    option_pref_requirement_fail_tooltip={
        SegmentationEngine.ANTS: "Atropos segmentation requires at least %.1f GB RAM"
        % ResourceManager.atropos_ram_requirements(),
    },
    section=True,
)
GLOBAL_PREFERENCES[category]["fmri_engine"] = PreferenceEntry(
    input_type=InputTypes.ENUM,
    label="Task fMRI engine",
    tooltip="Resting state fMRI always runs on FSL (MELODIC)",
    value_enum=FmriEngine,
    default=DEFAULT_ENGINES["fmri_engine"],
    option_dependency={
        FmriEngine.FSL: [
            "is_fsl",
            "FSL fMRI requires FSL",
        ],
        FmriEngine.NILEARN: [
            "is_nilearn",
            "nilearn fMRI requires the nilearn/antspyx packages",
        ],
    },
    option_pref_requirement={
        FmriEngine.NILEARN: {
            GlobalPrefCategoryList.PERFORMANCE: [
                ("ram_gb", ResourceManager.nilearn_fmri_ram_requirements())
            ]
        },
    },
    option_pref_requirement_fail_tooltip={
        FmriEngine.NILEARN: "nilearn fMRI requires at least %.1f GB RAM"
        % ResourceManager.nilearn_fmri_ram_requirements(),
    },
    section=True,
)
GLOBAL_PREFERENCES[category]["reconall"] = PreferenceEntry(
    input_type=InputTypes.BOOLEAN,
    label="Use Synth tools during recon-all",
    default=False,
    dependency="is_freesurfer_synth",
    dependency_fail_tooltip="Synth tools recon-all requires FreeSurfer 8.1.0",
    pref_requirement={
        GlobalPrefCategoryList.PERFORMANCE: [
            ("ram_gb", ResourceManager.synth_reconall_ram_requirements())
        ]
    },
    pref_requirement_fail_tooltip="SynthStrip requires at least %.1f GB RAM"
    % ResourceManager.synth_reconall_ram_requirements(),
    section=True,
)
GLOBAL_PREFERENCES[category]["limit_cores"] = PreferenceEntry(
    input_type=InputTypes.BOOLEAN,
    label="Limit Synth tools to %d CPU cores" % ResourceManager.SYNTH_CORE_LIMIT,
    tooltip="Caps FreeSurfer Synth tools (SynthStrip, SynthMorph, SynthSeg) at "
    "%d CPU cores instead of the per-subject CPU budget. ANTs, antspynet and "
    "Atropos always use the per-subject budget" % ResourceManager.SYNTH_CORE_LIMIT,
    default=False,
    pref_requirement={
        GlobalPrefCategoryList.PERFORMANCE: [
            ("max_subj_cpu", ResourceManager.SYNTH_CORE_LIMIT + 1)
        ]
    },
    pref_requirement_fail_tooltip="Requires more than %d CPU core allocated per subject"
    % ResourceManager.SYNTH_CORE_LIMIT,
)
category = GlobalPrefCategoryList.OPTIONAL_SERIES
GLOBAL_PREFERENCES[category] = {}
# External dependencies of optional series: {series: (dependency, fail tooltip)}
OPTIONAL_SERIES_DEPENDENCIES = {
    # Resting state fMRI runs on FSL (MELODIC) only
    DataInputList.FMRI_RS: ("is_fsl", "Resting state fMRI requires FSL"),
}
for data_input in DataInputList:
    if data_input.value.optional:
        dependency_kwargs = {}
        if data_input in OPTIONAL_SERIES_DEPENDENCIES:
            dependency, fail_tooltip = OPTIONAL_SERIES_DEPENDENCIES[data_input]
            dependency_kwargs = dict(
                dependency=dependency, dependency_fail_tooltip=fail_tooltip
            )
        GLOBAL_PREFERENCES[category][data_input.value.name] = PreferenceEntry(
            input_type=InputTypes.BOOLEAN,
            label=data_input.value.label,
            default="false",
            restart=True,
            **dependency_kwargs,
        )

category = GlobalPrefCategoryList.MAIL_SETTINGS
GLOBAL_PREFERENCES[category] = {}
GLOBAL_PREFERENCES[category]["enabled"] = PreferenceEntry(
    input_type=InputTypes.BOOLEAN,
    label="Enabled",
    tooltip="Toggle on/off the mail report sending service. If enabled, a mail report will be sent to your email at each workflow completion",
    default="false",
)
GLOBAL_PREFERENCES[category]["address"] = PreferenceEntry(
    input_type=InputTypes.TEXT,
    label="Address",
    tooltip="The POP3/IMAP address of your mail host",
    default="",
)
GLOBAL_PREFERENCES[category]["port"] = PreferenceEntry(
    input_type=InputTypes.INT,
    label="Port",
    tooltip="The port indicated in your mail host documentation",
    default=0,
    range=[1, 1000],
)
GLOBAL_PREFERENCES[category]["username"] = PreferenceEntry(
    input_type=InputTypes.TEXT, label="Username", tooltip="Your email", default=""
)
GLOBAL_PREFERENCES[category]["password"] = PreferenceEntry(
    input_type=InputTypes.PASSWORD,
    label="Password",
    tooltip="Your password email",
    default="",
)
GLOBAL_PREFERENCES[category]["use_ssl"] = PreferenceEntry(
    input_type=InputTypes.BOOLEAN,
    label="Use SSL",
    tooltip="True if your mail host requires the SSL security protocol",
    default="true",
)
GLOBAL_PREFERENCES[category]["use_tls"] = PreferenceEntry(
    input_type=InputTypes.BOOLEAN,
    label="Use TLS",
    tooltip="True if your mail host requires the TLS security protocol. TLS is not used if SSL is active",
    default="false",
)

DEFAULT_WF = {}
DEFAULT_WF[WorkflowTypes.STRUCTURAL] = {
    DataInputList.T13D: {
        "hippo_amyg_labels": "false",
        "flat1": "false",
    },
    DataInputList.DTI: {
        "tractography": "true",
    },
    DataInputList.ASL: {"ai": "false"},
    DataInputList.PET: {"ai": "false"},
}
DEFAULT_WF[WorkflowTypes.FUNCTIONAL] = {
    DataInputList.T13D: {
        "hippo_amyg_labels": "true",
        "flat1": "true",
    },
    DataInputList.DTI: {
        "tractography": "false",
    },
    DataInputList.ASL: {"ai": "true"},
    DataInputList.PET: {"ai": "true"},
}
