# General
APPNAME = "SWANe"
app_acronym = "Standardized Workflow for Advanced Neuroimaging in Epilepsy"
EXECBUTTONTEXT = "Execute " + APPNAME + " Workflow"
EXECBUTTONTEXT_disabled_tooltip = "Generate Workflow first"
EXECBUTTONTEXT_STOP = "Stop " + APPNAME + " Workflow"
GENBUTTONTEXT = "Generate " + APPNAME + " Workflow"
SUBJCONFIGBUTTONTEXT = "Workflow preferences"
INFOCHAR = "\u24d8"
WF_DIR_SUFFIX = "_nipype"
WIKI_URL = "https://github.com/LICE-dev/swane/wiki"

# Main
main_multiple_instances_error = (
    "Another instance of " + APPNAME + " is already running!"
)

# Main Window
mainwindow_choose_working_dir = (
    "Choose the main working directory before start to use this application"
)
mainwindow_working_dir_space_error = (
    "Blank spaces are not allowed in main working dir name or in its parent folder name"
)
mainwindow_choose_working_dir_title = "Select the main working directory"
mainwindow_select_subj_folder = "Select a subject folder"
mainwindow_subj_folder_outside_workingdir_error = (
    "The selected folder is not in " + APPNAME + " main working directory!"
)
mainwindow_subj_folder_with_blank_spaces_error = (
    "The selected folder name contains blank spaces!"
)
mainwindow_subj_already_loaded_error = (
    "The selected subject was already loaded in " + APPNAME + "!"
)
mainwindow_invalid_folder_error = (
    "The selected folder does not contains valid subject data!"
)
mainwindow_force_dir_update = (
    "If you are SURE you selected a subject folder, " + APPNAME + " can try to update "
    "it.\nDo you want to update selected subject folder?"
)
mainwindow_max_subj_error = "Max subject tab limit reached!"
mainwindow_update_available = (
    "New version available (%s). We recommend you to update "
    + APPNAME
    + " with:<br><b><center>curl -fsSL https://raw.githubusercontent.com/LICE-dev/swane/main/installer/install_swane.sh | bash</center></b>"
)
mainwindow_new_subj_name = "Write the name of the new subject:"
mainwindow_new_subj_title = "New subject"
mainwindow_new_subj_config_error = (
    "Unable to create the subject workflow configuration."
)
mainwindow_new_subj_created = "New subject created: "
mainwindow_new_subj_name_error = "Invalid name: "
mainwindow_subj_exists_error = "This subject already exists: "
mainwindow_home_tab_name = "Home"
mainwindow_wf_executing_error_1 = "Cannot close a subject during workflow execution!"
mainwindow_wf_executing_error_2 = (
    "Cannot close " + APPNAME + " during workflow execution!"
)
mainwindow_home_label1 = "Welcome to " + APPNAME + "!"
mainwindow_home_label2 = (
    APPNAME
    + " ("
    + app_acronym
    + ") is a graphic tools for modular neuroimaging processing. "
    "With "
    + APPNAME
    + " you can easily import and organize DICOM files from multiple sources, "
    "generate a pipeline based on available imaging modalities and export results in a "
    "multimodal scene."
)
mainwindow_home_label3 = (
    APPNAME
    + " does NOT implement processing software but integrates in a user-friendly "
    "interface many external applications, so make sure to check the following dependencies."
)
mainwindow_home_label4 = APPNAME + " is not meant for clinical use!\n"
mainwindow_home_label5 = "\nExternal mandatory dependencies:"
mainwindow_home_label6 = "\nExternal recommended dependencies:"
mainwindow_home_label7 = "\nExternal optional dependencies:"
mainwindow_home_label_atlases = "\nAtlases:"

mainwindow_dep_slicer_src = "Searching Slicer installation..."
mainwindow_pref_disabled_error = "Preferences disabled during workflow execution!"
aboutwindow_wiki_dependencylist = "Link to <a href='https://github.com/LICE-dev/swane/wiki/04-Dependencies-Guides'>dependencies list</a>"
aboutwindow_wiki_changelog = "Link to versions <a href='https://github.com/LICE-dev/swane/wiki/12-Changelog'>changelog</a>"

mainwindow_chatgpt_title = "SWANe Assistant"
mainwindow_chatgpt_tooltip = "Open ChatGPT SWANe Assistant in your browser"
chatgpt_url = "https://chatgpt.com/g/g-68e14421a54c8191a2110a831824f1e9-swaneassistant/"
chatgpt_button_text = f"🤖 {mainwindow_chatgpt_title}"

# Menu
menu_load_subj = "&Load subject..."
menu_load_subj_tip = "Load subject data from the main working directory"
menu_new_subj = "&New subject..."
menu_new_subj_tip = "Add a new subject in the main working directory"
menu_exit = "E&xit " + APPNAME
menu_pref = "Application &Settings..."
menu_pref_title = "Application Settings"
menu_pref_tip = "Edit " + APPNAME + " settings"
menu_start_preference_wizard = "Configuration &Wizard..."
menu_wf_pref = "Default Workflow &Preferences..."
menu_wf_pref_title = "Default Workflow Preferences"
menu_shutdown_pref = "Shutdown at Workflow end"
menu_about = "&About " + APPNAME + "..."
menu_tool_reference = "&Tool References..."
menu_wiki = "Visit " + APPNAME + " &Wiki..."
menu_file_name = "File"
menu_tools_name = "Tools"
menu_help_name = "Help"
menu_auto_import = "Automatic series classification"

# Subject Tab
subj_tab_data_tab_name = "Data load"
subj_tab_wf_tab_name = "Workflow execution"
subj_tab_results_tab_name = "Results export"
subj_tab_wf_executed = APPNAME + " Workflow executed!"
subj_tab_wf_executed_with_error = APPNAME + " Workflow finished. Error occurred!"
subj_tab_import_button = "Import"
subj_tab_clear_button = "Clear"
subj_tab_scan_dicom_button = "Scan DICOM folder"
subj_tab_selected_series_error = "No series was selected"
subj_tab_wrong_type_check = "Do you want to continue importing?"
subj_tab_wrong_type_check_msg = "You selected %s images while %s images were expected."
subj_tab_wrong_max_vols_check_msg = (
    "The series you selected contains %d volumes while a maximum of %d were expected."
)
subj_tab_wrong_min_vols_check_msg = (
    "The series you selected contains %d volumes while a minimum of %d were expected."
)
subj_tab_import_copy_error_msg = "Error copying selected series files."
subj_tab_import_folder_not_empy = "Images are already loaded for this series."
subj_tab_found_series_type = "{series_description} could be associated with input <b>{data_label}</b>.<br>Do you want to import it?"
subj_tab_dicom_copy = "Copying DICOM files in subject folder..."
subj_tab_dicom_check = "Verifying subject folder..."
subj_tab_dicom_scan = "Scanning folder for primary non derived DICOM images..."
subj_tab_subj_loading = "Checking subject DICOM folders..."
subj_tab_select_dicom_folder = "Select a folder to scan for DICOM files"
subj_tab_no_dicom_error = "No DICOM file in "
subj_tab_multi_subj_error = "Dicom file from more than one subject in "
subj_tab_multi_exam_error = "DICOM file from more than one examination in "
subj_tab_multi_series_error = "DICOM file from more than one series in "
subj_tab_missing_dependencies_error = (
    "Mandatory dependencies are required to generate " + APPNAME + " Workflow!"
)
subj_tab_wf_gen_start = "Generating the Workflow..."
subj_tab_wf_gen_modules = "Loading the processing pipeline modules..."
subj_tab_wf_gen_templates = "Downloading templates..."
subj_tab_wf_gen_models = "Downloading ANTsPyNet deskull models..."
subj_tab_wf_gen_dipy_atlas = "Downloading the dipy HCP842 bundle atlas..."
subj_tab_wf_gen_error = "Error generating the Workflow!"
subj_tab_old_wf_found = (
    "This subject has already been analyzed by "
    + APPNAME
    + """. Do you want to resume the previous analysis? If you want to delete all
previous analyses and start over press NO, otherwise press YES"""
)
subj_tab_old_wf_incompatible = (
    "This subject has a previous analysis made by a different "
    + APPNAME
    + """ version, which cannot be resumed. Do you want to delete it and start
a new analysis?"""
)
subj_tab_old_wf_resume = "Resume execution"
subj_tab_old_wf_reset = "New execution"
subj_tab_fs_subjects_dir_unusable = (
    "FreeSurfer subjects are set to be saved in the system SUBJECTS_DIR, but that "
    "folder is not set, missing or not writable (%s). Fix SUBJECTS_DIR, or disable "
    "the option in the global settings to use the subject folder."
)
subj_tab_fs_recorded_subjects_dir_unusable = (
    "The FreeSurfer run of this subject is saved in %s, which is not reachable "
    "or not writable. Make it available again (e.g. connect the disk) and retry."
)
subj_tab_old_fs_found = "An existing FreeSurfer folder was detected. Do you want to keep or delete the existing folder?"
subj_tab_old_fs_resume = "Keep folder"
subj_tab_old_fs_reset = "Delete folder"
subj_tab_wf_stop = "Do you REALLY want to stop " + APPNAME + " Workflow execution?"
subj_tab_generate_scene_button = "Create/Update Slicer scene " + INFOCHAR
subj_tab_generate_scene_button_tooltip = (
    "In case of a new analysis remember to update the Slicer scene"
)
subj_tab_generate_scene_button_disabled_tooltip = "Slicer not detected"
subj_tab_load_scene_button = "Visualize scene into Slicer"
subj_tab_load_scene_button_tooltip = "Create a Slicer scene first"
subj_tab_open_results_directory = "Open results folder"
subj_tab_exporting_start = (
    "Exporting results into Slicer scene...\nLoading Slicer environment"
)
subj_tab_exporting_prefix = "Exporting results into Slicer scene...\n"
subj_tab_dicom_clearing = "Clearing DICOM files in: "
subj_tab_wf_insufficient_resources = (
    "Insufficient system resources (RAM or CPU) to execute workflows"
)
subj_tab_wf_invalid_signal = (
    "Signaling error, workflow will be stopped. Report this error."
)
subj_tab_wf_error_oom_gpu = "Process killed: Out of Memory (GPU). Try to reduce GPU process limit in performance preferences"
subj_tab_wf_error_oom = "Process killed (possible Out of Memory). Try to reduce CPU core limit in performance preferences"
subj_tab_wf_error_terminated = (
    "Process terminated. This can occur if user manually terminates a running process."
)
subj_tab_wf_error_broken_process_pool = (
    "A workflow worker terminated abruptly, possibly because of a native crash or "
    "an out-of-memory kill. The workflow was stopped."
)
subj_tab_tabtooltip_exec_disabled_series = (
    "A 3D T1w series is required to enable workflow execution"
)
subj_tab_tabtooltip_exec_disabled_dependency = (
    "Mandatory dependencies are required to enable workflow execution"
)
subj_tab_tabtooltip_result_disabled = "Complete a workflow first"
subj_tab_tabtooltip_data_disabled = (
    "Cannot change subject data during workflow execution"
)
subj_tab_unsupported_files = (
    APPNAME
    + " works on primary non derived DICOM images.\nFolder contains ImageType combinations that are not accepted: {}"
)

sub_tab_node_name_label = "Node"
sub_tab_node_status_label = "Status"
sub_tab_node_status_not_started = "Not started"
sub_tab_node_status_running = "Execution started at"
sub_tab_node_status_completed = "Completed at"
sub_tab_node_status_failed = "Failed"
sub_tab_node_dir_label = "Directory"
sub_tab_node_tool_label = "Tool:"
sub_tab_node_crash_label = "Crash file"
sub_tab_node_command_label = "Command"
sub_tab_node_duration_label = "Duration"
sub_tab_node_cpu_label = "CPU %"
sub_tab_node_ram_label = "Mem (GB)"
sub_tab_node_output_label = "Output"
sub_tab_node_slicer_button_tooltip = "Open in 3D Slicer"
sub_tab_node_file_button_tooltip = "Show in File Manager"

# Wf Preference Window
wf_pref_window_title_user = " - Workflow preferences"

# Preference Window
pref_window_save_button = "Save preferences"
pref_window_save_restart_button = (
    "Save preferences (" + APPNAME + " will close and restart)"
)
pref_window_discard_button = "Discard changes"
pref_window_dir_error = "Directory does not exists!"
pref_window_file_error = "File does not exists!"

pref_window_reset_global_button = "Reset workflow settings to default"
pref_window_reset_global_box = (
    "Do you really want to reset global workflow settings to application default?"
)
pref_window_reset_subj_button = "Apply default workflow settings"
pref_window_reset_subj_box = (
    "Do you really want to apply default workflow settings to this subject?"
)

pref_window_mail_test_button = "Test email settings"
pref_window_mail_test_hint = "By clicking this button a test mail will be sent using the mail settings preferences"
pref_window_mail_test_fail = (
    "An error occurred, check " + APPNAME + " mail configuration"
)
pref_window_mail_test_success = "Mail sent successfully, check in your inbox"

# Preference Wizard Window
preference_wizard_title = APPNAME + " Configuration Wizard"
wizard_apply_button = "&Apply"
wizard_back_button = "&Back"
wizard_next_button = "&Next"
wizard_finish_button = "&Finish"
wizard_cancel_button = "&Cancel"
wizard_start_button = "&Get Started"

wizard_welcome_title = "Welcome to the " + APPNAME + " Configuration Wizard"
wizard_welcome_text = (
    "This wizard will guide you through selecting the computational settings "
    "for your research workflows.<br><br>"
    "You’ll be able to:<br>"
    "• Choose how much of this computer " + APPNAME + " can use.<br>"
    "• Enable hardware acceleration, if supported.<br>"
    "• Choose the processing engines.<br>"
    "• Select the FreeSurfer outputs of your interest, if supported.<br>"
    "• Review a summary of your configuration before applying it.<br><br>"
    "Every page starts from the recommendations for this computer. They can "
    "always be adjusted "
    "later in Application Settings, or you can rerun this wizard at any time from "
    "Menu → Configuration Wizard."
)

wizard_performance_title = "How much of this computer can " + APPNAME + " use?"
wizard_performance_text = (
    "This computer has {ram_gb:.1f} GB of RAM and {cpu} CPU cores. "
    + APPNAME
    + " uses up to the share you choose for each subject tab: the share is not "
    "split among the subjects analysed at the same time."
)
performance_profile_max = "High"
performance_profile_max_tooltip = (
    "For a computer dedicated to " + APPNAME + ": analyses complete faster, other "
    "applications may become slow."
)
performance_profile_balanced = "Balanced"
performance_profile_balanced_tooltip = (
    "Leaves room for other applications while " + APPNAME + " is running."
)
performance_profile_min = "Light"
performance_profile_min_tooltip = (
    "Keeps the computer responsive for other work; analyses take longer."
)
wizard_resource_level = (
    "{name}: up to {ram_gb:.1f} GB RAM and {cpu} CPU cores\n{tooltip}"
)
wizard_max_subj = "Subject tab limit"
wizard_per_subject_resources = (
    "Each subject tab can use up to <b>{ram_gb:.2f} GB RAM</b> and "
    "<b>{cpu} CPU cores</b>, whatever the number of tabs."
)

wizard_hardware_accelleration_title = "Hardware Acceleration"
wizard_hardware_accelleration_text = (
    "Speed up computations by using supported hardware features."
)
gpu_acceleration_enabled = "Use GPU acceleration when available"
gpu_acceleration_enabled_tooltip = (
    "This can accelerate advanced computations if the GPU is supported by your system."
)
gpu_acceleration_disabled = "CPU only"
gpu_acceleration_disabled_tooltip = (
    "All processing will run on the CPU, even if GPU acceleration is available."
)

wizard_engines_title = "Processing engines"
wizard_engines_text = (
    "Choose the tool used for each processing step. Engines whose tools are not "
    "installed, or that need more RAM than each subject can use "
    "({ram_gb:.2f} GB), cannot be selected: hover them to see why."
)
wizard_engines_recommended_button = "Use recommended engines"
wizard_engine_unavailable_tools = "Not installed: {reason}"
wizard_engine_unavailable_ram = "Requires at least {ram:.1f} GB RAM per subject"
wizard_engine_no_option = "No engine fits: install one of its tools or allow more RAM."

wizard_advanced_models_macos_warn = "<b>Please note</b>: The synth tools consume a significant amount of RAM on macOS. For this reason, we do <b>not recommend</b> using them on this platform."
windows_experimental_warn = "<b>Please note</b>: Windows support is <b>experimental</b>. FSL and FreeSurfer are not available natively on Windows; 3D Slicer integration is best-effort."

wizard_freesurfer_outputs_title = "FreeSurfer Outputs Selection"
wizard_freesurfer_outputs_tooltip = (
    "Select which FreeSurfer outputs you want to generate for your analyses. "
    "You can choose multiple options or none. "
    "More selections will increase processing time."
)
freesurfer_outputs_cortical_parcellation = "Cortical Parcellation"
freesurfer_outputs_cortical_parcellation_tooltip = (
    "Generates cortical parcellation maps using FreeSurfer's standard methods."
)
freesurfer_outputs_surfaces = "Surfaces"
freesurfer_outputs_surfaces_tooltip = "Produces white matter and pial 3D models surface models for surface-based analyses."
freesurfer_outputs_hippocampal_segmentation = (
    "Hippocampal/Amygdala Subfield Segmentation"
)
freesurfer_outputs_hippocampal_segmentation_tooltip = "Produces detailed hippocampal and amygdala subfields segmentation for advanced analyses."
freesurfer_full_reconall = "Full Recon-All Processing"
freesurfer_full_reconall_tooltip = (
    "Enables the complete Recon-All pipeline for comprehensive brain analysis."
)
freesurfer_synth = "Use FreeSurfer Synth tools when supported"
freesurfer_synth_tooltip = (
    "Deep learning tools (SynthSeg for a parcellation-only analysis, Synth tools "
    "during recon-all): they can improve results and reduce analysis time, but "
    "need more RAM."
)

wizard_review_title = "Review Your Configuration"
wizard_review_text = "Please review your selections before applying them."
wizard_review_tooltip = "You can change these settings later in Application Settings."

wizard_applied_title = "Configuration applied successfully"
wizard_applied_text = (
    "Your settings have been applied.<br><br>"
    "These settings may influence analysis performance and memory usage.<br>"
    "You can always adjust them in more detail via Application Settings.<br><br>"
    "For additional guidance, documentation, and troubleshooting, visit the <a href='"
    + WIKI_URL
    + "'>SWANe Wiki</a>.<br>"
    "You can also rerun this wizard at any time from Menu → Configuration Wizard."
)

wizard_selected_profile = "<b>Computer share</b>: {profile}"
wizard_resources = (
    "<b>Subject tab limit</b>: {max_subj}<br />"
    "<b>Each subject tab</b>: {ram_gb:.2f} GB RAM of {machine_gb:.1f} GB, "
    "{cpu} CPU cores"
)
wizard_gpu_accelleration = "<b>GPU acceleration</b>: {gpu_status}"
wizard_engines = "<b>Processing engines</b>:<br />{engines}"
wizard_engine_row = "• {label}: {engine}"
wizard_engine_low_ram = " (<i>below its {ram:.1f} GB RAM requirement</i>)"
wizard_engine_missing = " (<i>required tools not detected</i>)"
wizard_freesurfer_outputs = "<b>FreeSurfer outputs</b>: {fs_outputs}"
wizard_freesurfer_hippo_suffix = " + hippocampal/amygdala subfields"
wizard_freesurfer_synth_suffix = " (Synth tools)"
wizard_status_enabled = "Enabled"
wizard_status_disabled = "Disabled"
wizard_status_not_available = "Not available"
wizard_status_not_detected = "Not detected"

# Workflow
check_dep_generic_error = "Dependency check error"
check_dep_dcm2niix_error = (
    "dcm2niix not detected (<a href='https://github.com/rordenlab/dcm2niix#Install"
    "'>installation info</a>)"
)
check_dep_dcm2niix_found = "dcm2niix detected (%s)"
check_dep_fsl_error = (
    "FSL not detected (<a href='https://fsl.fmrib.ox.ac.uk/fsl/fslwiki/FslInstallation"
    "'>installation info</a>)"
)
check_dep_fsl_wrong_version = (
    "FSL version outdated (found %s, required %s). Please "
    "<a href='https://fsl.fmrib.ox.ac.uk/fsl/fslwiki/FslInstallation'>update</a>"
)
check_dep_fsl_no_locale = (
    "FSL detected, but locale en_US.utf8 not available. Use: sudo locale-gen en_US.utf8"
)
check_dep_fsl_found = "FSL detected (%s)"
check_dep_antspyx_error = (
    "antspyx not detected (<a href='https://github.com/antsx/antspy#installation"
    "'>installation info</a>)"
)
check_dep_antspyx_wrong_version = (
    "antspyx version outdated (found %s, required %s). Please "
    "<a href='https://github.com/antsx/antspy#installation'>update</a>"
)
check_dep_antspyx_found = "antspyx detected (%s)"
check_dep_antspynet_error = (
    "antspynet not detected (<a href='https://github.com/antsx/antspynet#installation"
    "'>installation info</a>)"
)
check_dep_antspynet_no_version = (
    "antspynet detected, but its version could not be determined"
)
check_dep_antspynet_wrong_version = (
    "antspynet version outdated (found %s, required %s). Please "
    "<a href='https://github.com/antsx/antspynet#installation'>update</a>"
)
check_dep_antspynet_found = "antspynet detected (%s)"
check_dep_dipy_error = (
    "dipy not detected (<a href='https://docs.dipy.org/stable/user_guide/"
    "installation.html'>installation info</a>)"
)
check_dep_dipy_no_version = "dipy detected, but its version could not be determined"
check_dep_dipy_wrong_version = (
    "dipy version outdated (found %s, required %s). Please "
    "<a href='https://docs.dipy.org/stable/user_guide/installation.html'>update</a>"
)
check_dep_dipy_found = "dipy detected (%s)"
check_dep_nilearn_found = "nilearn detected (%s)"
check_dep_fs_found = "FreeSurfer detected (%s)"
check_dep_fs_error1 = (
    "FreeSurfer not detected (<a href='https://surfer.nmr.mgh.harvard.edu/fswiki/DownloadAndInstall"
    "'>installation info</a>)"
)
check_dep_fs_error2 = "FreeSurfer detected (%s), but without environment configuration"
check_dep_fs_error3 = (
    "FreeSurfer detected (%s). OPTIONAL: install Matlab Runtime (<a "
    "href='https://surfer.nmr.mgh.harvard.edu/fswiki/MatlabRuntime'>instructions</a>)"
)
check_dep_fs_error_matlab_no_command = (
    "<br>OPTIONAL: install Matlab Runtime (<a "
    "href='https://surfer.nmr.mgh.harvard.edu/fswiki/MatlabRuntime'>instructions</a>)"
)
check_dep_fs_error_matlab_command = (
    "<br>OPTIONAL: install Matlab Runtime with command <i>%s</i>"
)
check_dep_fs_error_matlab_execstack = (
    "<br>Matlab Runtime found, but %s refuses to load it (executable stack): "
    "update the system packages, the fix is in the glibc stable releases"
)
check_dep_fs_error_matlab_load = (
    "<br>Matlab Runtime found, but it cannot be loaded (<i>%s</i>): reinstall it "
    "(<a href='https://surfer.nmr.mgh.harvard.edu/fswiki/MatlabRuntime'>instructions</a>)"
)
check_dep_fs_error4 = (
    "FreeSurfer detected (%s). License key missing (<a "
    "href='https://surfer.nmr.mgh.harvard.edu/registration.html'>registration instructions</a>)"
)
check_dep_fs_outdated_version = (
    "FreeSurfer version outdated (found %s, required %s). Please "
    "<a href='https://surfer.nmr.mgh.harvard.edu/fswiki/DownloadAndInstall'>update</a>."
)
check_dep_fs_synth_version = (
    "FreeSurfer detected (found %s, recommended %s). Please "
    "<a href='https://surfer.nmr.mgh.harvard.edu/fswiki/DownloadAndInstall'>update</a> to speed up processing greatly."
)
check_dep_fs_no_tcsh = "FreeSurfer detected (%s), but tcsh is not installed."
check_dep_fs_low_ram = (
    "FreeSurfer detected (%s). With less than %dGB of RAM, processing will be slower."
)
check_dep_graph_error = "Graphviz not detected (<a href='https://graphviz.org/download/'>Installation info</a>)"
check_dep_graph_found = "Graphviz detected"
check_dep_slicer_error1 = (
    "Slicer not detected (<a href='https://slicer.readthedocs.io/en/latest/user_guide"
    "/getting_started.html#installing-3d-slicer/'>Installation info</a>)"
)
check_dep_slicer_error2 = (
    "Required Slicer modules (%s) are missing (<a "
    "href='https://slicer.readthedocs.io/en/latest/user_guide/extensions_manager.html?highlight"
    "=extension%%20manager'>Extensions Manager info</a>)"
)
check_dep_slicer_wrong_version = (
    "Slicer version outdated (found %s, required %s). Please "
    "<a href='https://slicer.readthedocs.io/en/latest/user_guide'>update</a>"
)
check_dep_slicer_found = "Slicer detected (%s)"

fsl_python_error = (
    APPNAME
    + " has been executed using fsl Python instead of system Python.\nThis may depend "
    "on a conflict in FSL(>=6.0.6) and FreeSurfer(<=7.3.2) configurations in your %s file that "
    "impacts on correct functioning of "
    + APPNAME
    + " and maybe other applications.\n"
    + APPNAME
    + " can try to fix your configuration file or to restart with system Python interpreter. Otherwise"
    " you can exit "
    + APPNAME
    + " and fix your configuration manually adding this line to your "
    "configuration file:"
)
fsl_python_error_fix = "Fix error and Restart"
fsl_python_error_restart = "Restart with system Python"
fsl_python_error_exit = "Copy fix line and Exit"
generic_shell_file = "your shell configuration"

toolreference_title = "Tool References"
toolreference_search_label = "Search:"
toolreference_search_hint = "Type to filter (command, url, references)..."
toolreference_clear_btn = "Clear"
toolreference_close_btn = "Close"
toolreference_no_results = "No results found"
toolreference_reference_label = "References"

# Nodes
node_names = {}
node_names["CustomDcm2niix"] = "nifti conversion"
node_names["RobustFOV"] = "neck removal"
node_names["NiiMathRobustFov"] = "neck removal"
node_names["ForceOrient"] = "standard orientation"
node_names["BET"] = "scalp removal"
node_names["SegmentEndocranium"] = "scalp removal"
node_names["SynthStrip"] = "scalp removal"
node_names["AntsPyNetBrainExtraction"] = "scalp removal"
node_names["SynthMorphReg"] = "registration"
node_names["SynthSeg"] = "SynthSeg cortical parcellation"
node_names["FAST"] = "tissue segmentation"
node_names["AntsAtropos"] = "tissue segmentation"
node_names["FLIRT"] = "linear registration"
node_names["ApplyXFM"] = "linear transformation"
node_names["SynthMorphApply"] = "transformation"
node_names["AntsRegistration"] = "registration"
node_names["AntsApplyTransforms"] = "transformation"
node_names["FNIRT"] = "nonlinear registration"
node_names["ApplyWarp"] = "nonlinear transformation"
node_names["InvWarp"] = "inverse transformation"
node_names["DataSink"] = "saving"
node_names["ApplyMask"] = "masking"
node_names["EddyCorrect"] = "eddy current correction (old)"
node_names["Eddy"] = "eddy current correction"
node_names["GenEddyFiles"] = "eddy current correction preparation"
node_names["BEDPOSTX5"] = "diffusion bayesian estimation"
node_names["CustomBEDPOSTX5"] = node_names["BEDPOSTX5"]
node_names["RandomSeedGenerator"] = "random seeds generation"
node_names["ProbTrackX2"] = "probabilistic tractography"
node_names["SumMultiTracks"] = "Parallel tractography merging"
node_names["ReconAll"] = "Recon-all"
node_names["CustomLabel2Vol"] = "linear transformation"
node_names["SegmentHA"] = "hippocampal segmentation"
node_names["MCFLIRT"] = "motion correction"
node_names["CustomSliceTimer"] = "slice timing correction"
node_names["NiiMathSliceTimer"] = "slice timing correction"
node_names["SUSAN"] = "noise reduction"
node_names["FMRIGenSpec"] = "functional model generation"
node_names["ArtifactDetect"] = "outliers detection"
node_names["SpecifyModel"] = "functional model application"
node_names["Level1Design"] = "FEAT files generation"
node_names["FEATModel"] = "design file generation"
node_names["FILMGLS"] = "General-Linear-Model estimation"
node_names["SmoothEstimate"] = "smoothness estimation"
node_names["Cluster"] = "cluster extraction"
node_names["SampleToSurface"] = "surface projection"
node_names["FAST"] = "Tissue segmentation"
node_names["MELODIC"] = "Melodic - IC Analysis"
node_names["SelectFiles"] = "Melodic - Output selection"
node_names["FeatureSpatialPrep"] = "Aroma - Preprocessing"
node_names["FeatureSpatial"] = "Aroma - Spatial feature"
node_names["FeatureTimeSeries"] = "Aroma - Time feature"
node_names["FeatureFrequency"] = "Aroma - Frequency feature"
node_names["AromaClassification"] = "Aroma - Noise classification"
node_names["CustomFilterRegressor"] = "Denoising"
node_names["AntsN4BiasFieldCorrection"] = "Bias Field Correction"
node_names["ZIntNorm"] = "Intensity Normalization"
node_names["DwiCrop"] = "diffusion brain crop"
node_names["DipyDenoise"] = "diffusion denoising"
node_names["DipyTensorFit"] = "diffusion tensor fitting"
node_names["DwiBiasCorrection"] = "diffusion bias field correction"
node_names["DipyMotionCorrection"] = "diffusion motion correction"
node_names["DipyCsdFit"] = "constrained spherical deconvolution"
node_names["DipyTracking"] = "probabilistic fiber tracking"
node_names["DipyAtlasSLR"] = "atlas registration"
node_names["DipyRecoBundlesBuild"] = "bundle clustering"
node_names["DipyRecoBundlesRecognize"] = "bundle recognition"
node_names["DipyBundleUnion"] = "bundle parts concatenation"
node_names["DipyBundleRecovery"] = "bundle refine"
node_names["DipyBundlesToRef"] = "bundle reference transformation"
node_names["AffineToRAS"] = "affine RAS conversion"
node_names["AntsMotionCorrection"] = "motion correction"
node_names["AntsComposeTransform"] = "transform composition"
node_names["NilearnSmooth"] = "spatial smoothing"
node_names["NilearnFirstLevel"] = "first-level GLM estimation"

license_consent_title = "Third-party tool licenses"
license_consent_banner = (
    "SWANe is a research tool, not a medical device. Several external tools it "
    "uses (FSL, FreeSurfer, 3D Slicer, dcm2niix, antspyx) are licensed for non-clinical, "
    "non-commercial use only. By accepting, you agree to comply with each tool's "
    "license and to use SWANe accordingly."
)
mainwindow_home_license_link = "license"
license_consent_progress = "License {current} of {total}: {tool}"
license_consent_preparing = "Preparing licenses..."
license_consent_resolution_error = (
    "SWANe could not prepare the third-party license texts. The application "
    "will close; please restart it and report the problem if it persists."
)
license_consent_accept_button = "I ACCEPT"
license_consent_scroll_hint = "Please scroll to the end of the license to continue."
license_consent_source_online = (
    "Installed license file not found for {tool}; showing the current online "
    "license, which may differ from your installed version."
)
license_consent_source_bundled = (
    "Could not load the online license for {tool}; showing a bundled copy that "
    "may differ from your installed version."
)
license_consent_fsl_not_installed = (
    "FSL is not installed. SWANe still asks you to accept its license because "
    "it also covers the MNI152NLin6Asym template SWANe downloads and uses "
    "(AROMA registration target, XTRACT/FLAT1)."
)
subj_tab_wf_crashed = (
    "Workflow execution crashed unexpectedly. Check the logs for details."
)
subj_tab_wf_node_failed = (
    "Workflow execution finished with failed nodes. Check the nodes marked in "
    "red and their crash files for details."
)
