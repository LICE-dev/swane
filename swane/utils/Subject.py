import os
import shutil

from swane.utils.DataInputList import DataInputList, ImageModality
from enum import Enum, auto
from swane.config.ConfigManager import ConfigManager
from swane.config import dependency_policy
from swane.utils.SubjectInputStateList import SubjectInputStateList
from swane.utils.DependencyManager import DependencyManager, user_subjects_dir
from swane.utils.freesurfer_location import (
    RESERVATION_DIR,
    FreesurferLocation,
    clear_location,
    get_swane_id,
    is_usable_subjects_dir,
    marker_owner,
    recorded_location,
    release,
    reserve_name,
    save_location,
)
from swane.workers.DicomSearchWorker import DicomSearchWorker
from swane.workers.worker_pool import start_worker
from swane.resources import strings
import traceback
from swane.nipype_pipeline.workflows.workflow_constants import FS_DIR, RESULT_DIR
from multiprocessing import Queue
from swane.utils.ToolReference import get_command_info
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from swane.nipype_pipeline.MainWorkflow import MainWorkflow
    from swane.workers.WorkflowMonitorWorker import WorkflowMonitorWorker
    from swane.workers.WorkflowProcess import WorkflowProcess
    from swane.workers.SlicerExportWorker import SlicerExportWorker


class SubjectRet(Enum):
    FolderNotFound = auto()
    PathBlankSpaces = auto()
    FolderOutsideMain = auto()
    FolderAlreadyExists = auto()
    InvalidFolderTree = auto()
    ConfigError = auto()
    ValidFolder = auto()
    DataInputNonEmpty = auto()
    DataInputLoading = auto()
    DataInputWarningNoDicom = auto()
    DataInputWarningMultiSubj = auto()
    DataInputWarningMultiStudy = auto()
    DataInputWarningMultiSeries = auto()
    DataInputValid = auto()
    DataImportErrorVolumesMax = auto()
    DataImportErrorVolumesMin = auto()
    DataImportErrorModality = auto()
    DataImportErrorCopy = auto()
    DataImportCompleted = auto()
    GenWfMissingRequisites = auto()
    GenWfError = auto()
    GenWfCompleted = auto()
    ExecWfResume = auto()
    ExecWfResumeIncompatible = auto()
    ExecWfResumeFreesurfer = auto()
    ExecWfStarted = auto()
    ExecWfStopped = auto()
    ExecWfStatusError = auto()
    ExecWfFreesurferDirUnusable = auto()


class Subject:
    GRAPH_DIR_NAME = "graph"
    GRAPH_FILE_PREFIX = "graph_"
    GRAPH_FILE_EXT = "svg"
    GRAPH_TYPE = "colored"

    def __init__(
        self, global_config: ConfigManager, dependency_manager: DependencyManager
    ):
        self.global_config: ConfigManager = global_config
        self.folder: str = None
        self.name: str = None
        self.input_state_list: SubjectInputStateList = None
        self.config: ConfigManager = None
        self.dependency_manager: DependencyManager = dependency_manager
        self.workflow: "MainWorkflow" = None
        self.workflow_process: "WorkflowProcess" = None
        self.workflow_monitor_work: "WorkflowMonitorWorker" = None

    def load(self, subject_folder: str) -> SubjectRet:
        """
        Load subject information from a folder, generate subject configuration and input_state_list

        Parameters
        ----------
        subject_folder: str
            The folder to scan

        Returns
        -------
        A return code from SubjectRet

        """

        check = self.check_subject_folder(subject_folder)
        if check != SubjectRet.ValidFolder:
            return check

        self.folder = os.path.abspath(subject_folder)
        self.name = os.path.basename(self.folder)
        self.migrate_legacy_dicom_folders()
        self.input_state_list = SubjectInputStateList(
            self.dicom_folder(), self.global_config
        )
        self.create_config(self.dependency_manager)
        return SubjectRet.ValidFolder

    #: DICOM subfolders renamed in past releases (old name -> new name).
    LEGACY_DICOM_FOLDERS = {
        "venous_ct": "ct_angiography",
        "venous_ct2": "ct_angiography2",
        "venous_ct3": "ct_angiography3",
        "venous_ct4": "ct_angiography4",
    }

    def migrate_legacy_dicom_folders(self) -> list:
        """
        Rename the DICOM subfolders of this subject that use a legacy input name.

        A folder is renamed only if the legacy one exists and the new one is
        missing or an empty placeholder (created by the subject folder tree
        check), so the call is idempotent and never overwrites loaded data.

        Returns
        -------
        The list of legacy folder names that were renamed.
        """

        renamed = []
        dicom_root = self.dicom_folder()
        for old_name, new_name in self.LEGACY_DICOM_FOLDERS.items():
            old_path = os.path.join(dicom_root, old_name)
            new_path = os.path.join(dicom_root, new_name)
            if not os.path.isdir(old_path):
                continue
            if os.path.isdir(new_path) and not os.listdir(new_path):
                os.rmdir(new_path)
            if not os.path.exists(new_path):
                os.rename(old_path, new_path)
                renamed.append(old_name)
        return renamed

    def prepare_scan_dicom_folders(
        self,
    ) -> tuple[dict[DataInputList, DicomSearchWorker], int]:
        """
        Generates a DicomSearchWorker for every data input

        Parameters
        ----------

        Returns
        -------
        A tuple formed by:
            A dict wich keys are data inputs and values are the relative DicomSearchWorkers
            An int with the number of files to be scanned by that worker

        """
        dicom_scanners = {}
        total_files = 0
        for data_input in self.input_state_list:
            dicom_scanners[data_input] = self.gen_dicom_search_worker(data_input)
            total_files = total_files + dicom_scanners[data_input].get_files_len() + 1
        return dicom_scanners, total_files

    def gen_dicom_search_worker(self, data_input: DataInputList) -> DicomSearchWorker:
        """
        Generates a Worker that scan the series folder in search for DICOM files.

        Parameters
        ----------
        data_input : DataInputList
            The series folder name to check.

        Returns
        -------
        dicom_src_work : DicomSearchWorker
            The DICOM Search Worker.

        """

        src_path = self.dicom_folder(data_input)
        dicom_src_work = DicomSearchWorker(src_path)
        dicom_src_work.load_dir()

        return dicom_src_work

    def execute_scan_dicom_folders(
        self,
        dicom_scanners: dict[DataInputList, DicomSearchWorker],
        status_callback: callable = None,
        progress_callback: callable = None,
    ):
        """
        Load subject information from a folder, generate subject configuration and input_state_list

        Parameters
        ----------
        dicom_scanners: dict[DataInputList, DicomSearchWorker]
            The list of DicomSearchWorker for every data input
        status_callback: callable, optional
            The function to notify return code. Default is None
        progress_callback: callable, optional
            The function to notify scan progress. Default is None

        """
        for data_input in self.input_state_list:
            if data_input in dicom_scanners:
                self.check_input_folder_step2(
                    data_input,
                    dicom_scanners[data_input],
                    progress_callback=progress_callback,
                    status_callback=status_callback,
                )
                if status_callback is not None:
                    status_callback(data_input, SubjectRet.DataInputLoading)

    def check_input_folder(
        self,
        data_input: DataInputList,
        status_callback: callable = None,
        progress_callback: callable = None,
    ):
        """
        Checks if the series folder labelled data_input contains DICOM files.
        If PersistentProgressDialog is not None, it will be used to show the scan progress.

        Parameters
        ----------
        data_input : DataInputList
            The series folder name to check.
        status_callback: callable, optional
            The function to notify update to UI. Default is None
        progress_callback : callable, optional
            A callback function to notify progress. The default is None.

        Returns
        -------
        None.

        """

        dicom_src_work = self.gen_dicom_search_worker(data_input)
        self.check_input_folder_step2(
            data_input,
            dicom_src_work,
            status_callback=status_callback,
            progress_callback=progress_callback,
        )

    def check_input_folder_step2(
        self,
        data_input: DataInputList,
        dicom_src_work: DicomSearchWorker,
        status_callback: callable = None,
        progress_callback: callable = None,
    ):
        """
        Starts the DICOM files scan Worker into the series folder on a new thread.

        Parameters
        ----------
        data_input : DataInputList
            The series folder name to check.
        dicom_src_work : DicomSearchWorker
            The DICOM Search Worker.
        status_callback: callable
            The function to notify update to UI. Default is None
        progress_callback : callable, optional
            A callback function to notify progress. The default is None.

        Returns
        -------
        None.

        """

        dicom_src_work.signal.sig_finish.connect(
            lambda src, name=data_input, callback=status_callback: self.check_input_folder_step3(
                name, src, callback
            )
        )

        if progress_callback is not None:
            dicom_src_work.signal.sig_loop.connect(
                lambda i, maximum=dicom_src_work.get_files_len() + 1: progress_callback(
                    i, maximum
                )
            )
        start_worker(dicom_src_work)

    def check_input_folder_step3(
        self,
        data_input: DataInputList,
        dicom_src_work: DicomSearchWorker,
        status_callback: callable = None,
    ):
        """
        Updates SWANe UI at the end of the DICOM files scan Worker execution for a subject.

        Parameters
        ----------
        data_input : DataInputList
            The series folder name to check.
        dicom_src_work : DicomSearchWorker
            The DICOM Search Worker.
        status_callback: callable.
            The function to notify update to UI. Default is None

        Returns
        -------
        None.

        """

        subjects_list = dicom_src_work.tree.get_subject_list()

        if len(subjects_list) == 0:
            if status_callback is not None:
                status_callback(
                    data_input, SubjectRet.DataInputWarningNoDicom, dicom_src_work
                )
            return

        if len(subjects_list) > 1:
            if status_callback is not None:
                status_callback(
                    data_input, SubjectRet.DataInputWarningMultiSubj, dicom_src_work
                )
            return

        studies_list = dicom_src_work.tree.get_studies_list(subjects_list[0])

        if len(studies_list) != 1:
            if status_callback is not None:
                status_callback(
                    data_input, SubjectRet.DataInputWarningMultiStudy, dicom_src_work
                )
            return

        series_list = dicom_src_work.tree.get_series_list(
            subjects_list[0], studies_list[0]
        )

        if len(series_list) != 1:
            if status_callback is not None:
                status_callback(
                    data_input, SubjectRet.DataInputWarningMultiSeries, dicom_src_work
                )
            return

        series = dicom_src_work.tree.get_series(
            subjects_list[0], studies_list[0], series_list[0]
        )

        if series is None:
            if status_callback is not None:
                status_callback(
                    data_input, SubjectRet.DataInputWarningNoDicom, dicom_src_work
                )
            return

        self.input_state_list[data_input].loaded = True
        self.input_state_list[data_input].volumes = series.volumes
        if status_callback is not None:
            status_callback(data_input, SubjectRet.DataInputValid, dicom_src_work)

    def dicom_import_to_folder(
        self,
        data_input: DataInputList,
        copy_list: list,
        vols: int,
        mod: str,
        force_modality: bool,
        progress_callback: callable = None,
    ) -> SubjectRet:
        """
        Copies the files inside the selected folder in the input list into the folder specified by data_input var.

        Parameters
        ----------
        data_input : DataInputList
            The name of the series to which couple the selected file.

        Returns
        -------
        None.

        """
        # series already loaded
        if self.input_state_list[data_input].loaded:
            return SubjectRet.DataInputNonEmpty
        # number of volumes check
        if data_input.value.max_volumes != -1 and vols > data_input.value.max_volumes:
            return SubjectRet.DataImportErrorVolumesMax
        if vols < data_input.value.min_volumes:
            return SubjectRet.DataImportErrorVolumesMin

        # modality check
        if (
            not data_input.value.is_image_modality(ImageModality.from_string(mod))
            and not force_modality
        ):
            return SubjectRet.DataImportErrorModality

        dest_path = os.path.join(self.dicom_folder(), str(data_input))

        try:
            copied = False
            for thisFile in copy_list:
                if not os.path.isfile(thisFile):
                    continue

                shutil.copy(thisFile, dest_path)
                copied = True
                if progress_callback is not None:
                    progress_callback(1)

            if copied:
                return SubjectRet.DataImportCompleted
            else:
                return SubjectRet.DataImportErrorCopy
        except:
            return SubjectRet.DataImportErrorCopy

    def create_config(self, dependency_manager: DependencyManager):
        """
        Generate the subject configuration reading its config file.

        Parameters
        ----------
        dependency_manager: DependencyManager
            the application dependency manager

        Returns
        -------
        None.

        """
        self.config = ConfigManager(self.folder, global_config=self.global_config)
        self.config.check_dependencies(dependency_manager, self.global_config)

    def dicom_folder(self, data_input: DataInputList = None) -> str:
        """
        Get a dicom folder path

        Parameters
        ----------
        data_input: DataInputList, optional
            if specified, return the relative dicom subfolder

        Returns
        -------
            The requested dicom folder path

        """

        if type(data_input) is not DataInputList:
            return os.path.join(
                self.folder, self.global_config.get_default_dicom_folder()
            )
        else:
            return os.path.join(
                self.folder,
                self.global_config.get_default_dicom_folder(),
                str(data_input),
            )

    def dicom_folder_count(self, data_input: DataInputList) -> int:
        """
        Counts files in a dicom folder

        Parameters
        ----------
        data_input: DataInputList
            the data input dicom folder to scan

        Returns
        -------
            The file count as an int

        """
        try:
            dicom_path = self.dicom_folder(data_input)
            count = len(
                [
                    entry
                    for entry in os.listdir(dicom_path)
                    if os.path.isfile(os.path.join(dicom_path, entry))
                ]
            )
            return count
        except:
            return 0

    def check_subject_folder(self, subject_folder: str) -> SubjectRet:
        """
        Check if a path is a valid subject folder

        Parameters
        ----------
        subject_folder: str
            the path to check

        Returns
        -------
            A SubjectRet code

        """
        if not os.path.exists(subject_folder):
            return SubjectRet.FolderNotFound

        if " " in subject_folder:
            return SubjectRet.PathBlankSpaces

        if not os.path.abspath(subject_folder).startswith(
            os.path.abspath(self.global_config.get_main_working_directory() + os.sep)
        ):
            return SubjectRet.FolderOutsideMain

        if not self.check_subject_subtree(subject_folder):
            return SubjectRet.InvalidFolderTree

        return SubjectRet.ValidFolder

    def clear_import_folder(self, data_input: DataInputList) -> bool:
        """
        Clears the subject series folder.

        Parameters
        ----------
        data_input : DataInputList
            The series folder name to clear.

        Returns
        -------
        False if exception raised, True otherwise.

        """
        try:
            src_path = self.dicom_folder(data_input)

            shutil.rmtree(src_path, ignore_errors=True)
            os.makedirs(src_path, exist_ok=True)

            # Reset the workflows related to the deleted DICOM images
            src_path = os.path.join(
                self.workflow_dir(),
                data_input.value.workflow_name,
            )
            shutil.rmtree(src_path, ignore_errors=True)
            self.input_state_list[data_input].loaded = False
            self.input_state_list[data_input].volumes = 0
            return True
        except:
            return False

    def check_subject_subtree(self, subject_folder: str) -> bool:
        """
        Check if a directory is a valid subject folder

        Parameters
        ----------
        subject_folder : str
            The directory path to check.

        Returns
        -------
        bool
            True if the directory is a valid subject folder, otherwise False.

        """

        for data_input in DataInputList:
            if not os.path.exists(
                os.path.join(
                    subject_folder,
                    self.global_config.get_default_dicom_folder(),
                    str(data_input),
                )
            ):
                return False

        return True

    def fix_subject_folder_subtree(self, subject_folder: str):
        """
        Update an existing folder with the subject subfolder structure.

        Parameters
        ----------
        subject_folder : str
            The directory path to update into a subject folder.

        Returns
        -------
        None.

        """

        for data_input in DataInputList:
            if not os.path.exists(
                os.path.join(
                    subject_folder,
                    self.global_config.get_default_dicom_folder(),
                    str(data_input),
                )
            ):
                os.makedirs(
                    os.path.join(
                        subject_folder,
                        self.global_config.get_default_dicom_folder(),
                        str(data_input),
                    ),
                    exist_ok=True,
                )

    def create_new_subject_dir(self, subject_name: str) -> SubjectRet:
        """
        Create a new subject folder and subfolders.

        Parameters
        ----------
        subject_name : str
            The subject folder name.

        Returns
        -------
        True if no Exception raised.

        """
        invalid_chars = r"\/:*?<>|"

        if subject_name is None or subject_name == "":
            return SubjectRet.FolderNotFound
        elif (
            any(char in invalid_chars for char in subject_name)
            or subject_name.isspace()
            or " " in subject_name
        ):
            return SubjectRet.PathBlankSpaces
        elif os.path.exists(
            os.path.join(self.global_config.get_main_working_directory(), subject_name)
        ):
            return SubjectRet.FolderAlreadyExists
        else:
            base_folder = os.path.abspath(
                os.path.join(
                    self.global_config.get_main_working_directory(), subject_name
                )
            )
            dicom_folder = os.path.join(
                base_folder, self.global_config.get_default_dicom_folder()
            )
            try:
                for data_input in DataInputList:
                    os.makedirs(
                        os.path.join(dicom_folder, str(data_input)), exist_ok=True
                    )
            except OSError:
                return SubjectRet.FolderNotFound

            try:
                return self.load(base_folder)
            except Exception:
                return SubjectRet.ConfigError

    def can_generate_workflow(self) -> bool:
        """
        Check if requisites for workflow generation are met

        Returns
        -------
        True if workflow can be generated
        """
        return (
            self.input_state_list.is_ref_loaded()
            and (
                not dependency_policy.FSL_MANDATORY or self.dependency_manager.is_fsl()
            )
            and self.dependency_manager.is_dcm2niix()
        )

    def graph_dir(self) -> str:
        """
        Returns
        -------
        The path of graph directory
        """
        return os.path.join(self.folder, Subject.GRAPH_DIR_NAME)

    def graph_file(self, long_name: str):
        """
        Parameters
        ----------
        long_name: str
            The workflow complete name
        Returns
        -------
        The complete path of graph file with the specified name
        """
        graph_name = long_name.lower().replace(" ", "_")
        return os.path.join(
            self.graph_dir(),
            Subject.GRAPH_FILE_PREFIX + graph_name + "." + Subject.GRAPH_FILE_EXT,
        )

    def result_dir(self) -> str:
        """
        Returns
        -------
        The subject results directory path
        """
        return os.path.join(self.folder, RESULT_DIR)

    def scene_path(self) -> str:
        """
        Returns
        -------
        The slicer scene file path
        """
        return os.path.join(
            self.result_dir(), "scene." + self.global_config.get_slicer_scene_ext()
        )

    def generate_workflow(self, generate_graphs: bool = True) -> SubjectRet:
        """
        Generates and populates the Main Workflow, then writes the tool
        references file and the graphviz analysis graphs (best effort: their
        failure is logged and does not fail the generation).

        Parameters
        ----------
        generate_graphs: bool.
            If True, svg graphics of workflows are generated. Default is True.

        Returns
        -------
        SubjectRet corresponding to success or failure

        """

        if not self.can_generate_workflow():
            return SubjectRet.GenWfMissingRequisites

        # Main Workflow generation
        if self.workflow is None:

            # Node List population
            try:
                from swane.nipype_pipeline.MainWorkflow import MainWorkflow

                self.workflow = MainWorkflow(
                    name=self.name + strings.WF_DIR_SUFFIX,
                    base_dir=self.folder,
                    global_config=self.global_config,
                    subject_config=self.config,
                    dependency_manager=self.dependency_manager,
                    subject_input_state_list=self.input_state_list,
                )
            except:
                traceback.print_exc()
                # TODO: should we generate a crash file in the log folder?
                return SubjectRet.GenWfError

        # The references list and the analysis graphs are informative extras:
        # a failure here must not turn a valid workflow into a generation error
        try:
            self._write_references_file()
        except Exception:
            print("Warning: tool references file not written:")
            traceback.print_exc()

        try:
            self._write_workflow_graphs(generate_graphs)
        except Exception:
            print("Warning: workflow graphs not generated:")
            traceback.print_exc()

        return SubjectRet.GenWfCompleted

    def _write_references_file(self):
        """
        Writes references.txt with the citation of every tool used by the workflow.
        """
        interfaces = self.workflow.get_interface_array()
        reference_file = os.path.join(self.folder, "references.txt")
        with open(reference_file, "w", encoding="utf-8") as f:
            written = set()
            for key in interfaces:
                tool = get_command_info(key)
                # Several interface classes can share one reference (aliases)
                if tool is not None and id(tool) not in written:
                    written.add(id(tool))
                    f.write(f"Command: {tool.command}\n")
                    f.write(f"URL: {tool.url}\n")
                    if tool.references:
                        f.write("References:\n")
                        for ref in tool.references:
                            f.write(f" - {ref}\n")
                    f.write("\n" + "=" * 50 + "\n\n")  # separator between tools

    def _write_workflow_graphs(self, generate_graphs: bool):
        """
        Empties the graph folder and, if requested, draws the graphviz graph of
        every subworkflow. A failing graph is skipped: the GUI hides graphs
        whose file is missing.
        """
        graph_dir = self.graph_dir()
        shutil.rmtree(graph_dir, ignore_errors=True)
        os.mkdir(graph_dir)

        if not generate_graphs or not self.dependency_manager.is_graphviz():
            return

        node_list = self.workflow.get_node_array()
        for node in node_list.keys():
            if len(node_list[node].node_list.keys()) > 0:
                try:
                    self.workflow.get_node(node).write_graph(
                        graph2use=self.GRAPH_TYPE,
                        format=Subject.GRAPH_FILE_EXT,
                        # The dot source must not share the output path:
                        # nipype runs "dot -o <base>.svg <dotfile>" and on
                        # Windows dot cannot overwrite its own open input
                        dotfilename=os.path.splitext(
                            self.graph_file(node_list[node].long_name)
                        )[0]
                        + ".dot",
                    )
                except Exception:
                    print(f"Warning: graph of {node} not generated:")
                    traceback.print_exc()

    def is_workflow_process_alive(self) -> bool:
        """
        Checks if a workflow is in execution.

        Returns
        -------
        bool
            True if the workflow is executing, elsewise False.

        """

        try:
            if self.workflow_process is None:
                return False
            return self.workflow_process.is_alive()
        except AttributeError:
            return False

    def workflow_dir(self) -> str:
        """
        Returns
        -------
        The workflow directory path
        """
        return os.path.join(self.folder, self.name + strings.WF_DIR_SUFFIX)

    def workflow_dir_exists(self) -> bool:
        """
        Returns
        -------
        True if a previous workflow execution is found
        """
        return os.path.exists(self.workflow_dir())

    def can_resume_workflow(self) -> bool:
        """
        Returns
        -------
        False if a previous workflow execution has results that this version
        cannot load (e.g. written by an older SWANe whose interfaces have since
        moved), True otherwise
        """
        from swane.nipype_pipeline.engine.cache_compatibility import (
            find_unloadable_result,
        )

        unloadable = find_unloadable_result(self.workflow_dir())
        if unloadable is not None:
            print("Previous workflow execution cannot be resumed: " + unloadable)
            return False
        return True

    def delete_workflow_dir(self):
        """
        Delete any previous workflow execution
        """
        shutil.rmtree(self.workflow_dir(), ignore_errors=True)
        self.delete_result_dir()

    def delete_result_dir(self):
        """
        Delete any previous result
        """
        shutil.rmtree(self.result_dir(), ignore_errors=True)

    def freesurfer_location(self) -> FreesurferLocation:
        """
        Returns
        -------
        The recorded FreeSurfer location or, if none, <subject folder>/FS
        """
        recorded = recorded_location(self.folder)
        if recorded is not None:
            return recorded
        return FreesurferLocation(self.folder, FS_DIR)

    def freesurfer_dir(self) -> str:
        """
        Returns
        -------
        The freesurfer subject directory path
        """
        return self.freesurfer_location().path

    def freesurfer_dir_exists(self) -> bool:
        """
        Returns
        -------
        True if freesurfer subject directory exists
        """
        return os.path.exists(self.freesurfer_dir())

    def delete_freesurfer_dir(self):
        """
        Delete any previous freesurfer run
        """
        recorded = recorded_location(self.folder)
        if recorded is None:
            shutil.rmtree(self.freesurfer_dir(), ignore_errors=True)
        else:
            # A shared SUBJECTS_DIR: delete only what this subject owns
            release(recorded, get_swane_id(self.folder))
            clear_location(self.folder)

        freesurfer_workflow_dir = os.path.join(
            self.workflow_dir(),
            "freesurfer",
        )
        shutil.rmtree(freesurfer_workflow_dir, ignore_errors=True)

    def _runs_recon_all(self) -> bool:
        """
        Returns
        -------
        True if the generated workflow runs recon-all
        """
        return self.workflow is not None and self.workflow.freesurfer_step.has_surface()

    @staticmethod
    def _is_reachable(location: FreesurferLocation) -> bool:
        """
        Returns
        -------
        True if a recorded SUBJECTS_DIR is writable and still holds the
        reservations. An empty folder (e.g. the mount point of a detached
        disk) is not reachable, so its record is never mistaken for foreign.
        """
        return is_usable_subjects_dir(location.subjects_dir) and os.path.isdir(
            os.path.join(location.subjects_dir, RESERVATION_DIR)
        )

    def _owns(self, location: FreesurferLocation) -> bool:
        """
        Returns
        -------
        True if the reservation of location carries this subject id
        """
        owner = marker_owner(location.subjects_dir, location.subject_id)
        return owner == get_swane_id(self.folder)

    def _new_location_available(self) -> bool:
        """
        Returns
        -------
        True if a location can be decided for a subject with no usable record
        """
        if os.path.exists(os.path.join(self.folder, FS_DIR)):
            return True
        if not self.global_config.get_freesurfer_subjects_dir_pref():
            return True
        return is_usable_subjects_dir(user_subjects_dir())

    def _freesurfer_location_available(self, resetting: bool) -> bool:
        """
        Side-effect free check, done before anything is deleted, that
        recon-all will have somewhere to write.

        Parameters
        ----------
        resetting: bool
            True if the recorded FreeSurfer run is about to be deleted, so a
            new location will be decided

        Returns
        -------
        False if the start must be refused with ExecWfFreesurferDirUnusable
        """
        recorded = recorded_location(self.folder)
        if recorded is None:
            return self._new_location_available()
        if not self._is_reachable(recorded):
            return False
        if resetting or not self._owns(recorded):
            return self._new_location_available()
        return True

    def _forget_foreign_recorded_location(self):
        """
        Forget a recorded location whose reservation no longer carries this
        subject id: that FreeSurfer folder is left alone, and a new name is
        chosen.
        """
        recorded = recorded_location(self.folder)
        if (
            recorded is not None
            and self._is_reachable(recorded)
            and not self._owns(recorded)
        ):
            clear_location(self.folder)

    def resolve_freesurfer_location(self) -> FreesurferLocation | None:
        """
        Decide where recon-all writes for this subject.

        The recorded location wins; a subject with a FreeSurfer folder in its
        own folder, or with the SUBJECTS_DIR preference off, uses
        <subject folder>/FS; otherwise a name is reserved in the user's
        SUBJECTS_DIR and recorded.

        Returns
        -------
        The location, or None if the SUBJECTS_DIR to use is not usable
        """
        recorded = recorded_location(self.folder)
        if recorded is not None:
            if not self._is_reachable(recorded):
                return None
            return recorded
        legacy = FreesurferLocation(self.folder, FS_DIR)
        if (
            os.path.exists(legacy.path)
            or not self.global_config.get_freesurfer_subjects_dir_pref()
        ):
            return legacy
        subjects_dir = user_subjects_dir()
        if not is_usable_subjects_dir(subjects_dir):
            return None
        subjects_dir = os.path.abspath(subjects_dir)
        name = reserve_name(subjects_dir, self.name, get_swane_id(self.folder))
        location = FreesurferLocation(subjects_dir, name)
        save_location(self.folder, location)
        return location

    def start_workflow(
        self,
        resume: bool = None,
        resume_freesurfer: bool = None,
        update_node_callback: callable = None,
    ) -> SubjectRet:
        """
        Start the workflow execution in a subprocess

        Parameters
        ----------
        resume: bool, optional
            If True resume previous run, if False delete them, if None and previous run is found, stops. Default is None.
            A previous run whose results this version cannot load is never resumed: unless resume is False, stops
        resume_freesurfer: bool, optional
            If True resume previous fs run , if False delete them, if None and previous fs run is found, stops. Default is None
        update_node_callback: callable, optional
            The method to notify workflow update

        Returns
        -------
        A SubjectRet code

        """
        # Already executing workflow
        if self.is_workflow_process_alive():
            return SubjectRet.ExecWfStatusError
        # Refuses before deleting anything if recon-all has nowhere to write
        if self._runs_recon_all():
            recorded = recorded_location(self.folder)
            resetting = (
                resume_freesurfer is False
                and recorded is not None
                and os.path.exists(recorded.path)
            )
            if not self._freesurfer_location_available(resetting):
                return SubjectRet.ExecWfFreesurferDirUnusable
        # Checks for a previous workflow execution
        if self.workflow_dir_exists():
            if resume is not False and not self.can_resume_workflow():
                return SubjectRet.ExecWfResumeIncompatible
            if resume is None:
                return SubjectRet.ExecWfResume
            elif not resume:
                self.delete_workflow_dir()
                self.delete_result_dir()

        # Checks for a previous workflow FreeSurfer execution
        if self.config.get_workflow_freesurfer_pref():
            if self._runs_recon_all():
                self._forget_foreign_recorded_location()
            if self.freesurfer_dir_exists():
                if resume_freesurfer is None:
                    return SubjectRet.ExecWfResumeFreesurfer
                elif not resume_freesurfer:
                    self.delete_freesurfer_dir()

        # Decides where recon-all writes, reserving a SUBJECTS_DIR name if needed
        if self._runs_recon_all():
            location = self.resolve_freesurfer_location()
            if location is None:
                return SubjectRet.ExecWfFreesurferDirUnusable
            self.workflow.set_freesurfer_location(
                location.subjects_dir, location.subject_id
            )

        queue = Queue(maxsize=500)

        # Generates a Monitor Worker to receive workflows notifications
        from swane.workers.WorkflowMonitorWorker import WorkflowMonitorWorker

        self.workflow_monitor_work = WorkflowMonitorWorker(queue)
        if update_node_callback is not None:
            self.workflow_monitor_work.signal.log_msg.connect(update_node_callback)
        start_worker(self.workflow_monitor_work)

        # Starts the workflow on a new process
        from swane.workers.WorkflowProcess import WorkflowProcess

        self.workflow_process = WorkflowProcess(self.name, self.workflow, queue)
        self.workflow_process.start()
        return SubjectRet.ExecWfStarted

    def stop_workflow(self) -> SubjectRet:
        """
        Stop a running workflow execution

        Returns
        -------
        A SubjectRet code

        """
        if not self.is_workflow_process_alive():
            return SubjectRet.ExecWfStatusError
        # Workflow killing
        self.workflow_process.stop_event.set()
        return SubjectRet.ExecWfStopped

    def reset_workflow(self, force: bool = False) -> bool:
        """
        Set the workflow var to None.
        Resets the UI.
        Works only if the worklow is not in execution or if force var is True.

        Parameters
        ----------
        force : bool, optional
            Force the usage of this function during workflow execution. The default is False.

        Returns
        -------
        True if workflow was generated

        """

        if self.workflow is None:
            return False
        if not force and self.is_workflow_process_alive():
            return False

        self.workflow = None
        return True

    def generate_scene(self, progress_callback: callable = None):
        """
        Exports the workflow results into 3D Slicer using a new thread.

        Returns
        -------
        None.

        """

        from swane.utils.slicer_isolation import extension_module_dirs
        from swane.workers.SlicerExportWorker import SlicerExportWorker

        slicer_thread = SlicerExportWorker(
            self.global_config.get_slicer_path(),
            self.result_dir(),
            self.global_config.get_slicer_scene_ext(),
            self.config,
            module_paths=extension_module_dirs(
                self.global_config.get_slicer_extensions_state(),
                DependencyManager.SLICER_MODULES,
            ),
        )
        if progress_callback is not None:
            slicer_thread.signal.export.connect(progress_callback)
        start_worker(slicer_thread)
