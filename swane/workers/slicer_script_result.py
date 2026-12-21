#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Slicer Python Script for Multi-Modal Data Import and Visualization

This script is designed to run inside 3D Slicer. It imports multiple imaging modalities,
creates segmentations, 3D models, and loads FreeSurfer surfaces and overlays.

Features:
- Load anatomical and functional MRI volumes
- Load DTI tracts and create 3D models
- Load veins and sEEG electrodes
- Load FreeSurfer surfaces, segmentations, and overlays
- Save the Slicer scene

Note:
- This script is intended to run within Slicer's Python environment.
- External libraries: SimpleITK, subprocess, os, glob, argparse
"""

import json
import os
import re
import sys
import glob
import subprocess
import argparse

# slicer/vtk/qt are auto-injected as globals only into the script Slicer runs
# directly via --python-script; this module must import them explicitly so
# it also works when imported (e.g. by slicerrc_swane.py, at Slicer startup)
# to reuse install_timecourse_viewer() without re-running the whole
# export.
import slicer
import vtk
import qt

# -----------------------------
# Utility Functions
# -----------------------------


def _make_colormap_transparent_at_zero(
    display_node,
    color_node_id: str,
    window_min: float,
    window_max: float,
    volume_name: str,
):
    """
    Clone the color table assigned to a volume and make the entries around
    value 0 fully transparent, so no-signal voxels let the layer below show
    through instead of being painted with the LUT's zero color.

    Works for both one-sided (e.g. Cold-to-Hot) and diverging (signed,
    e.g. Blue-Red) LUTs, since it locates the table entry that corresponds
    to the value 0 given the volume's own window bounds, rather than
    assuming 0 sits at either end of the range.

    Parameters
    ----------
    display_node : vtkMRMLScalarVolumeDisplayNode
        Display node of the volume; its color node is replaced with the
        edited clone.
    color_node_id : str
        ID of the original (shared) Slicer color node.
    window_min, window_max : float
        Display window bounds actually applied to the volume (must match
        what was set via SetWindowLevelMinMax so the 0 entry is located
        correctly).
    volume_name : str
        Used only to name the cloned color node.

    Returns
    -------
    None
    """
    original_color_node = slicer.mrmlScene.GetNodeByID(color_node_id)
    if original_color_node is None:
        original_color_node = slicer.mrmlScene.GetFirstNodeByName(color_node_id)
    if original_color_node is None or window_max <= window_min:
        return
    if not original_color_node.IsA("vtkMRMLColorTableNode"):
        # Procedural color nodes (e.g. "PET-Rainbow2") don't expose an
        # editable, indexed RGBA table, so this technique doesn't apply.
        print(
            f"SLICERLOADER: Cannot hide zero for '{volume_name}': "
            f"color node '{color_node_id}' is not an editable color table"
        )
        return

    n_colors = original_color_node.GetNumberOfColors()
    if n_colors <= 0:
        return

    clone = slicer.mrmlScene.AddNewNodeByClass(
        "vtkMRMLColorTableNode", f"{volume_name}_hide0"
    )
    # Rebuild the table entry-by-entry instead of clone.Copy(original_color_node):
    # Copy() also duplicates the source's SingletonTag, so the clone ends up
    # sharing Slicer's built-in singleton identity. On the next scene
    # save/reload round-trip this either silently drops our edited clone
    # (recent Slicer) or corrupts the shared built-in table for every other
    # volume using it (observed on Slicer 5.6.1). A "User" type table with
    # its own identity, populated by hand, has nothing to collide with.
    clone.SetTypeToUser()
    clone.SetNumberOfColors(n_colors)
    clone.SetNamesInitialised(True)
    original_lut = original_color_node.GetLookupTable()
    for i in range(n_colors):
        r, g, b, a = original_lut.GetTableValue(i)
        clone.SetColor(i, original_color_node.GetColorName(i), r, g, b, a)

    zero_fraction = min(max((0.0 - window_min) / (window_max - window_min), 0.0), 1.0)
    zero_index = int(round(zero_fraction * (n_colors - 1)))
    margin = max(1, round(n_colors * 0.01))
    for i in range(max(0, zero_index - margin), min(n_colors, zero_index + margin + 1)):
        clone.SetOpacity(i, 0.0)

    display_node.SetAndObserveColorNodeID(clone.GetID())


def load_anat(
    scene_dir: str,
    volume_name: str,
    color_node_id: str = None,
    hide_zero: bool = False,
    symmetric_window: bool = False,
):
    """
    Load an anatomical volume (NIfTI) into Slicer.

    Parameters
    ----------
    scene_dir : str
        Directory containing the NIfTI files.
    volume_name : str
        Name of the NIfTI file (with or without ".nii.gz" extension).
    color_node_id : str, optional
        Slicer color node ID to assign to the loaded volume.
    hide_zero : bool, optional
        If True, hide voxels with value == 0 (display only).
    symmetric_window : bool, optional
        If True, force the display window to be centered on 0 (min = -max),
        so a diverging LUT's neutral color always sits at value 0.

    Returns
    -------
    node : vtkMRMLScalarVolumeNode or vtkMRMLMultiVolumeNode
    """
    file_path = os.path.join(scene_dir, volume_name)
    if not file_path.endswith(".nii.gz"):
        file_path += ".nii.gz"

    if not os.path.exists(file_path):
        print(f"SLICERLOADER: File not found: {file_path}")
        return None

    try:
        print(f"SLICERLOADER: Loading {volume_name}")
        # Imported here: only the export needs it, and this module is also
        # imported at every Slicer start by slicerrc_swane.py.
        import SimpleITK as sitk

        reader = sitk.ImageFileReader()
        reader.SetFileName(file_path)
        reader.ReadImageInformation()

        # --- Load ---
        if reader.GetDimension() == 4:
            node = slicer.mrmlScene.AddNewNodeByClass(
                "vtkMRMLMultiVolumeNode", volume_name
            )
            slicer.modules.multivolumeimporter.widgetRepresentation().self().read4DNIfTI(
                node, file_path
            )
        else:
            node = slicer.util.loadVolume(file_path)

        if not node:
            return None

        # --- Display ---
        node.CreateDefaultDisplayNodes()
        dn = node.GetDisplayNode()

        if color_node_id:
            dn.SetAndObserveColorNodeID(color_node_id)

        # --- Display window: shared by symmetric_window and hide_zero, so
        #     the "value 0" they each reason about is the same one. ---
        window_min = window_max = None
        if symmetric_window or hide_zero:
            image_data = node.GetImageData()
            if image_data:
                min_val, max_val = image_data.GetScalarRange()
                if symmetric_window:
                    abs_max = max(abs(min_val), abs(max_val))
                    window_min, window_max = -abs_max, abs_max
                else:
                    window_min, window_max = min_val, max_val

        if window_min is not None and window_max is not None:
            dn.SetAutoWindowLevel(0)
            dn.SetWindowLevelMinMax(window_min, window_max)

        # --- Hide zero (display-only): make no-signal voxels transparent
        #     via the color table instead of a threshold, so it also works
        #     for signed/diverging maps (threshold would hide one whole side). ---
        if hide_zero and color_node_id and window_min is not None:
            _make_colormap_transparent_at_zero(
                dn, color_node_id, window_min, window_max, volume_name
            )

        return node

    except Exception as e:
        print(f"SLICERLOADER: Failed to load {volume_name}: {e}")
        return None


def lesion_segment(scene_dir: str):
    """
    Create or load an empty lesion segmentation.

    Parameters
    ----------
    scene_dir : str
        Directory for saving or loading the lesion segmentation.

    Returns
    -------
    None
    """
    seg_file = os.path.join(scene_dir, "seg_lesions.seg.nrrd")
    if os.path.exists(seg_file):
        print("SLICERLOADER: Loading existing lesion segment")
        slicer.util.loadSegmentation(seg_file)
    else:
        print("SLICERLOADER: Creating new lesion segment")
        seg_node = slicer.mrmlScene.AddNewNodeByClass(
            "vtkMRMLSegmentationNode", "seg_lesions"
        )
        seg_node.CreateDefaultDisplayNodes()
        seg_node.GetSegmentation().AddEmptySegment("Lesion", "Lesion", [1, 0, 0])
        seg_node.CreateClosedSurfaceRepresentation()
        storage_node = seg_node.CreateDefaultStorageNode()
        storage_node.SetFileName(seg_file)
        storage_node.WriteData(seg_node)


# -----------------------------
# FreeSurfer Loader Functions
# -----------------------------


def load_freesurfer_surf(scene_dir: str, node_name: str, ref_node):
    """
    Load a FreeSurfer surface into Slicer.

    Parameters
    ----------
    scene_dir : str
        Directory containing FreeSurfer files.
    node_name : str
        Surface filename.
    ref_node : vtkMRMLScalarVolumeNode
        Reference volume node for spatial registration.

    Returns
    -------
    surf_node : vtkMRMLModelNode or None
        Loaded surface node, or None if loading failed.
    """
    file_path = os.path.join(scene_dir, node_name)
    if not os.path.exists(file_path):
        return None
    try:
        print(f"SLICERLOADER: Loading surface {node_name}")
        loaded_nodes = vtk.vtkCollection()
        slicer.app.ioManager().loadNodes(
            "FreeSurfer model",
            {"fileName": file_path, "referenceVolumeID": ref_node.GetID()},
            loaded_nodes,
        )
        surf_node = (
            list(loaded_nodes)[0] if loaded_nodes.GetNumberOfItems() > 0 else None
        )
        if surf_node:
            surf_node.GetDisplayNode().SetColor(0.82, 0.82, 0.82)
        return surf_node
    except Exception as e:
        print(f"SLICERLOADER: Failed to load surface {node_name}: {e}")
        return None


def load_freesurfer_overlay(scene_dir: str, node_name: str, surf_node):
    """
    Apply a FreeSurfer scalar overlay to a surface.

    Parameters
    ----------
    scene_dir : str
        Directory containing overlay files.
    node_name : str
        Overlay filename.
    surf_node : vtkMRMLModelNode
        Target surface node.

    Returns
    -------
    None
    """
    file_path = os.path.join(scene_dir, node_name)
    if not os.path.exists(file_path) or surf_node is None:
        return
    try:
        print(f"SLICERLOADER: Loading surface overlay {node_name}")
        overlay_node = slicer.util.loadNodeFromFile(
            file_path, "FreeSurferScalarOverlayFile", {"modelNodeId": surf_node.GetID()}
        )
        overlay_node.GetDisplayNode().SetAndObserveColorNodeID(
            "vtkMRMLColorTableNodeFileColdToHotRainbow.txt"
        )
        overlay_node.GetDisplayNode().SetScalarVisibility(False)
    except Exception as e:
        print(f"SLICERLOADER: Failed to load overlay {node_name}: {e}")


# -----------------------------
# Argparse for Input Handling
# -----------------------------


def parse_arguments():
    """
    Parse command-line arguments for the Slicer Python script.

    Returns
    -------
    argparse.Namespace
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Load multi-modal data into Slicer")
    # NB: the results folder is always the process CWD (set by SlicerExportWorker
    # via Popen cwd=result_dir), so no --results_folder argument is exposed.
    parser.add_argument(
        "--dti_threshold",
        type=float,
        default=0.0035,
        help="Threshold for DTI tractography",
    )
    parser.add_argument(
        "--vein_threshold_mr",
        type=float,
        default=97.5,
        help="Threshold for vein detection",
    )
    parser.add_argument(
        "--vein_threshold_ct",
        type=float,
        default=97.5,
        help="Threshold for vein detection",
    )
    parser.add_argument(
        "--no-save",
        dest="no_save",
        action="store_true",
        help="build the scene for inspection but do not write scene.mrb "
        "(and, when run with a main window, leave Slicer open instead of "
        "quitting). Lets results be viewed on demand without spending disk.",
    )
    return parser.parse_args()


# -----------------------------
# FMRI Loader Functions
# -----------------------------


def load_fmri_task(scene_dir: str):
    """
    Load task-based fMRI results into Slicer.

    Parameters
    ----------
    scene_dir : str
        Directory containing fMRI results.

    Returns
    -------
    None
    """
    fmri_path = os.path.join(scene_dir, "fMRI")
    if not os.path.exists(fmri_path):
        return

    print("SLICERLOADER: Loading task-based fMRI")
    for file in os.listdir(fmri_path):
        if file.endswith(".nii.gz"):
            load_anat(
                fmri_path,
                file.replace(".nii.gz", ""),
                "vtkMRMLColorTableNodeFileColdToHotRainbow.txt",
                hide_zero=True,
            )


IC_MIX_TABLE_NAME = "ic_mix"
IC_MIX_TABLE_ATTRIBUTE = "SwaneICMix"
IC_FTMIX_TABLE_NAME = "ic_ftmix"
IC_FTMIX_TABLE_ATTRIBUTE = "SwaneICFTMix"
# TR in seconds, stored as a string attribute of the ic_mix table
IC_TR_ATTRIBUTE = "SwaneTR"
IC_FTMIX_FILE = "ica_ftmix"
IC_TR_FILE = "ica_tr.txt"


def ftmix_frequencies(n_rows: int, tr: float):
    """
    Frequency, in Hz, of each row of MELODIC's power spectrum file
    (``melodic_FTmix``, saved by SWANe as ``ica_ftmix``).

    The mapping was measured on MELODIC itself, as a black box: synthetic
    data with a sinusoid of known frequency ``j / (N * TR)`` put the peak of
    the matching component in row ``j - 1`` for an even number of volumes N
    (N / 2 rows). With an odd N the file has (N + 1) / 2 rows and the peak of
    a near-Nyquist sinusoid (N=151, j=75; N=101, j=50) falls in the last row,
    so the rows span 1 / (2 * rows * TR) ... 1 / (2 * TR) in both cases. The
    heavy test ``test_ic_spectrum_melodic.py`` pins this on a real MELODIC.

    Parameters
    ----------
    n_rows : int
        Number of rows of the spectrum file.
    tr : float
        Repetition time, in seconds.

    Returns
    -------
    list[float]
        ``frequencies[k]`` is the frequency of row ``k``.
    """
    return [(k + 1) / (2.0 * n_rows * tr) for k in range(n_rows)]


# The plot view Slicer's Plots logic shows a chart in.
SLICER_PLOT_VIEW_TAG = "PlotView1"


def split_plot_view(layout_xml: str, top_tag: str, bottom_tag: str):
    """
    Stack two plot views where a Slicer layout has its main plot view.

    The view tagged ``PlotView1`` (the one Slicer's Plots logic uses) is
    replaced, in its own cell, by a vertical layout of two plot views tagged
    ``top_tag`` and ``bottom_tag``, so the two charts share the space of the
    original one and every other view of the layout is left unchanged.

    Parameters
    ----------
    layout_xml : str
        A Slicer layout description.
    top_tag : str
        Singleton tag of the upper plot view.
    bottom_tag : str
        Singleton tag of the lower plot view.

    Returns
    -------
    str or None
        The new layout description, or None if the description does not
        parse or has no ``PlotView1`` plot view.
    """
    import copy
    import xml.etree.ElementTree as ET

    try:
        root = ET.fromstring(layout_xml)
    except ET.ParseError:
        return None

    for item in root.iter("item"):
        view = item.find("view")
        if (
            view is None
            or view.get("class") != "vtkMRMLPlotViewNode"
            or view.get("singletontag") != SLICER_PLOT_VIEW_TAG
        ):
            continue
        stacked = ET.Element("layout", {"type": "vertical"})
        for tag, label in ((top_tag, "P1"), (bottom_tag, "P2")):
            new_view = copy.deepcopy(view)
            new_view.set("singletontag", tag)
            label_property = next(
                (
                    prop
                    for prop in new_view.findall("property")
                    if prop.get("name") == "viewlabel"
                ),
                None,
            )
            if label_property is None:
                label_property = ET.SubElement(
                    new_view, "property", {"name": "viewlabel", "action": "default"}
                )
            label_property.text = label
            ET.SubElement(stacked, "item").append(new_view)
        item.remove(view)
        item.append(stacked)
        return ET.tostring(root, encoding="unicode")
    return None


def _read_ic_mix(fmri_dir: str):
    """
    Parse IC's mix file into one timecourse per
    independent component.

    The file has one row per fMRI timepoint and one column per component.

    Parameters
    ----------
    fmri_dir : str
        Directory containing the ic_mix file.

    Returns
    -------
    list[list[float]] or None
        ``timecourses[i]`` is the timecourse of IC ``i + 1``, or None if the
        file is missing or unreadable.
    """
    # The component time-series file is "ica_mix" for new results (both
    # engines) and "melodic_mix" for results produced before the rename;
    # accept either so that old result folders still load.
    mix_path = os.path.join(fmri_dir, "ica_mix")
    if not os.path.exists(mix_path):
        mix_path = os.path.join(fmri_dir, "melodic_mix")
    return _read_ic_columns(mix_path)


def _read_ic_columns(path: str):
    """
    Parse a MELODIC text matrix with one column per independent component.

    Parameters
    ----------
    path : str
        The matrix file.

    Returns
    -------
    list[list[float]] or None
        ``columns[i]`` is the column of IC ``i + 1``, or None if the file is
        missing or unreadable.
    """
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r") as matrix_file:
            rows = [line.split() for line in matrix_file if line.strip()]
        n_components = len(rows[0])
        return [[float(row[ic]) for row in rows] for ic in range(n_components)]
    except Exception as e:
        print(f"SLICERLOADER: Failed to read {os.path.basename(path)}: {e}")
        return None


def _read_ic_ftmix(fmri_dir: str):
    """
    Parse MELODIC's power spectrum file (``ica_ftmix``) into one spectrum per
    independent component.

    Parameters
    ----------
    fmri_dir : str
        Directory containing the ica_ftmix file.

    Returns
    -------
    list[list[float]] or None
        ``spectra[i]`` is the power spectrum of IC ``i + 1`` (rows mapped to
        Hz by ``ftmix_frequencies``), or None for results saved without it.
    """
    return _read_ic_columns(os.path.join(fmri_dir, IC_FTMIX_FILE))


def _read_tr(fmri_dir: str):
    """
    Read the repetition time saved next to the resting-state results.

    Parameters
    ----------
    fmri_dir : str
        Directory containing the ica_tr.txt file.

    Returns
    -------
    float or None
        The TR in seconds, or None if missing, unreadable or not a positive
        finite number.
    """
    import math

    tr_path = os.path.join(fmri_dir, IC_TR_FILE)
    try:
        with open(tr_path, "r") as tr_file:
            tr = float(tr_file.read().strip())
    except (OSError, ValueError):
        return None
    if not math.isfinite(tr) or tr <= 0:
        return None
    return tr


def _bake_ic_table(columns, name: str, attribute: str):
    """
    Store one column per independent component (``IC1``...``ICn``) in a
    vtkMRMLTableNode flagged with ``attribute``.

    Parameters
    ----------
    columns : list[list[float]]
        ``columns[i]`` holds the values of IC ``i + 1``.
    name : str
        Name of the table node.
    attribute : str
        Attribute set to "1" so the viewer can find the table.

    Returns
    -------
    vtkMRMLTableNode
    """
    table_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLTableNode", name)
    table_node.SetAttribute(attribute, "1")
    table = table_node.GetTable()
    for ic, values in enumerate(columns, start=1):
        column = vtk.vtkDoubleArray()
        column.SetName(f"IC{ic}")
        for value in values:
            column.InsertNextValue(value)
        table.AddColumn(column)
    table.Modified()
    return table_node


def _bake_ic_mix_table(fmri_dir: str):
    """
    Store each independent component's timecourse, power spectrum and the
    TR as vtkMRMLTableNodes saved with the scene.

    The original ic_mix, ica_ftmix and ica_tr.txt files live next to the
    zstat NIfTI files on disk, but once results are bundled into a .mrb
    Slicer extracts volumes into its own temporary layout and that folder is
    no longer reachable. Baking them into table nodes keeps them available to
    the interactive timecourse viewer after save/reload. Results saved before
    the spectrum and TR files existed get the timecourse table only.

    Parameters
    ----------
    fmri_dir : str
        Directory containing the ic_mix file.

    Returns
    -------
    None
    """
    timecourses = _read_ic_mix(fmri_dir)
    if not timecourses:
        return

    mix_table = _bake_ic_table(timecourses, IC_MIX_TABLE_NAME, IC_MIX_TABLE_ATTRIBUTE)
    tr = _read_tr(fmri_dir)
    if tr is not None:
        mix_table.SetAttribute(IC_TR_ATTRIBUTE, repr(tr))
    spectra = _read_ic_ftmix(fmri_dir)
    if spectra:
        _bake_ic_table(spectra, IC_FTMIX_TABLE_NAME, IC_FTMIX_TABLE_ATTRIBUTE)
    print(
        f"SLICERLOADER: Baked ic_mix timecourses "
        f"({len(timecourses)} IC(s), spectrum: {bool(spectra)}, TR: {tr}) "
        f"into scene"
    )


def load_fmri_resting_state(scene_dir: str):
    """
    Load resting-state fMRI volumes and their IC timecourses.

    Parameters
    ----------
    scene_dir : str
        Directory containing resting-state fMRI results.

    Returns
    -------
    None
    """
    fmri_dir = os.path.join(scene_dir, "fMRI_resting_state")
    if not os.path.exists(fmri_dir):
        return

    pattern = os.path.join(fmri_dir, "r-*[0-9].nii.gz")
    zstat_files = glob.glob(pattern)

    for zstat_file in sorted(zstat_files):
        load_anat(
            fmri_dir,
            os.path.basename(zstat_file),
            "vtkMRMLColorTableNodeFileColdToHotRainbow.txt",
            hide_zero=True,
        )

    _bake_ic_mix_table(fmri_dir)


# -----------------------------
# Resting-state fMRI timecourse viewer
# -----------------------------
#
# Activated at Slicer startup by the SWANe slicerrc bootstrap (see
# slicerrc_swane.py / SlicerCheckWorker), not during main_export() itself:
# the headless export has no slice view to react to, and this needs to be
# active in *any* interactive session, including scenes opened manually,
# outside SWANe.


def _get_ic_from_volume_name(name: str):
    """
    Extract the 1-based independent-component index from a zstat volume
    name such as "r-thresh_zstat01" or "zstat1".

    Parameters
    ----------
    name : str
        Volume node name.

    Returns
    -------
    int or None
        The IC index, or None if the name doesn't encode one.
    """
    match = re.search(r"(?:r-)?(?:thresh_)?zstat(\d+)", name, re.IGNORECASE)
    if match is None:
        return None
    ic = int(match.group(1))
    return ic if ic >= 1 else None


def _get_mix_table():
    """
    Find the table node baked by _bake_ic_mix_table(), if any.

    Returns
    -------
    vtkMRMLTableNode or None
    """
    for node in slicer.mrmlScene.GetNodesByClass("vtkMRMLTableNode"):
        if node.GetAttribute(IC_MIX_TABLE_ATTRIBUTE) == "1":
            return node
    return None


def _get_active_zstat(composite_node):
    """
    Find the IC zstat volume shown in a slice view, if any.

    Foreground takes priority over background, matching how the volume the
    user is currently looking at is layered.

    Parameters
    ----------
    composite_node : vtkMRMLSliceCompositeNode

    Returns
    -------
    (vtkMRMLScalarVolumeNode, int) or (None, None)
        The volume node and its IC index.
    """
    if composite_node is None:
        return None, None
    for get_volume_id in (
        composite_node.GetForegroundVolumeID,
        composite_node.GetBackgroundVolumeID,
    ):
        volume_id = get_volume_id()
        if not volume_id:
            continue
        node = slicer.mrmlScene.GetNodeByID(volume_id)
        ic = _get_ic_from_volume_name(node.GetName()) if node else None
        if ic is not None:
            return node, ic
    return None, None


def _slicer_plot_layouts():
    """
    Slicer's standard layout ids that display a plot chart.

    Returns
    -------
    set[int]
    """
    layout_node = slicer.vtkMRMLLayoutNode
    return {
        layout_node.SlicerLayoutConventionalPlotView,
        layout_node.SlicerLayoutFourUpPlotView,
        layout_node.SlicerLayoutFourUpPlotTableView,
        layout_node.SlicerLayoutOneUpPlotView,
        layout_node.SlicerLayoutThreeOverThreePlotView,
    }


def _swane_plot_layouts():
    """
    Ids of SWANe's two-plot layouts, one per standard Slicer plot layout.

    Recognised by id, whether or not registered in this session yet (e.g. a
    scene saved while one was shown and opened before anything registered it).

    Returns
    -------
    set[int]
    """
    return {SWANE_LAYOUT_ID_OFFSET + layout for layout in _slicer_plot_layouts()}


def _plot_layouts():
    """
    Layout ids that display a plot chart, SWANe's two-plot layouts included.

    Returns
    -------
    set[int]
    """
    return _slicer_plot_layouts() | _swane_plot_layouts()


# SWANe two-plot layout id = offset + id of the Slicer plot layout it splits.
SWANE_LAYOUT_ID_OFFSET = 5100
TOP_PLOT_TAG = "SwaneTimecourse"
BOTTOM_PLOT_TAG = "SwaneSpectrum"
# ids of the two-plot layouts registered in this Slicer session
_SWANE_LAYOUT_IDS = set()


def _get_ftmix_table():
    """
    Find the spectrum table node baked by _bake_ic_mix_table(), if any.

    Returns
    -------
    vtkMRMLTableNode or None
    """
    for node in slicer.mrmlScene.GetNodesByClass("vtkMRMLTableNode"):
        if node.GetAttribute(IC_FTMIX_TABLE_ATTRIBUTE) == "1":
            return node
    return None


def _get_tr(mix_table_node):
    """
    TR stored on the mix table by _bake_ic_mix_table().

    Returns
    -------
    float or None
        None for scenes saved before the TR was stored, or an invalid value.
    """
    value = mix_table_node.GetAttribute(IC_TR_ATTRIBUTE)
    try:
        tr = float(value)
    except (TypeError, ValueError):
        return None
    return tr if tr > 0 else None


def _register_split_layout(plot_layout_id: int):
    """
    Register (once per session) the SWANe layout that stacks two plot views
    in place of the main plot view of ``plot_layout_id``.

    Parameters
    ----------
    plot_layout_id : int
        A layout showing a plot view, as chosen by Slicer's Plots logic.

    Returns
    -------
    int or None
        The SWANe layout id, or None if that layout is not a standard Slicer
        plot layout (its SWANe id could clash with another extension's layout)
        or cannot be split.
    """
    if plot_layout_id not in _slicer_plot_layouts():
        return None
    swane_id = SWANE_LAYOUT_ID_OFFSET + plot_layout_id
    if swane_id in _SWANE_LAYOUT_IDS:
        return swane_id
    layout_node = slicer.app.layoutManager().layoutLogic().GetLayoutNode()
    description = split_plot_view(
        layout_node.GetLayoutDescription(plot_layout_id),
        TOP_PLOT_TAG,
        BOTTOM_PLOT_TAG,
    )
    if description is None:
        return None
    if layout_node.IsLayoutDescription(swane_id):
        layout_node.SetLayoutDescription(swane_id, description)
    else:
        layout_node.AddLayoutDescription(swane_id, description)
    _SWANE_LAYOUT_IDS.add(swane_id)
    return swane_id


class _Plot:
    """A table, series and chart node set showing one curve."""

    def __init__(self, table_name, series_name, chart_name, y_name):
        self.table_name = table_name
        self.series_name = series_name
        self.chart_name = chart_name
        self.y_name = y_name
        self.table_node = None
        self.series_node = None
        self.chart_node = None

    def nodes(self):
        return (self.table_node, self.series_node, self.chart_node)

    def forget(self):
        self.table_node = self.series_node = self.chart_node = None

    def ensure(self):
        scene = slicer.mrmlScene
        if all(node is not None and scene.IsNodePresent(node) for node in self.nodes()):
            return
        # First use, or a node left the scene (deleted by the user): rebuild
        # the whole table/series/chart set, dropping what is left of the old one.
        for node in self.nodes():
            if node is not None and scene.IsNodePresent(node):
                scene.RemoveNode(node)

        self.table_node = scene.AddNewNodeByClass("vtkMRMLTableNode", self.table_name)
        table = self.table_node.GetTable()
        x_array = vtk.vtkDoubleArray()
        x_array.SetName("X")
        y_array = vtk.vtkDoubleArray()
        y_array.SetName(self.y_name)
        table.AddColumn(x_array)
        table.AddColumn(y_array)

        self.series_node = scene.AddNewNodeByClass(
            "vtkMRMLPlotSeriesNode", self.series_name
        )
        self.series_node.SetAndObserveTableNodeID(self.table_node.GetID())
        self.series_node.SetXColumnName("X")
        self.series_node.SetYColumnName(self.y_name)
        # Scatter draws against the X column; Slicer's Line type ignores it
        # and plots against the row number. A solid line without markers
        # makes the scatter look like a line chart.
        self.series_node.SetPlotType(self.series_node.PlotTypeScatter)
        self.series_node.SetLineStyle(self.series_node.LineStyleSolid)
        self.series_node.SetMarkerStyle(self.series_node.MarkerStyleNone)

        self.chart_node = scene.AddNewNodeByClass(
            "vtkMRMLPlotChartNode", self.chart_name
        )
        self.chart_node.AddAndObservePlotSeriesNodeID(self.series_node.GetID())

    def fill(self, x_values, y_values, title, x_title, y_title):
        table = self.table_node.GetTable()
        table.SetNumberOfRows(len(y_values))
        x_array = table.GetColumnByName("X")
        y_array = table.GetColumnByName(self.y_name)
        for i, (x, y) in enumerate(zip(x_values, y_values)):
            x_array.SetValue(i, x)
            y_array.SetValue(i, y)
        table.Modified()
        self.table_node.Modified()
        self.chart_node.SetTitle(title)
        self.chart_node.SetXAxisTitle(x_title)
        self.chart_node.SetYAxisTitle(y_title)


class TimecourseViewer:
    """
    Keeps the timecourse chart, and the power spectrum chart below it, in
    sync with whichever IC zstat map is currently shown in the
    foreground/background of any slice view.

    The two charts share the space Slicer gives a single chart: the plot
    layout Slicer picks is copied into a SWANe layout whose plot view is
    split in two (see split_plot_view). Scenes without a spectrum or TR (saved
    before SWANe stored them) get the timecourse chart alone, by volume.
    """

    CHART_NAME = "Timecourse_Chart"
    SERIES_NAME = "Timecourse_Series"
    TABLE_NAME = "Timecourse_Plot"
    SPECTRUM_CHART_NAME = "Spectrum_Chart"
    SPECTRUM_SERIES_NAME = "Spectrum_Series"
    SPECTRUM_TABLE_NAME = "Spectrum_Plot"

    def __init__(self):
        self._last_ic = None
        self._previous_layout = None
        self._timecourse = _Plot(
            self.TABLE_NAME, self.SERIES_NAME, self.CHART_NAME, "Timecourse"
        )
        self._spectrum = _Plot(
            self.SPECTRUM_TABLE_NAME,
            self.SPECTRUM_SERIES_NAME,
            self.SPECTRUM_CHART_NAME,
            "Power",
        )
        self._observed_composite_nodes = []

    # kept as attributes for the tests and for code inspecting the viewer
    @property
    def _plot_table_node(self):
        return self._timecourse.table_node

    @property
    def _chart_node(self):
        return self._timecourse.chart_node

    def _on_scene_closed(self, caller, event):
        # Everything cached here belongs to the scene that was just closed:
        # its plot nodes are gone, and neither the last plotted IC nor the
        # remembered layout applies to the next scene.
        self._last_ic = None
        self._previous_layout = None
        self._timecourse.forget()
        self._spectrum.forget()

    def _show(self, ic: int, volume_name: str) -> bool:
        """
        Plot the timecourse of ``ic`` and, when the scene has them, its power
        spectrum below it.

        Returns
        -------
        bool
            True if the chart was shown, False if nothing could be plotted
            (plots module or mix table not available yet, IC not in table).
        """
        plots_module = getattr(slicer.modules, "plots", None)
        if plots_module is None:
            return False

        mix_table_node = _get_mix_table()
        if mix_table_node is None:
            return False
        column = mix_table_node.GetTable().GetColumnByName(f"IC{ic}")
        if column is None:
            print(f"SLICERLOADER: No timecourse for IC{ic} in mix table")
            return False

        tr = _get_tr(mix_table_node)
        timecourse = [column.GetValue(i) for i in range(column.GetNumberOfTuples())]
        self._timecourse.ensure()
        if tr is None:
            x_values = [i + 1 for i in range(len(timecourse))]
            x_title = "Volume"
        else:
            x_values = [i * tr for i in range(len(timecourse))]
            x_title = "Time (s)"
        self._timecourse.fill(
            x_values, timecourse, f"IC {ic} - Time course", x_title, "Amplitude"
        )

        spectrum = None
        ftmix_table_node = _get_ftmix_table()
        if tr is not None and ftmix_table_node is not None:
            spectrum_column = ftmix_table_node.GetTable().GetColumnByName(f"IC{ic}")
            if spectrum_column is not None:
                spectrum = [
                    spectrum_column.GetValue(i)
                    for i in range(spectrum_column.GetNumberOfTuples())
                ]
        if spectrum:
            self._spectrum.ensure()
            self._spectrum.fill(
                ftmix_frequencies(len(spectrum), tr),
                spectrum,
                f"IC {ic} - Power spectrum",
                "Frequency (Hz)",
                "Power",
            )

        self._display(two_plots=bool(spectrum))
        return True

    def _display(self, two_plots: bool):
        """
        Show the chart(s) in the layout: the two stacked plot views of a SWANe
        layout, or Slicer's own plot view for the timecourse alone.
        """
        self._place_charts(two_plots)
        self._fit_plot_views()

    @staticmethod
    def _fit_plot_views():
        """
        Rescale the axes of every plot view to the curves it now shows: Slicer
        keeps the range of the first data a chart displayed, so a larger IC
        would run off the chart.
        """
        layout_manager = slicer.app.layoutManager()
        if layout_manager is None:
            return

        def fit():
            for index in range(layout_manager.plotViewCount):
                layout_manager.plotWidget(index).plotView().fitToContent()

        # after the views have taken in the new data and layout
        fit()
        qt.QTimer.singleShot(0, fit)

    def _place_charts(self, two_plots: bool):
        layout_manager = slicer.app.layoutManager()
        if layout_manager is None:
            return
        if (
            self._previous_layout is None
            and layout_manager.layout not in _plot_layouts()
        ):
            # remember the layout the user had, to restore it in _hide().
            # A layout already showing a plot (e.g. a scene saved while the
            # chart was open) is not a valid restore target.
            self._previous_layout = layout_manager.layout

        plots_logic = slicer.modules.plots.logic()
        in_swane_layout = layout_manager.layout in _swane_plot_layouts()
        if in_swane_layout and not two_plots:
            # results without a spectrum: back to Slicer's own plot layout,
            # rather than a two-plot layout with an empty bottom view
            layout_manager.setLayout(layout_manager.layout - SWANE_LAYOUT_ID_OFFSET)
            in_swane_layout = False
        if in_swane_layout:
            if layout_manager.layout not in _SWANE_LAYOUT_IDS:
                # layout restored from a scene before this session registered
                # it: register it and apply it again
                swane_id = _register_split_layout(
                    layout_manager.layout - SWANE_LAYOUT_ID_OFFSET
                )
                if swane_id is not None:
                    layout_manager.setLayout(swane_id)
        else:
            # Slicer picks the plot layout that best fits the current one
            plots_logic.ShowChartInLayout(self._timecourse.chart_node)
            if not two_plots:
                return
            swane_id = _register_split_layout(layout_manager.layout)
            if swane_id is None:
                return
            layout_manager.setLayout(swane_id)

        for tag, chart in (
            (TOP_PLOT_TAG, self._timecourse.chart_node),
            (BOTTOM_PLOT_TAG, self._spectrum.chart_node),
        ):
            view_node = slicer.mrmlScene.GetSingletonNode(tag, "vtkMRMLPlotViewNode")
            if view_node is not None:
                view_node.SetPlotChartNodeID(chart.GetID())

    def _hide(self):
        """
        Close the plot view by restoring the layout that was active before
        the first timecourse was shown.
        """
        layout_manager = slicer.app.layoutManager()
        if layout_manager is not None:
            if self._previous_layout is not None:
                layout_manager.setLayout(self._previous_layout)
            elif layout_manager.layout in _plot_layouts():
                # no usable layout remembered: leave the plot layout anyway
                layout_manager.setLayout(
                    slicer.vtkMRMLLayoutNode.SlicerLayoutConventionalView
                )
        self._previous_layout = None

    def _find_zstat_in_other_views(self, exclude_composite_node):
        for node in slicer.util.getNodesByClass("vtkMRMLSliceCompositeNode"):
            if node is exclude_composite_node:
                continue
            volume, ic = _get_active_zstat(node)
            if ic is not None:
                return volume, ic
        return None, None

    def _on_composite_modified(self, caller, event):
        volume, ic = _get_active_zstat(caller)
        if ic is None:
            volume, ic = self._find_zstat_in_other_views(caller)

        if ic is None:
            if self._last_ic is not None:
                self._last_ic = None
                self._hide()
            return

        if ic == self._last_ic:
            return
        # Remember the IC only once it was actually plotted: while a scene
        # is still loading the mix table may not exist yet, and caching the
        # IC then would turn every later selection of it (the only choice
        # when there is a single IC) into a no-op.
        if self._show(ic, volume.GetName()):
            self._last_ic = ic

    def _observe_composite_node(self, node):
        tag = node.AddObserver(
            vtk.vtkCommand.ModifiedEvent, self._on_composite_modified
        )
        self._observed_composite_nodes.append((node, tag))

    def install(self):
        """
        Start observing every existing (and future) slice view so the
        timecourse plot follows whatever IC map the user looks at.
        """
        # Register the two-plot layouts up front, so a scene saved while one
        # of them was shown finds its layout when it is opened again.
        try:
            if slicer.app.layoutManager() is not None:
                for plot_layout_id in sorted(_slicer_plot_layouts()):
                    _register_split_layout(plot_layout_id)
        except Exception as e:
            print(f"SLICERLOADER: Could not register the IC plot layouts: {e}")

        for node in slicer.util.getNodesByClass("vtkMRMLSliceCompositeNode"):
            self._observe_composite_node(node)

        @vtk.calldata_type(vtk.VTK_OBJECT)
        def _on_node_added(caller, event, calldata):
            if calldata is not None and calldata.IsA("vtkMRMLSliceCompositeNode"):
                self._observe_composite_node(calldata)

        slicer.mrmlScene.AddObserver(slicer.vtkMRMLScene.NodeAddedEvent, _on_node_added)
        slicer.mrmlScene.AddObserver(
            slicer.vtkMRMLScene.EndCloseEvent, self._on_scene_closed
        )
        # keep the callback (and its closure over self) alive for the
        # session, since AddObserver doesn't hold a Python reference
        self._on_node_added = _on_node_added


def install_timecourse_viewer():
    """
    Activate the automatic timecourse plot for this Slicer session.

    Registers observers on the slice views (existing and future), so that
    whenever a IC zstat map is shown the matching timecourse plot
    appears. When the current scene has no baked-in mix table (e.g.
    a non-SWANe scene, or a subject without resting-state analysis) the
    observers simply never find data to plot, so this stays harmless.

    Meant to be called once per session, typically from the SWANe slicerrc
    bootstrap so it also covers scenes opened manually, outside SWANe.
    Idempotent: a second call is a no-op.

    Returns
    -------
    None
    """
    if getattr(slicer, "swaneTimecourseViewer", None) is not None:
        return
    viewer = TimecourseViewer()
    viewer.install()
    # keep a reference alive for the lifetime of the Slicer session
    slicer.swaneTimecourseViewer = viewer


def create_grayscale_model(
    orig_node,
    model_name: str,
    threshold: float,
    scene_dir: str,
    file_name: str,
    model_color: list = None,
):
    """
    Create a 3D surface model from a grayscale volume using a threshold.

    Parameters
    ----------
    orig_node : vtkMRMLScalarVolumeNode
        The source volume node.
    model_name : str
        Name of the 3D model node.
    threshold : float
        Intensity threshold for surface extraction.
    scene_dir : str
        Directory where the 3D model will be saved.
    file_name : str
        Name of the output file (usually ends with .vtk).
    model_color : list, optional
        RGB color for the model (values between 0 and 1). Default is None (uses Slicer default).

    Returns
    -------
    None
    """
    if orig_node is None:
        print(f"SLICERLOADER: Source node for model '{model_name}' is None, skipping.")
        return

    print(f"SLICERLOADER: Creating 3D model '{model_name}' with threshold {threshold}")
    new_model = slicer.vtkMRMLModelNode()
    new_model.SetName(model_name)
    slicer.mrmlScene.AddNode(new_model)

    # Run the grayscale model maker CLI
    parameters = {
        "InputVolume": orig_node.GetID(),
        "Threshold": threshold,
        "OutputGeometry": new_model.GetID(),
    }
    gray_maker = slicer.modules.grayscalemodelmaker
    slicer.cli.runSync(gray_maker, None, parameters)

    # Configure display properties
    new_model.CreateDefaultDisplayNodes()
    if model_color is not None:
        display_node = new_model.GetDisplayNode()
        display_node.SetScalarVisibility(False)
        display_node.SetColor(model_color)
        display_node.SetOpacity(1.0)

    # Save the model to file
    storage_node = new_model.CreateDefaultStorageNode()
    storage_node.SetFileName(os.path.join(scene_dir, file_name))
    storage_node.WriteData(new_model)


# -----------------------------
# Vein Loader Functions
# -----------------------------


def load_vein(
    scene_dir: str, vein_threshold_mr: float = 97.5, vein_threshold_ct: float = 97.5
):
    """
    Load veins and create 3D models using thresholding.

    Parameters
    ----------
    scene_dir : str
        Directory containing vein volumes.
    vein_threshold_mr : float
        Threshold for creating 3D vein models from MR.
    vein_threshold_ct : float
        Threshold for creating 3D vein models fropm CT.

    Returns
    -------
    None
    """
    veins = {
        "mra": {
            "file_name": "r-veins_mra_inskull",
            "threshold": vein_threshold_mr,
            "color": [0, 0, 1],
        },
        "ct": {
            "file_name": "r-ct_angiography_inskull",
            "threshold": vein_threshold_ct,
            "color": [0, 0, 1],
        },
    }

    for vein in veins.values():
        vein_node = load_anat(scene_dir, vein["file_name"])
        if vein_node is None:
            continue

        print(f"SLICERLOADER: Creating 3D model for {vein['file_name']}")
        # Attempt to compute threshold using FSL stats if available
        try:
            command = f"fslstats {os.path.join(scene_dir, vein['file_name'] + '.nii.gz')} -P {vein['threshold']}"
            output = subprocess.run(
                command, shell=True, stdout=subprocess.PIPE
            ).stdout.decode("utf-8")
            thr = float(output)
        except Exception:
            thr = 6  # fallback threshold

        create_grayscale_model(
            vein_node,
            "Veins",
            thr,
            scene_dir,
            vein["file_name"] + ".vtk",
            vein["color"],
        )


# -----------------------------
# FreeSurfer Loader Functions
# -----------------------------


def _make_labelmap_zero_transparent(node):
    """
    Make labelmap background value 0 fully transparent,
    while keeping all non-zero labels visible.
    """
    if node is None:
        return

    display_node = node.GetDisplayNode()
    if display_node is None:
        node.CreateDefaultDisplayNodes()
        display_node = node.GetDisplayNode()

    color_node = display_node.GetColorNode()
    if color_node is None:
        return

    # For labelmaps, value 0 is the background.
    # Set its opacity to zero in the existing color table.
    if color_node.IsA("vtkMRMLColorTableNode"):
        zero_index = 0

        if color_node.GetNumberOfColors() > zero_index:
            color_node.SetOpacity(zero_index, 0.0)
            color_node.Modified()
            display_node.Modified()


def load_freesurfer_segmentation_file(seg_file: str):
    """
    Load a FreeSurfer segmentation file into Slicer.
    """

    if not os.path.exists(seg_file):
        print(f"SLICERLOADER: Segmentation file not found: {seg_file}")
        return

    try:
        if "linux" in sys.platform:
            node = slicer.util.loadVolume(
                seg_file,
                {
                    "labelmap": True,
                    "colorNodeID": "vtkMRMLColorTableNodeFile",
                },
            )

            if node is not None:
                _make_labelmap_zero_transparent(node)

        else:
            node = slicer.util.getModuleLogic(
                "FreeSurferImporter"
            ).LoadFreeSurferSegmentation(seg_file)

        print(
            f"SLICERLOADER: Loaded FreeSurfer segmentation: "
            f"{os.path.basename(seg_file)}"
        )

    except Exception as e:
        print(f"SLICERLOADER: Failed to load segmentation " f"{seg_file}: {e}")


def load_freesurfer(scene_dir: str, ref_node):
    """
    Load FreeSurfer segmentations, surfaces, and overlays.

    Parameters
    ----------
    scene_dir : str
        Directory containing FreeSurfer output.
    ref_node : vtkMRMLScalarVolumeNode
        Reference volume for surface registration.

    Returns
    -------
    None
    """
    # Load segmentations
    seg_files = [
        "r-aparc_aseg.mgz",
        "segmentHA/r-lh_hippoAmygLabels.mgz",
        "segmentHA/r-rh_hippoAmygLabels.mgz",
    ]
    for seg_file in seg_files:
        seg_path = os.path.join(scene_dir, seg_file)
        load_freesurfer_segmentation_file(seg_path)

    # Load surfaces
    lh_pial = load_freesurfer_surf(scene_dir, "lh.pial", ref_node)
    rh_pial = load_freesurfer_surf(scene_dir, "rh.pial", ref_node)
    for surf in ["lh.white", "rh.white"]:
        load_freesurfer_surf(scene_dir, surf, ref_node)

    # Load overlays
    overlays = [
        "pet_surf",
        "pet_ai_surf",
        "pet_zscore_surf",
        "asl_surf",
        "asl_ai_surf",
        "asl_zscore_surf",
    ]
    for overlay in overlays:
        load_freesurfer_overlay(scene_dir, overlay + "_lh.mgz", lh_pial)
        load_freesurfer_overlay(scene_dir, overlay + "_rh.mgz", rh_pial)


# -----------------------------
# Scene Viewer / Display
# -----------------------------


def show_node(node):
    """
    Set the provided node as background in all slice views (Red, Yellow, Green).

    Parameters
    ----------
    node : vtkMRMLScalarVolumeNode
        Node to show in slice views.

    Returns
    -------
    None
    """
    orientations = {"Red": "Sagittal", "Yellow": "Coronal", "Green": "Axial"}

    for name, orientation in orientations.items():
        slice_node = slicer.mrmlScene.GetFirstNodeByName(name)
        if not slice_node:
            slice_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSliceNode", name)
            slice_node.SetSingletonTag(name)
            slice_node.SetOrientation(orientation)

        comp_node = slicer.mrmlScene.GetFirstNodeByName(f"{name} Composite")
        if not comp_node:
            comp_node = slicer.mrmlScene.AddNewNodeByClass(
                "vtkMRMLSliceCompositeNode", f"{name} Composite"
            )
            comp_node.SetSingletonTag(name)

        comp_node.SetBackgroundVolumeID(node.GetID())


# Tract colours (RGB in [0, 1]), shared by the XTRACT maps and the dipy bundles
# so both engines show a tract in the same colour. Every tract of the TRACTS
# preference list needs an entry here (a regression test checks it).
TRACT_COLORS = {
    "cst": [0, 0, 1],
    "or": [0, 1, 0],
    "af": [1, 0, 1],
    "fx": [0, 1, 1],
    "ar": [1, 0.5, 0],
    "atr": [1, 0, 0],
    "cbd": [1, 1, 0],
    "cbp": [0.6, 0.4, 0.2],
    "cbt": [1, 0.75, 0.8],
    "fa": [0.5, 0, 0.5],
    "ifo": [0.5, 0.5, 0],
    "ilf": [0, 0.5, 0.5],
    "mdlf": [0.75, 0.6, 1],
    "str": [0.5, 0, 0],
    "uf": [1, 0.85, 0.6],
    "vof": [0.5, 0.5, 0.5],
}
# Cycled, in sorted name order, for tracts missing from TRACT_COLORS.
FALLBACK_TRACT_COLORS = [
    [0.9, 0.6, 0.1],
    [0.3, 0.7, 0.9],
    [0.8, 0.3, 0.5],
    [0.6, 0.8, 0.2],
]
# Threshold used only when a tract's waytotal file is missing or unreadable.
TRACT_FALLBACK_THRESHOLDS = {"af": 1500}
DEFAULT_TRACT_FALLBACK_THRESHOLD = 500

XTRACT_MAP_PATTERN = re.compile(r"^r-(.+)_(lh|rh)\.nii\.gz$")


def discover_xtract_tracts(dti_dir: str, side: str) -> list:
    """
    List the tracts that have an XTRACT probability map for one hemisphere.

    Parameters
    ----------
    dti_dir : str
        Directory containing DTI tractography outputs.
    side : str
        Hemisphere side identifier ('lh' or 'rh').

    Returns
    -------
    list of str
        Sorted tract names ``<tract>`` for which ``r-<tract>_<side>.nii.gz``
        exists. Sorted so the result does not depend on the filesystem listing
        order. Empty if the directory does not exist.
    """
    if not os.path.isdir(dti_dir):
        return []
    names = []
    for file_name in os.listdir(dti_dir):
        match = XTRACT_MAP_PATTERN.match(file_name)
        if match and match.group(2) == side:
            names.append(match.group(1))
    return sorted(names)


def build_tract_dicts(names) -> dict:
    """
    Build the tract descriptions used by :func:`tract_model` and
    :func:`tract_bundle`.

    Parameters
    ----------
    names : iterable of str
        Tract names.

    Returns
    -------
    dict
        ``{name: {"name": name, "thr": fallback threshold, "color": RGB}}``.
        Colours come from ``TRACT_COLORS``; names missing from it get
        ``FALLBACK_TRACT_COLORS`` in turn, in sorted name order, so the result
        does not depend on the order of ``names``.
    """
    tracts = {}
    fallback_index = 0
    for name in sorted(set(names)):
        if name in TRACT_COLORS:
            color = TRACT_COLORS[name]
        else:
            color = FALLBACK_TRACT_COLORS[fallback_index % len(FALLBACK_TRACT_COLORS)]
            fallback_index += 1
        tracts[name] = {
            "name": name,
            "thr": TRACT_FALLBACK_THRESHOLDS.get(
                name, DEFAULT_TRACT_FALLBACK_THRESHOLD
            ),
            "color": color,
        }
    return tracts


def tract_model(
    segmentation_node,
    dti_dir: str,
    tract: dict,
    side: str,
    dti_threshold: float = 0.0035,
):
    """
    Create a single DTI tract segment using a probabilistic tractography map.

    This implementation uses the Segment Editor "Threshold" effect via a temporary
    qMRMLSegmentEditorWidget. Although not multi-threaded, this approach is robust
    and compatible with all Slicer versions where CLI-based solutions may fail.

    Workflow:
    ----------
    1. Load the tract probability map (NIfTI)
    2. Compute an adaptive threshold using the corresponding 'waytotal' file, if available
    3. Create a temporary Segment Editor environment
    4. Apply thresholding to generate a new segment
    5. Perform strict and ordered cleanup to avoid Qt lifecycle errors

    Parameters
    ----------
    segmentation_node : vtkMRMLSegmentationNode
        Segmentation node where the tract segment will be added.

    dti_dir : str
        Directory containing DTI tractography outputs.

    tract : dict
        Dictionary describing the tract with the following keys:
            - 'name' (str): tract name (e.g. 'cst', 'af')
            - 'thr' (float): fallback threshold value
            - 'color' (list): RGB color in range [0–1]

    side : str
        Hemisphere side identifier:
            - 'lh' for left hemisphere
            - 'rh' for right hemisphere

    dti_threshold : float, optional
        Multiplicative factor applied to the 'waytotal' value to compute
        the final threshold. Default is 0.0035.

    Notes
    -----
    - This method is NOT multi-threaded.
    - It blocks the Python main thread during execution.
    - The cleanup order is critical to prevent Qt-related crashes.
    - Recommended only when CLI-based thresholding is unreliable.
    """

    # ------------------------------------------------------------------
    # Locate tract probability map
    # ------------------------------------------------------------------
    tract_file = os.path.join(dti_dir, f"r-{tract['name']}_{side}.nii.gz")
    if not os.path.exists(tract_file):
        print(f"SLICERLOADER: Tract file not found: {tract_file}")
        return

    # ------------------------------------------------------------------
    # Read waytotal file (if present) to compute adaptive threshold
    # ------------------------------------------------------------------
    waytotal_file = os.path.join(dti_dir, f"r-{tract['name']}_{side}_waytotal")
    waytotal = None

    if os.path.exists(waytotal_file):
        try:
            with open(waytotal_file, "r") as f:
                waytotal = int(f.readline().strip())
        except Exception:
            waytotal = None

    # Compute threshold value
    if waytotal and waytotal > 0:
        threshold = waytotal * dti_threshold
    else:
        threshold = float(tract["thr"])

    print(
        f"SLICERLOADER: Creating tract '{tract['name']}' "
        f"({side.upper()}), threshold={threshold:.2f}"
    )

    # ------------------------------------------------------------------
    # Load tract volume and set segmentation geometry
    # ------------------------------------------------------------------
    try:
        tract_node = slicer.util.loadVolume(tract_file)
    except Exception as e:
        print(f"SLICERLOADER: Failed to load tract {tract_file}: {e}")
        return
    segmentation_node.SetReferenceImageGeometryParameterFromVolumeNode(tract_node)

    # ------------------------------------------------------------------
    # Create TEMPORARY Segment Editor environment
    # ------------------------------------------------------------------
    segment_editor_widget = slicer.qMRMLSegmentEditorWidget()
    segment_editor_widget.setMRMLScene(slicer.mrmlScene)

    segment_editor_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentEditorNode")

    segment_editor_widget.setMRMLSegmentEditorNode(segment_editor_node)
    segment_editor_widget.setSegmentationNode(segmentation_node)
    segment_editor_widget.setSourceVolumeNode(tract_node)

    # ------------------------------------------------------------------
    # Create new empty segment for this tract
    # ------------------------------------------------------------------
    segment_id = segmentation_node.GetSegmentation().AddEmptySegment(
        tract["name"], tract["name"], tract["color"]
    )
    segment_editor_node.SetSelectedSegmentID(segment_id)

    # ------------------------------------------------------------------
    # Apply Threshold effect
    # ------------------------------------------------------------------
    segment_editor_widget.setActiveEffectByName("Threshold")
    effect = segment_editor_widget.activeEffect()
    effect.setParameter("MinimumThreshold", threshold)
    effect.self().onApply()

    # ==================================================================
    # CRITICAL CLEANUP SECTION
    # The order of operations below is REQUIRED to avoid Qt lifecycle
    # errors such as:
    # "Trying to call 'parameterSetNode' on a destroyed object"
    # ==================================================================

    # 1. Disable active effect FIRST
    segment_editor_widget.setActiveEffect(None)

    # 2. Disconnect MRML nodes from the widget
    segment_editor_widget.setSegmentationNode(None)
    segment_editor_widget.setSourceVolumeNode(None)

    # 3. Remove the Segment Editor MRML node
    slicer.mrmlScene.RemoveNode(segment_editor_node)

    # 4. Safely schedule widget deletion
    segment_editor_widget.deleteLater()

    # 5. Remove temporary tract volume
    slicer.mrmlScene.RemoveNode(tract_node)


def _is_low_confidence(flag_file: str) -> bool:
    """
    Whether a dipy bundle's ``.conf.json`` sidecar flags it as low-confidence.

    The recovery node always writes the sidecar, so its ``low_confidence``
    field, not its existence, is the flag. No sidecar means nothing to flag; an
    unreadable one is treated as flagged, to be safe.
    """
    if not os.path.exists(flag_file):
        return False
    try:
        with open(flag_file) as file:
            return bool(json.load(file)["low_confidence"])
    except Exception:
        return True


def tract_bundle(dti_dir: str, tract: dict, side: str = None):
    """
    Load a single dipy fiber bundle as a 3D model.

    The dipy tractography engine writes each recognized bundle as VTK PolyData
    (``r-<tract>_<side>.vtp`` or ``r-<tract>.vtp`` for bilateral), a format
    3D Slicer reads natively as a model, already resampled in the reference space
    — so the file is loaded as-is, with no transform and no thresholding. This is
    the counterpart of :func:`tract_model`, which handles the FSL probabilistic maps.

    Parameters
    ----------
    dti_dir : str
        Directory containing DTI tractography outputs.

    tract : dict
        Dictionary describing the tract with the following keys:
            - 'name' (str): tract name (e.g. 'cst', 'af')
            - 'color' (list): RGB color in range [0-1]

    side : str, optional
        Hemisphere side identifier ('lh' or 'rh'). If None, loads a bilateral bundle.

    Returns
    -------
    None
    """
    if side:
        bundle_file = os.path.join(dti_dir, f"r-{tract['name']}_{side}.vtp")
        flag_file = os.path.join(dti_dir, f"r-{tract['name']}_{side}.conf.json")
        name_suffix = f"_{side}"
        side_print = f" ({side.upper()})"
    else:
        bundle_file = os.path.join(dti_dir, f"r-{tract['name']}.vtp")
        flag_file = os.path.join(dti_dir, f"r-{tract['name']}.conf.json")
        name_suffix = ""
        side_print = " (BILATERAL)"

    if not os.path.exists(bundle_file):
        print(f"SLICERLOADER: Bundle file not found: {bundle_file}")
        return

    low_conf = _is_low_confidence(flag_file)
    if low_conf:
        side_print += " [LOW CONFIDENCE]"
        name_suffix += " (LOW CONFIDENCE)"

    print(f"SLICERLOADER: Loading tract bundle '{tract['name']}'{side_print}")

    try:
        model_node = slicer.util.loadModel(bundle_file)
    except Exception as e:
        print(f"SLICERLOADER: Failed to load tract bundle {bundle_file}: {e}")
        return
    model_node.SetName(f"{tract['name']}{name_suffix}")
    model_node.CreateDefaultDisplayNodes()

    display_node = model_node.GetDisplayNode()
    display_node.SetColor(*tract["color"])
    if low_conf:
        display_node.SetOpacity(0.4)
    # Show the bundle cross-section in the slice views too, like the
    # segmentations built from the FSL maps.
    display_node.SetVisibility2D(True)


# The dipy bundles loaded in the scene, in load order (unchanged set).
DIPY_SLICER_TRACTS = ("cst", "af", "or", "fx")


def main_tract(dti_dir: str, scene_dir: str, dti_threshold: float = 0.0035):
    """
    Create DTI tractography segmentations and export them as 3D models.

    Two result formats are handled:
    - ``r-<tract>_<side>.nii.gz`` (FSL XTRACT): every map found in ``dti_dir``
      is loaded as a probability map and thresholded into a segment of a
      per-hemisphere segmentation node, which is then saved to disk. Tracts are
      added in sorted name order, coloured from ``TRACT_COLORS``.
    - ``r-<tract>_<side>.vtp`` / ``r-<tract>.vtp`` (dipy): the bundles of
      ``DIPY_SLICER_TRACTS`` are loaded as fiber bundle models, in the
      reference space, with no thresholding.

    When a tract has both (e.g. results left by an engine switch on a resumed
    run), the newer file wins, the XTRACT map on a tie. Per side; the bilateral
    dipy bundle wins only if it is newer than the tract's XTRACT maps on both
    sides, and then replaces both. A hemisphere left with no XTRACT map gets no
    segmentation node and no file.

    Parameters
    ----------
    dti_dir : str
        Directory containing DTI tract files.
    scene_dir : str
        Directory where output segmentations will be saved.
    dti_threshold : float, optional
        Multiplicative threshold factor for tract probability maps.
        Default is 0.0035.

    Returns
    -------
    None
    """
    if not os.path.isdir(dti_dir):
        print(f"SLICERLOADER: DTI directory not found: {dti_dir}")
        return

    sides = ["rh", "lh"]
    xtract_names = {side: discover_xtract_tracts(dti_dir, side) for side in sides}
    # Colours are assigned over both sides together, so a tract computed on one
    # side only keeps the colour it would have with both.
    xtract_tracts = build_tract_dicts(xtract_names["lh"] + xtract_names["rh"])
    dipy_tracts = build_tract_dicts(DIPY_SLICER_TRACTS)

    print("SLICERLOADER: Creating DTI tract 3D models (this may take a few minutes)")

    def xtract_mtime(name, side):
        return os.path.getmtime(os.path.join(dti_dir, f"r-{name}_{side}.nii.gz"))

    # Handle dipy bilateral tracts (e.g. fornix) once, independent of hemisphere.
    # It loses to the XTRACT maps of the same tract if any of them is at least
    # as recent; otherwise it replaces them on both sides.
    bilateral_dipy_tracts = set()
    for name in DIPY_SLICER_TRACTS:
        bundle_file = os.path.join(dti_dir, f"r-{name}.vtp")
        if not os.path.exists(bundle_file):
            continue
        map_mtimes = [xtract_mtime(name, s) for s in sides if name in xtract_names[s]]
        if map_mtimes and max(map_mtimes) >= os.path.getmtime(bundle_file):
            continue
        tract_bundle(dti_dir=dti_dir, tract=dipy_tracts[name], side=None)
        bilateral_dipy_tracts.add(name)
        for s in sides:
            if name in xtract_names[s]:
                xtract_names[s].remove(name)

    for side in sides:
        for name in DIPY_SLICER_TRACTS:
            if name in bilateral_dipy_tracts:
                continue
            bundle_file = os.path.join(dti_dir, f"r-{name}_{side}.vtp")
            if not os.path.exists(bundle_file):
                continue
            # A tract with both results (e.g. left by an engine switch on a
            # resumed run): the newer file wins, XTRACT on a tie.
            if name in xtract_names[side]:
                if xtract_mtime(name, side) >= os.path.getmtime(bundle_file):
                    continue
                xtract_names[side].remove(name)
            tract_bundle(dti_dir=dti_dir, tract=dipy_tracts[name], side=side)

        # No XTRACT map on this hemisphere: nothing to threshold.
        if not xtract_names[side]:
            continue

        # Create a segmentation node for the current hemisphere
        segmentation_node = slicer.mrmlScene.AddNewNodeByClass(
            "vtkMRMLSegmentationNode", f"tracts_{side}"
        )
        segmentation_node.CreateDefaultDisplayNodes()

        for name in xtract_names[side]:
            tract_model(
                segmentation_node=segmentation_node,
                dti_dir=dti_dir,
                tract=xtract_tracts[name],
                side=side,
                dti_threshold=dti_threshold,
            )

        # Generate 3D surface representation
        segmentation_node.CreateClosedSurfaceRepresentation()

        # Save segmentation to disk
        storage_node = segmentation_node.CreateDefaultStorageNode()
        output_file = os.path.join(scene_dir, f"tracts_{side}.seg.nrrd")
        storage_node.SetFileName(output_file)
        storage_node.WriteData(segmentation_node)

        print(f"SLICERLOADER: Saved tract segmentation: {output_file}")


def load_seeg(scene_dir: str, threshold: float = 900):
    """
    Creates the 3d model of a tract.

    Parameters
    ----------
    scene_dir : str
        The result directory.
    threshold : float
        The threshold for the model

    Returns
    -------
    None.

    """

    seeg_volume_name = "r-seeg_electrodes"
    seeg_node = load_anat(scene_dir, seeg_volume_name)
    if seeg_node is None:
        return

    steel_blue = [70 / 255.0, 130 / 255.0, 180 / 255.0]
    create_grayscale_model(
        seeg_node,
        "sEEG electrodes",
        threshold,
        scene_dir,
        "seeg_electrodes.vtk",
        steel_blue,
    )


# -----------------------------
# Main Execution
# -----------------------------
def main_export():
    """
    Main script execution for importing data into Slicer.
    """
    args = parse_arguments()

    slicer.mrmlScene.Clear(0)
    results_folder = os.getcwd()

    if not os.path.isdir(results_folder):
        print("SLICERLOADER: Results folder not found")
        return

    ref_node = load_anat(results_folder, "ref")
    if ref_node is None:
        print("SLICERLOADER: Reference volume not found")
        return

    # Load base anatomical volumes
    base_volumes = [
        "ref_brain",
        "r-flair_brain",
        "r-flair",
        "r-mdc_brain",
        "r-mdc",
        "r-FA",
        "r-flair2d_transverse_brain",
        "r-flair2d_coronal_brain",
        "r-flair2d_sagittal_brain",
        "r-t2_cor_brain",
        "r-t2_cor",
        "r-ct_noncontrast",
        "r-binary_flair",
        "r-junction_z",
        "r-extension_z",
        "r-melodic_IC",  # kept for results produced before the ic_mix rename
    ]
    for vol in base_volumes:
        load_anat(results_folder, vol)

    # Load colored volumes
    color_volumes = [
        ("r-asl_ai", "vtkMRMLColorTableNodeFileDivergingBlueRed.txt", False, True),
        ("r-pet_ai", "vtkMRMLColorTableNodeFileDivergingBlueRed.txt", False, True),
        ("r-pet", "vtkMRMLColorTableNodeFileColdToHotRainbow.txt", True, False),
        ("r-pet_zscore", "vtkMRMLColorTableNodeFileColdToHotRainbow.txt", False, False),
        ("r-asl", "vtkMRMLColorTableNodeFileColdToHotRainbow.txt", True, False),
        ("r-asl_zscore", "vtkMRMLColorTableNodeFileColdToHotRainbow.txt", False, False),
    ]
    for vol_name, color_node, hide_zero, symmetric_window in color_volumes:
        load_anat(
            results_folder,
            vol_name,
            color_node_id=color_node,
            hide_zero=hide_zero,
            symmetric_window=symmetric_window,
        )

    # Example: load lesions, fMRI, veins, FreeSurfer
    # lesion_segment(results_folder)
    load_fmri_task(results_folder)
    load_fmri_resting_state(results_folder)
    load_vein(
        results_folder,
        vein_threshold_mr=args.vein_threshold_mr,
        vein_threshold_ct=args.vein_threshold_ct,
    )
    load_freesurfer(results_folder, ref_node)
    dtiDir = os.path.join(results_folder, "dti")
    if os.path.isdir(dtiDir):
        main_tract(dtiDir, results_folder, dti_threshold=args.dti_threshold)
    load_seeg(results_folder)
    show_node(ref_node)

    if args.no_save:
        print("SLICERLOADER: Scene built (not saved: --no-save)")
        return
    print("SLICERLOADER: Saving Slicer scene")
    slicer.util.saveScene(os.path.join(results_folder, "scene.mrb"))


if __name__ == "__main__":
    # Guarded so this file can also be imported (e.g. by slicerrc_swane.py, at
    # Slicer startup) to reuse install_timecourse_viewer() without
    # re-running the whole batch export.
    os.environ["QT_LOGGING_RULES"] = "*.warning=false"
    try:
        main_export()
    except Exception:
        import traceback

        traceback.print_exc()
        import slicer

        slicer.util.exit(status=1)

    # In --no-save (inspection) mode, leave Slicer open so the user can look at
    # the scene and close it themselves; only auto-quit in the headless export.
    if "--no-save" not in sys.argv:
        qt.QTimer.singleShot(0, slicer.app.quit)

        # Fallback: Slicer occasionally hangs on shutdown in headless mode
        # after the scene has been saved. We spawn a daemon thread to forcefully
        # exit the process after a reasonable timeout, preventing SWANe from hanging.
        import threading
        import os
        import time

        def force_exit():
            time.sleep(5)
            os._exit(0)

        t = threading.Thread(target=force_exit)
        t.daemon = True
        t.start()
