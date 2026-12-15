"""
Real-Slicer regression tests for the IC timecourse viewer of
``workers/slicer_script_result.py``.

The viewer is installed once per Slicer session (by the slicerrc bootstrap)
and outlives every scene the user opens, so these tests drive it through scene
changes inside a real Slicer. They are heavy, opt-in tests (``--run-heavy``).
"""

import json
import os
import textwrap

import pytest

import swane
from swane.tests.helpers.slicer_runner import run_slicer_script

pytestmark = [
    pytest.mark.heavy,
    pytest.mark.requires_slicer,
    pytest.mark.requires_display,
]

WORKERS_DIR = os.path.join(os.path.dirname(swane.__file__), "workers")

# make_scene() builds what a SWANe resting-state scene gives the viewer: a mix
# table flagged with IC_MIX_TABLE_ATTRIBUTE and an IC zstat map, then shows the
# map in a slice view, which is what makes the viewer plot its timecourse.
# state() reports whether the viewer's chart and table belong to the current
# scene and what the plotted table holds.
DRIVER = textwrap.dedent("""
    import json
    import os
    import sys

    import numpy as np
    import slicer
    import vtk

    sys.path.insert(0, {workers_dir!r})
    import slicer_script_result as ssr

    out_json = {out_json!r}
    result = {{}}


    def make_scene(values):
        table = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLTableNode", "mix")
        table.SetAttribute(ssr.IC_MIX_TABLE_ATTRIBUTE, "1")
        column = vtk.vtkDoubleArray()
        column.SetName("IC1")
        for value in values:
            column.InsertNextValue(value)
        table.GetTable().AddColumn(column)
        volume = slicer.mrmlScene.AddNewNodeByClass(
            "vtkMRMLScalarVolumeNode", "r-zstat1"
        )
        slicer.util.updateVolumeFromArray(
            volume, np.zeros((2, 2, 2), dtype=np.float32)
        )
        composites = slicer.util.getNodesByClass("vtkMRMLSliceCompositeNode")
        composite = (
            composites[0]
            if composites
            else slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSliceCompositeNode")
        )
        composite.SetForegroundVolumeID(None)
        composite.SetForegroundVolumeID(volume.GetID())


    def state(viewer):
        chart = viewer._chart_node
        table = viewer._plot_table_node
        present = slicer.mrmlScene.IsNodePresent
        rows = table.GetTable().GetNumberOfRows() if table else 0
        return {{
            "chart_in_scene": bool(chart is not None and present(chart)),
            "table_in_scene": bool(table is not None and present(table)),
            "plotted": [
                table.GetTable().GetValueByName(i, "Timecourse").ToDouble()
                for i in range(rows)
            ],
        }}


    try:
        ssr.install_timecourse_viewer()
        viewer = slicer.swaneTimecourseViewer

        make_scene([1.0, 2.0, 3.0])
        result["scene_a"] = state(viewer)

        # File > Close Scene, then a new scene showing the same IC
        slicer.mrmlScene.Clear(0)
        make_scene([7.0, 8.0, 9.0])
        result["scene_b"] = state(viewer)

        # the user deletes the plot table by hand, in the same scene
        slicer.mrmlScene.RemoveNode(viewer._plot_table_node)
        composite = slicer.util.getNodesByClass("vtkMRMLSliceCompositeNode")[0]
        composite.SetForegroundVolumeID(None)
        make_scene([4.0, 5.0, 6.0])
        result["table_deleted"] = state(viewer)
    except Exception:
        import traceback

        result["error"] = traceback.format_exc()
    with open(out_json, "w") as f:
        json.dump(result, f)
    sys.stdout.flush()
    os._exit(0)
    """)


def test_viewer_follows_scene_close_and_deleted_plot_nodes(slicer_executable, tmp_path):
    out_json = tmp_path / "viewer.json"
    driver = tmp_path / "viewer_driver.py"
    driver.write_text(DRIVER.format(workers_dir=WORKERS_DIR, out_json=str(out_json)))

    proc = run_slicer_script(slicer_executable, driver, timeout=300)

    assert out_json.exists(), proc.stdout + proc.stderr
    result = json.loads(out_json.read_text())
    assert "error" not in result, result.get("error")
    assert result["scene_a"] == {
        "chart_in_scene": True,
        "table_in_scene": True,
        "plotted": [1.0, 2.0, 3.0],
    }
    assert result["scene_b"] == {
        "chart_in_scene": True,
        "table_in_scene": True,
        "plotted": [7.0, 8.0, 9.0],
    }
    assert result["table_deleted"]["table_in_scene"] is True
    assert result["table_deleted"]["chart_in_scene"] is True


# A scene with timecourse, power spectrum and TR: showing the IC map must put
# the two charts in the SWANe two-plot layout derived from Conventional, and
# hiding it must bring Conventional back.
TWO_PLOTS_DRIVER = textwrap.dedent("""
    import json
    import os
    import sys

    import numpy as np
    import slicer
    import vtk

    sys.path.insert(0, {workers_dir!r})
    import slicer_script_result as ssr

    out_json = {out_json!r}
    result = {{}}


    def add_table(name, attribute, *columns):
        table = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLTableNode", name)
        table.SetAttribute(attribute, "1")
        for index, values in enumerate(columns, start=1):
            column = vtk.vtkDoubleArray()
            column.SetName("IC%d" % index)
            for value in values:
                column.InsertNextValue(value)
            table.GetTable().AddColumn(column)
        return table


    def add_zstat(ic):
        volume = slicer.mrmlScene.AddNewNodeByClass(
            "vtkMRMLScalarVolumeNode", "r-thresh_zstat%02d" % ic
        )
        slicer.util.updateVolumeFromArray(
            volume, np.zeros((2, 2, 2), dtype=np.float32)
        )
        return volume


    def rendered_axes(tag):
        # the ranges the chart actually draws, not the table values
        layout_manager = slicer.app.layoutManager()
        for index in range(layout_manager.plotViewCount):
            widget = layout_manager.plotWidget(index)
            if widget.mrmlPlotViewNode().GetSingletonTag() != tag:
                continue
            for _ in range(5):
                slicer.app.processEvents()
            chart = widget.plotView().chart()
            return {{
                axis: [chart.GetAxis(i).GetMinimum(), chart.GetAxis(i).GetMaximum()]
                for axis, i in (("y", 0), ("x", 1))
            }}
        return None


    def chart_title(tag):
        view = slicer.mrmlScene.GetSingletonNode(tag, "vtkMRMLPlotViewNode")
        if view is None or not view.GetPlotChartNodeID():
            return None
        return slicer.mrmlScene.GetNodeByID(view.GetPlotChartNodeID()).GetTitle()


    try:
        layout_manager = slicer.app.layoutManager()
        layout_manager.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutConventionalView)
        ssr.install_timecourse_viewer()
        viewer = slicer.swaneTimecourseViewer

        mix = add_table(
            "mix",
            ssr.IC_MIX_TABLE_ATTRIBUTE,
            [1.0, 2.0, 3.0, 4.0],
            [100.0, 200.0, 300.0, 400.0],
        )
        mix.SetAttribute(ssr.IC_TR_ATTRIBUTE, "2.0")
        add_table("ftmix", ssr.IC_FTMIX_TABLE_ATTRIBUTE, [5.0, 6.0], [500.0, 600.0])
        volume = add_zstat(1)
        volume2 = add_zstat(2)
        composite = slicer.util.getNodesByClass("vtkMRMLSliceCompositeNode")[0]
        composite.SetForegroundVolumeID(volume.GetID())
        slicer.app.processEvents()

        layout_node = layout_manager.layoutLogic().GetLayoutNode()
        result["layout"] = layout_manager.layout
        result["description"] = layout_node.GetLayoutDescription(
            layout_manager.layout
        )
        result["top"] = chart_title(ssr.TOP_PLOT_TAG)
        result["bottom"] = chart_title(ssr.BOTTOM_PLOT_TAG)
        spectrum = viewer._spectrum.table_node.GetTable()
        result["frequencies"] = [
            spectrum.GetValueByName(i, "X").ToDouble()
            for i in range(spectrum.GetNumberOfRows())
        ]
        timecourse = viewer._timecourse.table_node.GetTable()
        result["times"] = [
            timecourse.GetValueByName(i, "X").ToDouble()
            for i in range(timecourse.GetNumberOfRows())
        ]

        result["axes_ic1"] = {{
            "top": rendered_axes(ssr.TOP_PLOT_TAG),
            "bottom": rendered_axes(ssr.BOTTOM_PLOT_TAG),
        }}
        composite.SetForegroundVolumeID(volume2.GetID())
        slicer.app.processEvents()
        result["axes_ic2"] = {{
            "top": rendered_axes(ssr.TOP_PLOT_TAG),
            "bottom": rendered_axes(ssr.BOTTOM_PLOT_TAG),
        }}

        composite.SetForegroundVolumeID(None)
        slicer.app.processEvents()
        result["after_hide"] = layout_manager.layout
    except Exception:
        import traceback

        result["error"] = traceback.format_exc()
    with open(out_json, "w") as f:
        json.dump(result, f)
    sys.stdout.flush()
    os._exit(0)
    """)


# What Slicer prints when the machine has no usable OpenGL for its views
OPENGL_FAILURE_MARKERS = (
    "wglChoosePixelFormatARB",
    "failed to get valid pixel format",
)


def test_two_stacked_charts(slicer_executable, tmp_path):
    out_json = tmp_path / "two_plots.json"
    driver = tmp_path / "two_plots_driver.py"
    driver.write_text(
        TWO_PLOTS_DRIVER.format(workers_dir=WORKERS_DIR, out_json=str(out_json))
    )

    # the layouts need Slicer's main window; skip ~/.slicerrc.py so a viewer
    # installed by the SWANe bootstrap does not pre-empt this checkout's one
    proc = run_slicer_script(
        slicer_executable, driver, timeout=300, flags=("--ignore-slicerrc",)
    )

    output = proc.stdout + proc.stderr
    if not out_json.exists() and any(
        marker in output for marker in OPENGL_FAILURE_MARKERS
    ):
        # e.g. the GitHub Windows runners: no OpenGL driver for the main window
        pytest.skip("Slicer could not create an OpenGL context for its main window")
    assert out_json.exists(), output
    result = json.loads(out_json.read_text())
    assert "error" not in result, result.get("error")
    # Conventional (2) -> Slicer's ConventionalPlotView (36) -> SWANe 5100 + 36
    assert result["layout"] == 5136
    assert "SwaneTimecourse" in result["description"]
    assert "SwaneSpectrum" in result["description"]
    assert result["top"] == "IC 1 - Time course"
    assert result["bottom"] == "IC 1 - Power spectrum"
    assert result["times"] == [0.0, 2.0, 4.0, 6.0]
    # 2 spectrum rows, TR 2 s: 1/8 and 1/4 Hz
    assert result["frequencies"] == [0.125, 0.25]
    # the drawn X axes follow seconds and Hz, not row numbers (0..3, 0..1)
    top, bottom = result["axes_ic1"]["top"], result["axes_ic1"]["bottom"]
    assert top["x"][1] >= 6.0
    assert bottom["x"][1] <= 1.0
    assert bottom["x"][1] >= 0.25
    # switching to a larger IC rescales the Y axes to the new curves
    top, bottom = result["axes_ic2"]["top"], result["axes_ic2"]["bottom"]
    assert top["y"][1] >= 400.0
    assert bottom["y"][1] >= 600.0
    assert result["after_hide"] == 2
