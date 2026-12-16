"""
Tests for ``_read_ic_mix`` file discovery (Review Focus 5) and the DataSink
``regexp_substitutions`` for the FSL-engine result rename
``melodic_mix`` → ``ica_mix``.

``_read_ic_mix`` is a private function inside ``slicer_script_result.py``;
it is imported via the test's ``slicer_mod`` fixture which loads the module
with recording stand-ins for the ``slicer``/``vtk``/``qt`` modules.

The DataSink substitution is verified by running the same ``re.sub`` that
Nipype's DataSink applies, proving that the regex renames the FSL result.
"""

import importlib.util
import os
import re
import sys
import types

import numpy as np
import pytest

import swane

MODULE_PATH = os.path.join(
    os.path.dirname(swane.__file__), "workers", "slicer_script_result.py"
)


def _fake_module(name):
    """Return a module whose every attribute returns a silent no-op stub."""
    module = types.ModuleType(name)

    class _Stub:
        def __getattr__(self, attr):
            if attr.startswith("__") and attr.endswith("__"):
                raise AttributeError(attr)
            return _Stub()

        def __call__(self, *a, **kw):
            return _Stub()

        def __repr__(self):
            return f"<stub>"

    module.__dict__["_root"] = _Stub()
    module.__getattr__ = lambda attr, _r=module.__dict__["_root"]: getattr(_r, attr)
    return module


@pytest.fixture
def slicer_mod(monkeypatch):
    """Load ``slicer_script_result`` with fake slicer/vtk/qt."""
    for name in ("slicer", "vtk", "qt"):
        monkeypatch.setitem(sys.modules, name, _fake_module(name))
    spec = importlib.util.spec_from_file_location(
        "swane_slicer_result_ic_test", MODULE_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestReadIcMix:
    """``_read_ic_mix`` discovers the IC mixing-matrix file."""

    def test_ica_mix_is_preferred(self, slicer_mod, tmp_path):
        """When both ``ica_mix`` and ``melodic_mix`` exist, ``ica_mix`` wins."""
        mix = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        np.savetxt(tmp_path / "ica_mix", mix)
        np.savetxt(tmp_path / "melodic_mix", mix * 100)  # different data

        result = slicer_mod._read_ic_mix(str(tmp_path))
        assert result is not None
        assert len(result) == 2  # 2 components
        assert result[0] == pytest.approx([1.0, 3.0, 5.0])

    def test_melodic_mix_fallback(self, slicer_mod, tmp_path):
        """Pre-change results that only have ``melodic_mix`` still load
        (Review Focus 5: old results in Slicer)."""
        mix = np.array([[10.0, 20.0], [30.0, 40.0]])
        np.savetxt(tmp_path / "melodic_mix", mix)

        result = slicer_mod._read_ic_mix(str(tmp_path))
        assert result is not None
        assert len(result) == 2
        assert result[0] == pytest.approx([10.0, 30.0])

    def test_missing_both_returns_none(self, slicer_mod, tmp_path):
        """Neither ``ica_mix`` nor ``melodic_mix`` → None."""
        assert slicer_mod._read_ic_mix(str(tmp_path)) is None


class TestDataSinkSubstitution:
    """The FSL-engine DataSink ``regexp_substitutions`` renames ``melodic_mix``
    to ``ica_mix``."""

    @pytest.fixture
    def substitution_pattern(self):
        """The pattern used in MainWorkflow for the FSL ic_mix sink."""
        return (r"melodic_mix$", "ica_mix")

    def test_full_path_renamed(self, substitution_pattern):
        """``regexp_substitutions`` matches the full destination path."""
        pattern, replacement = substitution_pattern
        src = "/some/base/fMRI_resting_state/melodic_mix"
        result = re.sub(pattern, replacement, src)
        assert result == "/some/base/fMRI_resting_state/ica_mix"

    def test_prefix_is_preserved(self, substitution_pattern):
        """Only the trailing ``melodic_mix`` is replaced, the rest stays."""
        pattern, replacement = substitution_pattern
        src = "/path/to/work/dir/results/fMRI_resting_state/melodic_mix"
        result = re.sub(pattern, replacement, src)
        assert result.endswith("/ica_mix")
        assert "/fMRI_resting_state/" in result

    def test_other_files_not_affected(self, substitution_pattern):
        """Files that do not end with ``melodic_mix`` are untouched."""
        pattern, replacement = substitution_pattern
        for path in (
            "/path/melodic_IC.nii.gz",
            "/path/melodic_FTmix",
            "/path/ica_mix",
            "/path/thresh_zstat01.nii.gz",
        ):
            assert re.sub(pattern, replacement, path) == path


class TestTimecourseViewerRetry:
    """A failed ``_show`` (mix table not loaded yet) must not be cached."""

    def test_ic_not_cached_until_plotted(self, slicer_mod, monkeypatch):
        viewer = slicer_mod.TimecourseViewer()
        volume = types.SimpleNamespace(GetName=lambda: "r-thresh_zstat01")
        monkeypatch.setattr(slicer_mod, "_get_active_zstat", lambda node: (volume, 1))
        results = iter([False, True])
        shown = []

        def fake_show(ic, name):
            shown.append(ic)
            return next(results)

        monkeypatch.setattr(viewer, "_show", fake_show)

        viewer._on_composite_modified(object(), None)  # table not ready
        assert viewer._last_ic is None
        viewer._on_composite_modified(object(), None)  # same IC retried
        assert viewer._last_ic == 1
        viewer._on_composite_modified(object(), None)  # now cached
        assert shown == [1, 1]


class TestTimecourseViewerLayout:
    """The layout restored on hide must never be a plot layout."""

    @staticmethod
    def _setup(slicer_mod, monkeypatch, start_layout):
        plot_layout = 36
        layout_node = types.SimpleNamespace(
            SlicerLayoutConventionalView=2,
            SlicerLayoutConventionalPlotView=plot_layout,
            SlicerLayoutFourUpPlotView=37,
            SlicerLayoutFourUpPlotTableView=38,
            SlicerLayoutOneUpPlotView=39,
            SlicerLayoutThreeOverThreePlotView=40,
        )
        manager = types.SimpleNamespace(layout=start_layout, plotViewCount=0)
        manager.setLayout = lambda value: setattr(manager, "layout", value)
        fake_slicer = types.SimpleNamespace(
            vtkMRMLLayoutNode=layout_node,
            app=types.SimpleNamespace(layoutManager=lambda: manager),
        )
        monkeypatch.setattr(slicer_mod, "slicer", fake_slicer)
        viewer = slicer_mod.TimecourseViewer()
        viewer._previous_layout = None
        return viewer, manager

    def test_plot_layout_not_remembered(self, slicer_mod, monkeypatch):
        viewer, manager = self._setup(slicer_mod, monkeypatch, 36)
        viewer._hide()
        assert manager.layout == 2

    def test_user_layout_restored(self, slicer_mod, monkeypatch):
        viewer, manager = self._setup(slicer_mod, monkeypatch, 3)
        viewer._previous_layout = 3
        manager.layout = 36
        viewer._hide()
        assert manager.layout == 3


class TestFtmixFrequencies:
    """Row -> Hz mapping of ``melodic_FTmix`` (pinned on MELODIC by the heavy
    test in ``test_ic_spectrum_melodic.py``)."""

    @pytest.mark.parametrize("n_rows, tr", [(75, 2.0), (76, 2.0), (60, 0.8)])
    def test_frequencies_length_and_range(self, slicer_mod, n_rows, tr):
        freqs = slicer_mod.ftmix_frequencies(n_rows, tr)
        assert len(freqs) == n_rows
        assert all(b > a for a, b in zip(freqs, freqs[1:]))
        assert freqs[0] > 0
        assert freqs[-1] == pytest.approx(1 / (2 * tr))

    def test_known_rows(self, slicer_mod):
        # 150 volumes, TR 2 s: MELODIC puts a 10/(150*2) Hz sinusoid in row 9.
        freqs = slicer_mod.ftmix_frequencies(75, 2.0)
        assert freqs[9] == pytest.approx(10 / 300)


# Slicer 5.10's SlicerLayoutConventionalPlotView description, trimmed of its
# properties: 3D view and plot view side by side, three slice views below.
CONVENTIONAL_PLOT_XML = (
    '<layout type="vertical" split="true"><item splitSize="500">'
    '<layout type="horizontal">'
    '<item><view class="vtkMRMLViewNode" singletontag="1"/></item>'
    '<item><view class="vtkMRMLPlotViewNode" singletontag="PlotView1">'
    '<property name="viewlabel" action="default">P</property></view></item>'
    "</layout></item>"
    '<item splitSize="500"><layout type="horizontal">'
    '<item><view class="vtkMRMLSliceNode" singletontag="Red"/></item>'
    '<item><view class="vtkMRMLSliceNode" singletontag="Green"/></item>'
    '<item><view class="vtkMRMLSliceNode" singletontag="Yellow"/></item>'
    "</layout></item></layout>"
)


class TestSplitPlotView:
    """``split_plot_view`` stacks two plot views where Slicer put one."""

    @staticmethod
    def _views(xml):
        import xml.etree.ElementTree as ET

        return [
            (view.get("class"), view.get("singletontag"))
            for view in ET.fromstring(xml).iter("view")
        ]

    def test_split_replaces_single_plot_view(self, slicer_mod):
        import xml.etree.ElementTree as ET

        out = slicer_mod.split_plot_view(
            CONVENTIONAL_PLOT_XML, "SwaneTimecourse", "SwaneSpectrum"
        )
        assert self._views(out) == [
            ("vtkMRMLViewNode", "1"),
            ("vtkMRMLPlotViewNode", "SwaneTimecourse"),
            ("vtkMRMLPlotViewNode", "SwaneSpectrum"),
            ("vtkMRMLSliceNode", "Red"),
            ("vtkMRMLSliceNode", "Green"),
            ("vtkMRMLSliceNode", "Yellow"),
        ]
        # both plot views sit in one vertical layout, in the old view's item
        top_row = ET.fromstring(out).find("item/layout")
        stacked = top_row.findall("item")[1].find("layout")
        assert stacked.get("type") == "vertical"
        assert [item.find("view").get("singletontag") for item in stacked] == [
            "SwaneTimecourse",
            "SwaneSpectrum",
        ]
        labels = [
            prop.text
            for prop in stacked.iter("property")
            if prop.get("name") == "viewlabel"
        ]
        assert labels == ["P1", "P2"]

    def test_only_plotview1_is_split(self, slicer_mod):
        xml = CONVENTIONAL_PLOT_XML.replace(
            '<item><view class="vtkMRMLSliceNode" singletontag="Yellow"/></item>',
            '<item><view class="vtkMRMLPlotViewNode" singletontag="PlotView2"/>'
            "</item>",
        )
        out = slicer_mod.split_plot_view(xml, "Top", "Bottom")
        tags = [tag for _, tag in self._views(out)]
        assert tags == ["1", "Top", "Bottom", "Red", "Green", "PlotView2"]

    @pytest.mark.parametrize(
        "xml",
        [
            '<layout type="horizontal"><item>'
            '<view class="vtkMRMLSliceNode" singletontag="Red"/></item></layout>',
            "<layout><item>",
            "",
        ],
    )
    def test_split_rejects_missing_plot_view_or_bad_xml(self, slicer_mod, xml):
        assert slicer_mod.split_plot_view(xml, "Top", "Bottom") is None


class TestReadSpectrumAndTR:
    """``_read_ic_ftmix`` and ``_read_tr`` read the spectrum and TR results."""

    def test_ftmix_read(self, slicer_mod, tmp_path):
        np.savetxt(tmp_path / "ica_ftmix", np.array([[1.0, 2.0], [3.0, 4.0]]))
        assert slicer_mod._read_ic_ftmix(str(tmp_path)) == [[1.0, 3.0], [2.0, 4.0]]

    def test_ftmix_missing_returns_none(self, slicer_mod, tmp_path):
        # results produced before the spectrum was saved
        np.savetxt(tmp_path / "ica_mix", np.ones((3, 2)))
        assert slicer_mod._read_ic_ftmix(str(tmp_path)) is None

    def test_tr_read(self, slicer_mod, tmp_path):
        (tmp_path / "ica_tr.txt").write_text("2.0\n")
        assert slicer_mod._read_tr(str(tmp_path)) == 2.0

    @pytest.mark.parametrize("content", [None, "abc", "0", "-1", "nan", ""])
    def test_tr_missing_or_invalid_returns_none(self, slicer_mod, tmp_path, content):
        if content is not None:
            (tmp_path / "ica_tr.txt").write_text(content)
        assert slicer_mod._read_tr(str(tmp_path)) is None

    def test_ftmix_substitution(self):
        pattern, replacement = r"melodic_FTmix$", "ica_ftmix"
        assert (
            re.sub(pattern, replacement, "/r/fMRI_resting_state/melodic_FTmix")
            == "/r/fMRI_resting_state/ica_ftmix"
        )
        assert re.sub(pattern, replacement, "/r/melodic_mix") == "/r/melodic_mix"


def test_tr_file_round_trip(slicer_mod, tmp_path, monkeypatch):
    """The TR file the workflow writes is what the scene loader reads."""
    from swane.nipype_pipeline.workflows.fMRI_resting_state_workflow import (
        write_tr_file,
    )

    monkeypatch.chdir(tmp_path)
    out_file = write_tr_file(0.72)
    assert out_file == str(tmp_path / "ica_tr.txt")
    assert slicer_mod._read_tr(str(tmp_path)) == 0.72


class TestTimecourseViewerTwoPlots:
    """Layout handling of the timecourse + power spectrum charts."""

    CONVENTIONAL = 2
    CONVENTIONAL_PLOT = 36

    @pytest.fixture
    def env(self, slicer_mod, monkeypatch):
        calls = types.SimpleNamespace(show_chart=[], registered=[], view_charts={})
        layout_node = types.SimpleNamespace(
            SlicerLayoutConventionalView=self.CONVENTIONAL,
            SlicerLayoutConventionalPlotView=self.CONVENTIONAL_PLOT,
            SlicerLayoutFourUpPlotView=37,
            SlicerLayoutFourUpPlotTableView=38,
            SlicerLayoutOneUpPlotView=39,
            SlicerLayoutThreeOverThreePlotView=40,
        )
        manager = types.SimpleNamespace(layout=self.CONVENTIONAL, plotViewCount=0)
        manager.setLayout = lambda value: setattr(manager, "layout", value)

        def show_chart(chart):
            calls.show_chart.append(chart)
            if manager.layout not in layout_node.__dict__.values() or (
                manager.layout == self.CONVENTIONAL
            ):
                manager.layout = self.CONVENTIONAL_PLOT

        class View:
            def __init__(self, tag):
                self.tag = tag

            def SetPlotChartNodeID(self, node_id):
                calls.view_charts[self.tag] = node_id

        scene = types.SimpleNamespace(
            GetSingletonNode=lambda tag, cls: View(tag),
        )
        fake_slicer = types.SimpleNamespace(
            vtkMRMLLayoutNode=layout_node,
            app=types.SimpleNamespace(layoutManager=lambda: manager),
            modules=types.SimpleNamespace(
                plots=types.SimpleNamespace(
                    logic=lambda: types.SimpleNamespace(ShowChartInLayout=show_chart)
                )
            ),
            mrmlScene=scene,
        )
        monkeypatch.setattr(slicer_mod, "slicer", fake_slicer)
        monkeypatch.setattr(slicer_mod, "_SWANE_LAYOUT_IDS", set())

        def register(plot_layout_id):
            calls.registered.append(plot_layout_id)
            swane_id = slicer_mod.SWANE_LAYOUT_ID_OFFSET + plot_layout_id
            slicer_mod._SWANE_LAYOUT_IDS.add(swane_id)
            return swane_id

        monkeypatch.setattr(slicer_mod, "_register_split_layout", register)

        viewer = slicer_mod.TimecourseViewer()

        def chart(name):
            return types.SimpleNamespace(GetID=lambda: name)

        viewer._timecourse.chart_node = chart("timecourse")
        viewer._spectrum.chart_node = chart("spectrum")
        return types.SimpleNamespace(
            viewer=viewer, manager=manager, calls=calls, mod=slicer_mod
        )

    def test_two_plots_from_user_layout(self, env):
        env.viewer._display(two_plots=True)
        swane_id = env.mod.SWANE_LAYOUT_ID_OFFSET + self.CONVENTIONAL_PLOT
        assert env.manager.layout == swane_id
        assert env.calls.registered == [self.CONVENTIONAL_PLOT]
        assert env.calls.view_charts == {
            "SwaneTimecourse": "timecourse",
            "SwaneSpectrum": "spectrum",
        }
        assert env.viewer._previous_layout == self.CONVENTIONAL

    def test_swane_layout_is_plot_layout(self, env):
        env.viewer._display(two_plots=True)
        # a SWANe layout is never remembered as the user's layout...
        assert env.manager.layout in env.mod._plot_layouts()
        env.viewer._hide()
        # ...and hiding goes back to the user's one
        assert env.manager.layout == self.CONVENTIONAL

    def test_fallback_without_spectrum(self, env):
        env.viewer._display(two_plots=False)
        assert env.calls.show_chart == [env.viewer._timecourse.chart_node]
        assert env.calls.registered == []
        assert env.manager.layout == self.CONVENTIONAL_PLOT

    def test_ic_switch_in_swane_layout_does_not_rederive(self, env):
        env.viewer._display(two_plots=True)
        env.calls.show_chart.clear()
        env.calls.registered.clear()
        env.viewer._display(two_plots=True)
        assert env.calls.show_chart == []
        assert env.calls.registered == []
        assert env.viewer._previous_layout == self.CONVENTIONAL

    # Review fixes: a SWANe layout is recognised by its id, not only by the
    # session registry (I1), and old results leave it for the single plot (M1).
    def test_unregistered_swane_layout_is_recognised(self, env):
        # a .mrb reopened in the SWANe layout before anything was registered
        swane_id = env.mod.SWANE_LAYOUT_ID_OFFSET + 36
        env.manager.layout = swane_id
        assert env.mod._SWANE_LAYOUT_IDS == set()
        assert swane_id in env.mod._plot_layouts()
        env.viewer._display(two_plots=True)
        assert env.calls.show_chart == []
        assert env.viewer._previous_layout is None
        env.viewer._hide()
        assert env.manager.layout == 2

    def test_old_results_leave_swane_layout(self, env):
        env.viewer._display(two_plots=True)
        env.viewer._display(two_plots=False)
        # back to Slicer's own plot layout with the timecourse alone
        assert env.manager.layout == 36
        assert env.calls.show_chart[-1] is env.viewer._timecourse.chart_node
