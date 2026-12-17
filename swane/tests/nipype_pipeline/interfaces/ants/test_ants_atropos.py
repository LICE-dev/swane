"""Unit tests for
:class:`swane.nipype_pipeline.interfaces.ants.AntsAtropos.AntsAtropos`.

The node wraps ``ants.atropos`` (antspyx, never the ANTs binary). The fast
tests fake only ``ants.atropos`` -- image read/write and mask selection stay
real -- so the meaningful parts are exercised: the ``i``/``m``/``c`` parameter
strings, the mask fallback, and the posterior ordering/paths.
"""

import os
import tempfile

import numpy as np
import nibabel as nib
import pytest
from nipype.interfaces.base import isdefined

from swane.nipype_pipeline.interfaces.ants.AntsAtropos import AntsAtropos


def _fake_atropos(created):
    def _fake(a, x, i="Kmeans[3]", m=None, c=None, **kwargs):
        created["a"] = a
        created["x"] = x
        created["i"] = i
        created["m"] = m
        created["c"] = c
        created["kwargs"] = dict(kwargs)
        return {
            "segmentation": a.clone(),
            "probabilityimages": [a.clone(), a.clone(), a.clone()],
        }

    return _fake


def _run(node, monkeypatch):
    import ants

    created = {}
    monkeypatch.setattr(ants, "atropos", _fake_atropos(created))
    node.run()
    return created


class TestAntsAtroposSpec:
    def test_defaults(self):
        node = AntsAtropos()
        assert node.inputs.number_classes == 3
        assert node.inputs.mrf_smoothing == 0.0
        assert node.inputs.mrf_radius == 1
        assert node.inputs.iterations == 10
        assert not isdefined(node.inputs.mask_file)

    def test_outputs_declared(self):
        out = AntsAtropos().output_spec().get()
        assert "partial_volume_files" in out
        assert "tissue_class_map" in out


class TestAntsAtroposParams:
    def test_param_strings_from_defaults(self, workspace, make_nifti, monkeypatch):
        node = AntsAtropos()
        node.inputs.in_file = make_nifti("t1.nii.gz", shape=(6, 6, 6))
        created = _run(node, monkeypatch)
        assert created["i"] == "Kmeans[3]"
        assert created["m"] == "[0,1x1x1]"
        assert created["c"] == "[10,0]"

    def test_param_strings_reflect_traits(self, workspace, make_nifti, monkeypatch):
        node = AntsAtropos()
        node.inputs.in_file = make_nifti("t1.nii.gz", shape=(6, 6, 6))
        node.inputs.mrf_smoothing = 0.1
        node.inputs.mrf_radius = 2
        node.inputs.iterations = 3
        created = _run(node, monkeypatch)
        assert created["i"] == "Kmeans[3]"
        assert created["m"] == "[0.1,2x2x2]"
        assert created["c"] == "[3,0]"


class TestAntsAtroposMask:
    def test_default_mask_is_nonzero_voxels(self, workspace, make_nifti, monkeypatch):
        node = AntsAtropos()
        data = np.zeros((4, 4, 4), dtype=np.float32)
        data[1, 1, 1] = 5.0
        node.inputs.in_file = make_nifti("t1.nii.gz", data=data)
        created = _run(node, monkeypatch)
        assert created["x"].numpy()[1, 1, 1] == 1.0
        assert created["x"].numpy().sum() == 1.0

    def test_explicit_mask_is_binarized(self, workspace, make_nifti, monkeypatch):
        node = AntsAtropos()
        node.inputs.in_file = make_nifti("t1.nii.gz", shape=(2, 2, 2))
        node.inputs.mask_file = make_nifti(
            "mask.nii.gz",
            data=np.array([[[0, 2], [0, 3]], [[0, 0], [1, 0]]], dtype=np.float32),
        )
        created = _run(node, monkeypatch)
        assert set(np.unique(created["x"].numpy())) <= {0.0, 1.0}


class TestAntsAtroposOutputs:
    def test_three_posteriors_and_seg_written(self, workspace, make_nifti, monkeypatch):
        node = AntsAtropos()
        node.inputs.in_file = make_nifti("t1.nii.gz", shape=(6, 6, 6))
        _run(node, monkeypatch)
        outputs = node._list_outputs()
        assert len(outputs["partial_volume_files"]) == 3
        for p in outputs["partial_volume_files"]:
            assert os.path.exists(p)
        assert os.path.exists(outputs["tissue_class_map"])

    def test_num_threads_exported_then_restored(
        self, workspace, make_nifti, monkeypatch
    ):
        var = "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"
        monkeypatch.delenv(var, raising=False)
        seen = {}
        node = AntsAtropos()
        node.inputs.in_file = make_nifti("t1.nii.gz", shape=(6, 6, 6))
        node.inputs.num_threads = 3
        import ants

        def _spy(a, x, i=None, m=None, c=None, **kwargs):
            seen["threads"] = os.environ.get(var)
            return {
                "segmentation": a.clone(),
                "probabilityimages": [a.clone(), a.clone(), a.clone()],
            }

        monkeypatch.setattr(ants, "atropos", _spy)
        node.run()
        assert seen["threads"] == "3"
        assert var not in os.environ

    def test_constant_atropos_seed(self, workspace, make_nifti, monkeypatch):
        # Atropos defaults to a clock-seeded generator (--use-random-seed 1)
        node = AntsAtropos()
        node.inputs.in_file = make_nifti("t1.nii.gz", shape=(6, 6, 6))
        created = _run(node, monkeypatch)
        assert created["kwargs"]["r"] == 0


def _fake_atropos_writing_temp_files(created):
    """Fake that writes its posteriors where antspyx 0.6.3 does: under a
    ``tempfile.mktemp`` prefix, never removed afterwards."""

    def _fake(a, x, i=None, m=None, c=None, **kwargs):
        import ants

        probs = tempfile.mktemp(prefix="antsr", suffix="prob%02d.nii.gz")
        created["probs"] = probs
        paths = [probs.replace("%02d", "%02d" % (k + 1)) for k in range(3)]
        for path in paths:
            ants.image_write(a, path)
        return {
            "segmentation": a.clone(),
            "probabilityimages": [ants.image_read(p) for p in paths],
        }

    return _fake


class TestAntsAtroposTempFiles:
    """``ants.atropos`` writes its posteriors under a ``tempfile.mktemp`` prefix
    and never removes them: the node must keep them out of the system temp dir."""

    @pytest.fixture
    def system_tmp(self, tmp_path, monkeypatch):
        path = tmp_path / "system_tmp"
        path.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(path))
        return path

    def test_no_files_left_in_system_temp_dir(
        self, workspace, make_nifti, monkeypatch, system_tmp
    ):
        import ants

        created = {}
        monkeypatch.setattr(ants, "atropos", _fake_atropos_writing_temp_files(created))
        node = AntsAtropos()
        node.inputs.in_file = make_nifti("t1.nii.gz", shape=(6, 6, 6))
        result = node.run()

        assert os.listdir(system_tmp) == []
        # the temporary folder was inside the node folder and is gone
        node_dir = result.runtime.cwd
        assert os.path.dirname(os.path.dirname(created["probs"])) == node_dir
        assert sorted(f for f in os.listdir(node_dir) if f.startswith("atropos")) == [
            "atropos_pve_0.nii.gz",
            "atropos_pve_1.nii.gz",
            "atropos_pve_2.nii.gz",
            "atropos_seg.nii.gz",
        ]
        assert not [f for f in os.listdir(node_dir) if f.startswith("atropos_tmp")]
        # the posteriors were written from memory after the folder was removed
        for p in node._list_outputs()["partial_volume_files"]:
            assert nib.load(p).shape == (6, 6, 6)

    def test_temp_dir_setting_restored(
        self, workspace, make_nifti, monkeypatch, system_tmp
    ):
        import ants

        monkeypatch.setattr(ants, "atropos", _fake_atropos_writing_temp_files({}))
        node = AntsAtropos()
        node.inputs.in_file = make_nifti("t1.nii.gz", shape=(6, 6, 6))
        node.run()
        assert tempfile.tempdir == str(system_tmp)

    def test_temp_files_removed_when_atropos_fails(
        self, workspace, make_nifti, monkeypatch, system_tmp
    ):
        import ants

        def _failing(*args, **kwargs):
            probs = tempfile.mktemp(prefix="antsr", suffix="prob%02d.nii.gz")
            with open(probs.replace("%02d", "01"), "w") as f:
                f.write("partial")
            raise RuntimeError("Atropos exited with non-zero status 1")

        monkeypatch.setattr(ants, "atropos", _failing)
        node = AntsAtropos()
        node.inputs.in_file = make_nifti("t1.nii.gz", shape=(6, 6, 6))
        with pytest.raises(RuntimeError):
            node.run()
        assert os.listdir(system_tmp) == []
        assert not [f for f in os.listdir(os.getcwd()) if f.startswith("atropos_tmp")]
        assert tempfile.tempdir == str(system_tmp)


@pytest.mark.heavy
class TestAntsAtroposRealRun:
    """A real (tiny) antspyx Atropos run; opt-in via ``--run-heavy``. Confirms
    the documented ascending-intensity class ordering (CSF<GM<WM)."""

    def test_posteriors_ordered_by_ascending_intensity(self, workspace, make_nifti):
        shape = (24, 24, 24)
        data = np.zeros(shape, dtype=np.float32)
        data[:, :, 4:10] = 30.0  # "CSF" plateau (lowest)
        data[:, :, 10:16] = 90.0  # "GM"  plateau
        data[:, :, 16:22] = 160.0  # "WM"  plateau (highest)
        # Give each plateau a tiny within-class variance. Atropos fits a Gaussian
        # mixture; perfectly constant plateaus make the per-class covariance
        # singular (ITK raises "Covariance is singular (determinant = 0)") and the
        # run aborts before producing any posteriors. Real tissue always has some
        # variance, so a fixed-seed jitter keeps the phantom realistic while still
        # letting the ascending-intensity ordering be asserted below.
        rng = np.random.default_rng(0)
        data = data + rng.normal(0.0, 3.0, shape).astype(np.float32)
        node = AntsAtropos()
        node.inputs.in_file = make_nifti("phantom.nii.gz", data=data)
        node.run()
        outputs = node._list_outputs()
        posteriors = [nib.load(p).get_fdata() for p in outputs["partial_volume_files"]]
        # class k should peak on the k-th intensity plateau (ascending order)
        plateaus = [(4, 10), (10, 16), (16, 22)]
        for k, (lo, hi) in enumerate(plateaus):
            in_plateau = posteriors[k][:, :, lo:hi].mean()
            others = np.mean(
                [
                    posteriors[k][:, :, l:h].mean()
                    for j, (l, h) in enumerate(plateaus)
                    if j != k
                ]
            )
            assert in_plateau > others

    def test_no_files_left_in_system_temp_dir(
        self, workspace, make_nifti, tmp_path, monkeypatch
    ):
        # antspyx 0.6.3 writes the posteriors under a tempfile.mktemp prefix
        system_tmp = tmp_path / "system_tmp"
        system_tmp.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(system_tmp))
        rng = np.random.default_rng(0)
        data = np.zeros((24, 24, 24), dtype=np.float32)
        data[:, :, 4:12] = 30.0
        data[:, :, 12:20] = 160.0
        data = data + rng.normal(0.0, 3.0, data.shape).astype(np.float32)
        node = AntsAtropos()
        node.inputs.in_file = make_nifti("phantom.nii.gz", data=data)
        node.inputs.number_classes = 2
        node.run()
        assert os.listdir(system_tmp) == []
        assert not [f for f in os.listdir(os.getcwd()) if f.startswith("atropos_tmp")]


_REPRO_CHILD = """
import nibabel as nib
import numpy as np
from swane.nipype_pipeline.interfaces.ants.AntsAtropos import AntsAtropos
in_file, out = sys.argv[5:7]
node = AntsAtropos()
node.inputs.in_file = in_file
node.inputs.num_threads = 1
# the random generator is used only by the MRF update (smoothing > 0)
node.inputs.mrf_smoothing = 0.2
node.run()
np.save(out, np.stack([nib.load(p).get_fdata()
                       for p in node._list_outputs()["partial_volume_files"]]))
"""


@pytest.mark.heavy
class TestAntsAtroposReproducibility:
    """Single-threaded runs in separate processes give identical posteriors
    with MRF smoothing on: with Atropos' default clock-seeded generator they
    differ slightly."""

    def test_reproducibility(self, tmp_path, make_nifti, run_single_thread_child):
        shape = (24, 24, 24)
        data = np.zeros(shape, dtype=np.float32)
        data[:, :, 4:10] = 30.0
        data[:, :, 10:16] = 90.0
        data[:, :, 16:22] = 160.0
        rng = np.random.default_rng(0)
        data = data + rng.normal(0.0, 25.0, shape).astype(np.float32)
        in_file = make_nifti("phantom.nii.gz", data=data)

        outs = []
        for name in ("run_1", "run_2"):
            run_dir = tmp_path / name
            run_dir.mkdir()
            out = run_dir / "posteriors.npy"
            run_single_thread_child(_REPRO_CHILD, in_file, out, cwd=run_dir)
            outs.append(np.load(out))

        np.testing.assert_array_equal(outs[0], outs[1])
