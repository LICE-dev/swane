"""Unit tests for :class:`swane.nipype_pipeline.interfaces.stats.AsymmetryZscore.AsymmetryZscore`."""

import os

import nibabel as nib
import numpy as np
import pytest

from swane.nipype_pipeline.interfaces.stats.AsymmetryZscore import AsymmetryZscore


class TestAsymmetryZscoreOutputName:
    def test_default_name_prefixes_input(self, make_file):
        node = AsymmetryZscore()
        node.inputs.in_file = make_file("map.nii.gz", "x")
        node.inputs.seg_file = make_file("seg.nii.gz", "x")
        out = node._gen_outfilename()
        assert os.path.basename(out) == "asymmetry_zscore_map.nii.gz"
        assert os.path.isabs(out)

    def test_explicit_name_is_preserved(self, make_file):
        node = AsymmetryZscore()
        node.inputs.in_file = make_file("map.nii.gz", "x")
        node.inputs.seg_file = make_file("seg.nii.gz", "x")
        node.inputs.out_file = "az.nii.gz"
        assert os.path.basename(node._gen_outfilename()) == "az.nii.gz"

    def test_list_outputs_matches_generated_name(self, make_file):
        node = AsymmetryZscore()
        node.inputs.in_file = make_file("map.nii.gz", "x")
        node.inputs.seg_file = make_file("seg.nii.gz", "x")
        assert node._list_outputs()["out_file"] == node._gen_outfilename()


class TestAsymmetryZscoreComputation:
    def test_contralateral_gyrus_zscore_and_non_cortex_exclusion(
        self, workspace, make_nifti
    ):
        # 4x2x2 volume (16 voxels):
        # - label 1028 (ctx-lh-superiorfrontal): [0, 1] -> [10, 20]
        # - label 2028 (ctx-rh-superiorfrontal): [2, 3, 4] -> [2, 4, 6]
        # - non-cortical labels that must be excluded (remain 0):
        #   0 (background), 2 (lh wm), 10 (lh thalamus), 1000 (unknown), 1004 (corpuscallosum), 2004
        seg = np.array(
            [1028, 1028, 2028, 2028, 2028, 2, 10, 1000, 1004, 2004, 41, 49, 0, 0, 0, 0],
            dtype=np.int32,
        ).reshape(4, 2, 2)
        in_data = np.array(
            [10, 20, 2, 4, 6, 999, 888, 777, 666, 555, 444, 333, 222, 0, 0, 0],
            dtype=np.float32,
        ).reshape(4, 2, 2)

        affine = np.diag([2.0, 2.0, 2.0, 1.0])
        node = AsymmetryZscore()
        node.inputs.in_file = make_nifti("map.nii.gz", data=in_data, affine=affine)
        node.inputs.seg_file = make_nifti("seg.nii.gz", data=seg, affine=affine)

        result = node.run()
        out_nii = nib.load(result.outputs.out_file)
        assert np.allclose(out_nii.affine, affine)
        assert out_nii.get_data_dtype() == np.float32

        out = out_nii.get_fdata().ravel()

        # LH 1028 uses RH 2028 ([2, 4, 6]): mean=4.0, std(ddof=1)=2.0
        assert out[0] == pytest.approx((10.0 - 4.0) / 2.0, rel=1e-5)
        assert out[1] == pytest.approx((20.0 - 4.0) / 2.0, rel=1e-5)

        # RH 2028 uses LH 1028 ([10, 20]): mean=15.0, std(ddof=1)=sqrt(50)
        lh_std = np.sqrt(50.0)
        assert out[2] == pytest.approx((2.0 - 15.0) / lh_std, rel=1e-5)
        assert out[3] == pytest.approx((4.0 - 15.0) / lh_std, rel=1e-5)
        assert out[4] == pytest.approx((6.0 - 15.0) / lh_std, rel=1e-5)

        # All non-cortical / unknown / corpus callosum / background voxels are 0
        assert np.all(out[5:] == 0.0)

    def test_zero_voxels_excluded_from_stats_and_partial_fov_safe(
        self, workspace, make_nifti
    ):
        # 1001 vs 2001: 2001 has one 0 (outside FOV) that must be ignored in stats;
        #   valid RH values [2, 4] -> mean=3, std=sqrt(2);
        #   LH 1001 has one 0 voxel (stays 0) and one value 5 -> (5-3)/sqrt(2).
        # 1002 vs 2002: 2002 has only 1 valid voxel -> LH 1002 stays 0.
        # 1003 vs 2003: 2003 has constant values [7, 7] (std=0) -> LH 1003 stays 0.
        seg = np.array(
            [1001, 1001, 2001, 2001, 2001, 1002, 2002, 1003, 2003, 2003, 0, 0],
            dtype=np.int32,
        ).reshape(3, 2, 2)
        in_data = np.array(
            [5.0, 0.0, 2.0, 4.0, 0.0, 9.0, 3.0, 8.0, 7.0, 7.0, 0.0, 0.0],
            dtype=np.float32,
        ).reshape(3, 2, 2)

        node = AsymmetryZscore()
        node.inputs.in_file = make_nifti("map.nii.gz", data=in_data)
        node.inputs.seg_file = make_nifti("seg.nii.gz", data=seg)
        node.inputs.out_file = "az.nii.gz"

        result = node.run()
        out = nib.load(result.outputs.out_file).get_fdata().ravel()

        assert out[0] == pytest.approx((5.0 - 3.0) / np.sqrt(2.0), rel=1e-5)
        assert out[1] == 0.0  # masked/zero input stays 0
        assert out[4] == 0.0  # masked/zero input in 2001 stays 0
        assert out[5] == 0.0  # contra 2002 has < 2 valid voxels
        assert out[6] == 0.0  # contra 1002 has < 2 valid voxels
        assert out[7] == 0.0  # contra 2003 has std == 0
        assert np.isfinite(out).all()

    def test_no_cortex_produces_zero_map(self, workspace, make_nifti):
        seg = np.full((2, 2, 2), 2, dtype=np.int32)
        in_data = np.full((2, 2, 2), 5.0, dtype=np.float32)

        node = AsymmetryZscore()
        node.inputs.in_file = make_nifti("map.nii.gz", data=in_data)
        node.inputs.seg_file = make_nifti("seg.nii.gz", data=seg)
        result = node.run()

        out = nib.load(result.outputs.out_file).get_fdata()
        assert np.all(out == 0.0)


class TestAsymmetryZscoreErrors:
    def test_nan_inside_cortex_raises(self, workspace, make_nifti):
        seg = np.array([1001, 1001, 2001, 2001, 0, 0, 0, 0], dtype=np.int32).reshape(
            2, 2, 2
        )
        in_data = np.array(
            [1.0, np.nan, 2.0, 4.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32
        ).reshape(2, 2, 2)

        node = AsymmetryZscore()
        node.inputs.in_file = make_nifti("map.nii.gz", data=in_data)
        node.inputs.seg_file = make_nifti("seg.nii.gz", data=seg)
        node.inputs.out_file = "az.nii.gz"

        with pytest.raises(RuntimeError, match="Non-finite"):
            node.run()
        assert not os.path.exists(workspace / "az.nii.gz")

    def test_shape_mismatch_raises(self, workspace, make_nifti):
        seg = np.zeros((2, 2, 3), dtype=np.int32)
        in_data = np.zeros((2, 2, 2), dtype=np.float32)

        node = AsymmetryZscore()
        node.inputs.in_file = make_nifti("map.nii.gz", data=in_data)
        node.inputs.seg_file = make_nifti("seg.nii.gz", data=seg)
        node.inputs.out_file = "az.nii.gz"

        with pytest.raises(RuntimeError, match="shape"):
            node.run()
        assert not os.path.exists(workspace / "az.nii.gz")
