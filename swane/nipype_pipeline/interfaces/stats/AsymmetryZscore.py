# -*- DISCLAIMER: this file contains code derived from Nipype (https://github.com/nipy/nipype/blob/master/LICENSE)  -*-

import os
from os.path import abspath

import nibabel as nib
import numpy as np
from nipype.interfaces.base import (
    BaseInterface,
    BaseInterfaceInputSpec,
    File,
    TraitedSpec,
    isdefined,
)

# FreeSurfer Desikan-Killiany cortical labels in aparc+aseg (ctx-lh-*: 1001..1035,
# excluding 1000 ctx-lh-unknown and 1004 ctx-lh-corpuscallosum); right hemisphere
# homologs are offset by +1000 (2001..2035, excluding 2004).
LH_CORTEX_LABELS = tuple(label for label in range(1001, 1036) if label != 1004)


# -*- DISCLAIMER: this class extends a Nipype class (nipype.interfaces.base.BaseInterfaceInputSpec)  -*-
class AsymmetryZscoreInputSpec(BaseInterfaceInputSpec):
    in_file = File(
        exists=True,
        mandatory=True,
        desc="the functional map in reference space",
    )
    seg_file = File(
        exists=True,
        mandatory=True,
        desc="the FreeSurfer aparc+aseg segmentation in reference space",
    )
    out_file = File(desc="the output asymmetry z-score image")


# -*- DISCLAIMER: this class extends a Nipype class (nipype.interfaces.base.TraitedSpec)  -*-
class AsymmetryZscoreOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc="the output asymmetry z-score image")


# -*- DISCLAIMER: this class extends a Nipype class (nipype.interfaces.base.BaseInterface)  -*-
class AsymmetryZscore(BaseInterface):
    """
    Calculate a cortical parcel-wise contralateral z-score map.

    Non-cortical labels in ``seg_file`` are excluded (set to zero). Each
    non-zero cortical voxel in a Desikan-Killiany gyrus is standardized using the
    mean and sample standard deviation (``ddof=1``) of the non-zero voxels in
    the homologous contralateral gyrus.
    """

    input_spec = AsymmetryZscoreInputSpec
    output_spec = AsymmetryZscoreOutputSpec

    def _run_interface(self, runtime):
        out_file = self._gen_outfilename()

        in_nii = nib.load(self.inputs.in_file)
        in_data = in_nii.get_fdata(dtype=np.float32)

        seg_nii = nib.load(self.inputs.seg_file)
        seg_data = np.rint(seg_nii.get_fdata()).astype(np.int32)

        if in_data.shape != seg_data.shape:
            raise RuntimeError(
                "Input image shape %s does not match segmentation shape %s"
                % (in_data.shape, seg_data.shape)
            )

        out_data = np.zeros(in_data.shape, dtype=np.float32)

        cortex_mask = ((seg_data >= 1001) & (seg_data <= 1035) & (seg_data != 1004)) | (
            (seg_data >= 2001) & (seg_data <= 2035) & (seg_data != 2004)
        )

        if cortex_mask.any():
            seg_cortex = seg_data[cortex_mask]
            in_cortex = in_data[cortex_mask]

            if not np.all(np.isfinite(in_cortex)):
                raise RuntimeError(
                    "Non-finite values (NaN or infinite) in cortical voxels of the input image"
                )

            out_cortex = np.zeros(in_cortex.shape, dtype=np.float32)
            nonzero_cortex = in_cortex != 0

            for lh_label in LH_CORTEX_LABELS:
                rh_label = lh_label + 1000
                for ipsi_label, contra_label in (
                    (lh_label, rh_label),
                    (rh_label, lh_label),
                ):
                    ipsi_mask = (seg_cortex == ipsi_label) & nonzero_cortex
                    if not ipsi_mask.any():
                        continue
                    contra_vals = in_cortex[
                        (seg_cortex == contra_label) & nonzero_cortex
                    ]
                    if contra_vals.size < 2:
                        continue
                    mean = contra_vals.mean(dtype=np.float64)
                    std = contra_vals.std(ddof=1, dtype=np.float64)
                    if not (np.isfinite(mean) and np.isfinite(std)) or std == 0:
                        continue
                    out_cortex[ipsi_mask] = (
                        (in_cortex[ipsi_mask] - mean) / std
                    ).astype(np.float32)

            out_data[cortex_mask] = out_cortex

        # preserve exactly the input image space; set_data_dtype clears any
        # residual scaling so values are not re-scaled on write
        hdr = in_nii.header.copy()
        hdr.set_data_dtype(np.float32)
        nib.save(nib.Nifti1Image(out_data, in_nii.affine, hdr), out_file)

        return runtime

    def _gen_outfilename(self):
        out_file = self.inputs.out_file
        if not isdefined(out_file) and isdefined(self.inputs.in_file):
            out_file = "asymmetry_zscore_" + os.path.basename(self.inputs.in_file)
        return abspath(out_file)

    def _list_outputs(self):
        outputs = self.output_spec().get()
        outputs["out_file"] = self._gen_outfilename()
        return outputs
