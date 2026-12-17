# -*- DISCLAIMER: this file contains code derived from Nipype (https://github.com/nipy/nipype/blob/master/LICENSE)  -*-
import tempfile
from contextlib import contextmanager
from os.path import abspath

from nipype.interfaces.base import (
    traits,
    BaseInterface,
    BaseInterfaceInputSpec,
    TraitedSpec,
    File,
    OutputMultiPath,
    isdefined,
)

from swane.nipype_pipeline.interfaces.ants import match_mask_geometry, thread_env

# antspyx is imported lazily inside _run_interface, as in AntsN4BiasFieldCorrection.


@contextmanager
def _temp_files_in(directory):
    """Point ``tempfile`` at a new folder inside ``directory``; remove it on exit.

    ``ants.atropos`` (antspyx 0.6.3) has no output prefix: it writes its
    posteriors under a ``tempfile.mktemp`` prefix, so in the system temp dir,
    and never removes them. The folder is removed even when Atropos fails, and
    ``tempfile.tempdir`` is restored, so nothing leaks into the calling process
    when the node does not run in a fresh one.
    """
    previous = tempfile.tempdir
    with tempfile.TemporaryDirectory(dir=directory, prefix="atropos_tmp_") as tmp:
        tempfile.tempdir = tmp
        try:
            yield tmp
        finally:
            tempfile.tempdir = previous


# -*- DISCLAIMER: this class extends a Nipype class (nipype.interfaces.base.BaseInterfaceInputSpec)  -*-
class AntsAtroposInputSpec(BaseInterfaceInputSpec):
    in_file = File(exists=True, mandatory=True, desc="the input (skull-stripped) image")
    mask_file = File(exists=True, desc="brain mask; if unset, in_file > 0 is used")
    number_classes = traits.Int(
        3, usedefault=True, desc="number of tissue classes (K-means initialization)"
    )
    mrf_smoothing = traits.Float(
        0.0, usedefault=True, desc="MRF smoothing factor (beta); 0 disables MRF"
    )
    mrf_radius = traits.Int(
        1, usedefault=True, desc="isotropic MRF neighborhood radius"
    )
    iterations = traits.Int(
        10, usedefault=True, desc="maximum EM iterations (convergence threshold 0)"
    )
    # More than one thread can make the output vary slightly run to run
    # (multithreaded ITK sums are not guaranteed to run in a fixed order).
    # Accepted for speed; the thread count is the user's choice.
    num_threads = traits.Int(nohash=True, desc="number of ITK threads")


# -*- DISCLAIMER: this class extends a Nipype class (nipype.interfaces.base.TraitedSpec)  -*-
class AntsAtroposOutputSpec(TraitedSpec):
    partial_volume_files = OutputMultiPath(
        File(exists=True),
        desc="per-class posterior probability maps, ascending intensity order "
        "[CSF, GM, WM] (matches FSL FAST partial_volume_files)",
    )
    tissue_class_map = File(exists=True, desc="hard segmentation label image")


# -*- DISCLAIMER: this class extends a Nipype class (nipype.interfaces.base.BaseInterface)  -*-
class AntsAtropos(BaseInterface):
    """
    Finite-mixture tissue segmentation via antspyx ``ants.atropos``.

    K-means initialization with no priors, so classes are ordered by ascending
    mean intensity (CSF, GM, WM on a T1) -- the same ordering FSL FAST produces
    for its partial-volume files.

    """

    input_spec = AntsAtroposInputSpec
    output_spec = AntsAtroposOutputSpec

    # ITK caches its thread count on first use: run each node in a new process
    # so that num_threads is honoured (see MonitoredMultiProcPlugin).
    fresh_process = True

    def _init_string(self):
        return "Kmeans[%d]" % self.inputs.number_classes

    def _mrf_string(self):
        r = self.inputs.mrf_radius
        return "[%g,%dx%dx%d]" % (self.inputs.mrf_smoothing, r, r, r)

    def _convergence_string(self):
        return "[%d,0]" % self.inputs.iterations

    def _posterior_names(self):
        return [
            abspath("atropos_pve_%d.nii.gz" % k)
            for k in range(self.inputs.number_classes)
        ]

    def _seg_name(self):
        return abspath("atropos_seg.nii.gz")

    def _run_interface(self, runtime):
        with thread_env(self.inputs.num_threads):
            import ants

            img = ants.image_read(self.inputs.in_file, pixeltype="float")

            if isdefined(self.inputs.mask_file):
                mask = ants.image_read(self.inputs.mask_file)
                mask = (mask > 0).clone("float")
                # geometry-coherence guard, shared with AntsN4BiasFieldCorrection
                mask = match_mask_geometry(img, mask)
            else:
                mask = (img > 0).clone("float")

            # the probability maps are read into memory before the folder goes
            with _temp_files_in(runtime.cwd):
                res = ants.atropos(
                    a=img,
                    x=mask,
                    i=self._init_string(),
                    m=self._mrf_string(),
                    c=self._convergence_string(),
                    # Atropos defaults to a clock-seeded random number generator
                    # (--use-random-seed 1), used by the MRF update when
                    # mrf_smoothing > 0; 0 uses its constant seed, so the same
                    # input gives the same segmentation.
                    r=0,
                )

        probs = res["probabilityimages"]
        if len(probs) != self.inputs.number_classes:
            raise RuntimeError(
                f"expected {self.inputs.number_classes} probability images, "
                f"got {len(probs)}"
            )
        for prob, path in zip(probs, self._posterior_names()):
            ants.image_write(prob, path)
        ants.image_write(res["segmentation"], self._seg_name())

        return runtime

    def _list_outputs(self):
        outputs = self.output_spec().get()
        outputs["partial_volume_files"] = self._posterior_names()
        outputs["tissue_class_map"] = self._seg_name()
        return outputs
