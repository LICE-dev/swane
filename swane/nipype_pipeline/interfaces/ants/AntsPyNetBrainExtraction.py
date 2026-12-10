# -*- DISCLAIMER: this file contains code derived from Nipype (https://github.com/nipy/nipype/blob/master/LICENSE)  -*-
import os
from os.path import abspath

from nipype.interfaces.base import (
    traits,
    BaseInterface,
    BaseInterfaceInputSpec,
    TraitedSpec,
    File,
    isdefined,
)

from swane.nipype_pipeline.interfaces.ants import (
    DEFAULT_RANDOM_SEED,
    ITK_THREADS_VAR,
    ants_random_seed,
    thread_env,
)

# antspyx and antspynet are imported lazily inside _run_interface, as in
# AntsN4BiasFieldCorrection, so importing this module never loads tensorflow.


# -*- DISCLAIMER: this class extends a Nipype class (nipype.interfaces.base.BaseInterfaceInputSpec)  -*-
class AntsPyNetBrainExtractionInputSpec(BaseInterfaceInputSpec):
    in_file = File(exists=True, mandatory=True, desc="the input image")
    modality = traits.Str(
        mandatory=True,
        desc="antspynet brain_extraction modality key (e.g. t1, flair, t2, bold)",
    )
    threshold = traits.Float(
        0.5,
        usedefault=True,
        desc="probability threshold for binarizing the brain mask (0-1)",
    )
    out_file = File(desc="the skull-stripped brain image")
    mask_file = File(desc="the binary brain mask")
    # More than one thread can make the output vary slightly run to run
    # (multithreaded ITK and TensorFlow sums are not guaranteed to run in a
    # fixed order). Accepted for speed; the thread count is the user's choice.
    num_threads = traits.Int(nohash=True, desc="number of ITK threads")
    random_seed = traits.Range(
        low=1,
        value=DEFAULT_RANDOM_SEED,
        usedefault=True,
        desc="Seed of the random metric sampling of the ANTs registrations that "
        "antspynet runs for some modalities",
    )


# -*- DISCLAIMER: this class extends a Nipype class (nipype.interfaces.base.TraitedSpec)  -*-
class AntsPyNetBrainExtractionOutputSpec(TraitedSpec):
    out_file = File(desc="the skull-stripped brain image")
    mask_file = File(desc="the binary brain mask")


# -*- DISCLAIMER: this class extends a Nipype class (nipype.interfaces.base.BaseInterface)  -*-
class AntsPyNetBrainExtraction(BaseInterface):
    """
    Skull-strip an image with antspynet deep-learning brain extraction.

    antspynet.brain_extraction returns a probability image in the input grid;
    this interface binarizes it at ``threshold`` (default 0.5), writes the mask, and
    writes the input masked by it as the brain image.
    """

    input_spec = AntsPyNetBrainExtractionInputSpec
    output_spec = AntsPyNetBrainExtractionOutputSpec

    # ITK and TensorFlow cache their thread counts on first use: run each node
    # in a new process so that num_threads is honoured (see
    # MonitoredMultiProcPlugin).
    fresh_process = True

    THREAD_ENV_VARS = (
        ITK_THREADS_VAR,
        "TF_NUM_INTRAOP_THREADS",
        "TF_NUM_INTEROP_THREADS",
        "OMP_NUM_THREADS",
    )

    def _run_interface(self, runtime):
        with thread_env(self.inputs.num_threads, self.THREAD_ENV_VARS):
            import ants
            import antspynet
            from ants.core.ants_image import ANTsImage
            from swane.utils.antspynet_weights import pin_antsxnet_cache_dir

            # Read the weights from where the pre-fetch put them, whatever
            # antspynet's own default is.
            pin_antsxnet_cache_dir()
            out_file = self._gen_outfilename()
            img = ants.image_read(self.inputs.in_file, pixeltype="float")

            # The network inference draws no random numbers; the only random
            # step is the metric sampling of the ANTs registrations antspynet
            # runs for some modalities. Accepted behavior: with antspyx 0.6.1
            # (Intel macOS, no ants.config) the seed cannot reach those
            # registrations, which run unseeded.
            with ants_random_seed(self.inputs.random_seed):
                prob = antspynet.brain_extraction(img, modality=self.inputs.modality)

            if not isinstance(prob, ANTsImage):
                raise TypeError(
                    "antspynet.brain_extraction returned %s, not a probability "
                    "ANTsImage; modality %r is unsupported by this interface"
                    % (type(prob).__name__, self.inputs.modality)
                )

            mask = prob.new_image_like(
                (prob.numpy() >= self.inputs.threshold).astype("float32")
            )
            # An empty binary mask must fail loudly BEFORE GetLargestComponent:
            # ants.iMath("GetLargestComponent") turns an all-zero image into a FULL
            # one, which would silently pass the whole head off as "brain". This is
            # reachable through the antspynet_thr preference (a threshold near 1) or
            # a modality/image mismatch producing uniformly low probabilities.
            if mask.numpy().sum() == 0:
                raise ValueError(
                    "antspynet brain_extraction produced an empty mask at threshold "
                    "%s for modality %r" % (self.inputs.threshold, self.inputs.modality)
                )
            # Drop detached false positives (orbital/nasal); some models emit them.
            mask = ants.iMath(mask, "GetLargestComponent")

            if isdefined(self.inputs.mask_file):
                ants.image_write(mask, abspath(self.inputs.mask_file))

            ants.image_write(img * mask, out_file)

        return runtime

    def _gen_outfilename(self):
        out_file = self.inputs.out_file
        if not isdefined(out_file) and isdefined(self.inputs.in_file):
            out_file = "brain_" + os.path.basename(self.inputs.in_file)
        return abspath(out_file)

    def _list_outputs(self):
        outputs = self.output_spec().get()
        outputs["out_file"] = self._gen_outfilename()
        if isdefined(self.inputs.mask_file):
            outputs["mask_file"] = abspath(self.inputs.mask_file)
        return outputs
