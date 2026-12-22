# -*- DISCLAIMER: this file extends a class of Nipype (https://github.com/nipy/nipype/blob/master/LICENSE)  -*-

from nipype.interfaces.base import isdefined
from nipype.interfaces.fsl import BEDPOSTX5

from swane.utils.fsl_metal import bedpostx_command
from swane.utils.ResourceManager import ResourceManager


# -*- DISCLAIMER: this class extends a Nipype class (nipype.interfaces.fsl.BEDPOSTX5)  -*-
class CustomBEDPOSTX5(BEDPOSTX5):
    """
    BEDPOSTX5 that runs fsl-metal's bedpostx when use_gpu is set on an Apple
    Silicon Mac with the fsl-metal tools. Anywhere else it is Nipype's one.

    """

    def _use_metal(self):
        return (
            isdefined(self.inputs.use_gpu)
            and self.inputs.use_gpu
            and ResourceManager.is_metal()
        )

    def _cuda_update(self):
        super()._cuda_update()
        if self._use_metal():
            self._cmd = bedpostx_command()
            self.inputs.num_threads = 1

    def _num_threads_update(self):
        if self._use_metal():
            # One process runs the whole volume on the GPU
            self.inputs.num_threads = 1
        super()._num_threads_update()
