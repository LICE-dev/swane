"""
Detection of the fsl-metal tools: Metal GPU ports of FSL tools for Apple
Silicon (https://github.com/neurolabusc/fsl-metal), run as external commands.

They reach an FSL either from the SWANe installer, which adds them next to
FSL's own tools (its bedpostx becomes ``bedpostx_metal``), or from fsl-metal's
own package, which replaces FSL's ``bedpostx`` itself.

Imported at GUI startup: do not import Nipype here.
"""

import os
import shutil

from swane.utils.platform_and_tools_utils import is_apple_silicon, is_command_available

#: Text of fsl-metal's bedpostx that FSL's own one does not have (the same
#: marker as fsl_metal_upstream_present in installer/install_swane.sh).
_METAL_BEDPOSTX_MARKER = b"Metal GPU Fast Path"


def _fsl_bin(name: str) -> str | None:
    """Returns the path of $FSLDIR/bin/NAME, None if FSLDIR is not set."""
    fsldir = os.environ.get("FSLDIR")
    return os.path.join(fsldir, "bin", name) if fsldir else None


def bedpostx_command() -> str | None:
    """
    Returns the command that runs fsl-metal's bedpostx, None if there is none.
    """
    if is_command_available("bedpostx_metal"):
        return "bedpostx_metal"
    path = _fsl_bin("bedpostx")
    if path is None or not is_command_available("bedpostx"):
        return None
    try:
        with open(path, "rb") as script:
            is_metal = _METAL_BEDPOSTX_MARKER in script.read()
    except OSError:
        return None
    return "bedpostx" if is_metal else None


def is_fsl_metal() -> bool:
    """
    Check if every fsl-metal tool SWANe runs is installed on this Apple Silicon
    Mac. A partial installation is not used at all.
    """
    if not is_apple_silicon():
        return False
    # bedpostx runs $FSLDIR/bin/xfibres_gpu, and without it silently falls back
    # to the CPU
    xfibres = _fsl_bin("xfibres_gpu")
    return (
        xfibres is not None
        and shutil.which(xfibres) is not None
        and is_command_available("eddy_metal")
        and is_command_available("probtrackx2_gpu")
        and bedpostx_command() is not None
    )
