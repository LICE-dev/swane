"""Fake Apple Silicon computers with (parts of) the fsl-metal tools."""

import os
import platform

#: What the SWANe installer adds to $FSLDIR/bin.
SWANE_METAL_TOOLS = ("eddy_metal", "xfibres_gpu", "probtrackx2_gpu", "bedpostx_metal")
#: What fsl-metal's own package adds (it also replaces FSL's bedpostx).
UPSTREAM_METAL_TOOLS = ("eddy_metal", "xfibres_gpu", "probtrackx2_gpu")

METAL_BEDPOSTX = "#!/bin/bash\necho '-------- BedpostX Metal GPU Fast Path -------'\n"
CLASSIC_BEDPOSTX = "#!/bin/bash\necho classic\n"


def set_platform(monkeypatch, system="Darwin", machine="arm64"):
    """Makes this computer look like the given platform."""
    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.setattr(platform, "machine", lambda: machine)


def fake_fsl(
    monkeypatch, root, tools=SWANE_METAL_TOOLS, bedpostx=CLASSIC_BEDPOSTX, nvidia=False
):
    """
    Installs executable stubs of the given tools in a fake FSL and makes it the
    only thing on PATH.

    Returns
    -------
    The path of the fake $FSLDIR/bin.
    """
    bin_dir = root / "fsl" / "bin"
    bin_dir.mkdir(parents=True)
    contents = {name: "#!/bin/bash\n" for name in tools}
    contents["bedpostx"] = bedpostx
    for name, content in contents.items():
        path = bin_dir / name
        path.write_text(content)
        path.chmod(0o755)
    monkeypatch.setenv("FSLDIR", str(bin_dir.parent))
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.setattr("nipype.utils.gpu_count.gpu_count", lambda: int(nvidia))
    return bin_dir


def fake_metal_mac(monkeypatch, root, **kwargs):
    """An Apple Silicon Mac with a fake FSL (see fake_fsl)."""
    set_platform(monkeypatch)
    return fake_fsl(monkeypatch, root, **kwargs)
