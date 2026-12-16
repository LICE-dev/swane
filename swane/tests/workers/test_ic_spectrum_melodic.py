"""
Heavy test pinning the row -> Hz mapping of MELODIC's power spectrum file
(``melodic_FTmix``) used by ``ftmix_frequencies`` in
``workers/slicer_script_result.py``.

MELODIC is treated as a black box: it decomposes synthetic data holding a
sinusoid of known frequency, and the peak of the matching component's
spectrum must fall on the row whose frequency ``ftmix_frequencies`` gives.
Synthetic data only.
"""

import importlib.util
import os
import subprocess
import sys

import nibabel as nib
import numpy as np
import pytest

from swane.tests.workers.test_ic_mix_discovery import MODULE_PATH, _fake_module

pytestmark = [pytest.mark.heavy, pytest.mark.requires_fsl]

TR = 2.0


@pytest.fixture
def slicer_mod(monkeypatch):
    for name in ("slicer", "vtk", "qt"):
        monkeypatch.setitem(sys.modules, name, _fake_module(name))
    spec = importlib.util.spec_from_file_location(
        "swane_slicer_result_spectrum_test", MODULE_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_melodic(work_dir, n_volumes, frequency):
    rng = np.random.default_rng(0)
    shape = (12, 12, 12)
    times = np.arange(n_volumes) * TR
    signal = np.sin(2 * np.pi * frequency * times)
    data = 100 + rng.normal(0, 1, shape + (n_volumes,))
    data[3:7, 3:7, 3:7] += 3 * signal
    # a second, unrelated source so MELODIC has more than one component
    data[7:11, 7:11, 7:11] += 3 * np.sign(np.sin(2 * np.pi * 0.013 * times + 1))

    image = nib.Nifti1Image(data.astype(np.float32), np.eye(4))
    image.header.set_xyzt_units("mm", "sec")
    image.header["pixdim"][4] = TR
    in_file = os.path.join(work_dir, "in.nii.gz")
    mask_file = os.path.join(work_dir, "mask.nii.gz")
    nib.save(image, in_file)
    nib.save(nib.Nifti1Image(np.ones(shape, np.uint8), np.eye(4)), mask_file)
    out_dir = os.path.join(work_dir, "melodic")
    subprocess.run(
        [
            "melodic",
            "-i",
            in_file,
            "-m",
            mask_file,
            "--tr=%s" % TR,
            "--nobet",
            "--seed=1",
            "-d",
            "3",
            "-o",
            out_dir,
        ],
        check=True,
        capture_output=True,
    )
    mix = np.loadtxt(os.path.join(out_dir, "melodic_mix"), ndmin=2)
    ftmix = np.loadtxt(os.path.join(out_dir, "melodic_FTmix"), ndmin=2)
    ic = int(
        np.argmax(
            [abs(np.corrcoef(mix[:, i], signal)[0, 1]) for i in range(mix.shape[1])]
        )
    )
    return ftmix[:, ic]


@pytest.mark.parametrize(
    "n_volumes, cycles",
    [(150, 10), (150, 23), (151, 37), (151, 75), (101, 50)],
)
def test_ftmix_peak_matches_injected_frequency(slicer_mod, tmp_path, n_volumes, cycles):
    frequency = cycles / (n_volumes * TR)
    spectrum = _run_melodic(str(tmp_path), n_volumes, frequency)

    assert len(spectrum) == (n_volumes + 1) // 2
    frequencies = slicer_mod.ftmix_frequencies(len(spectrum), TR)
    peak = frequencies[int(np.argmax(spectrum))]
    # within one bin of the injected frequency...
    assert abs(peak - frequency) <= 1 / (2 * len(spectrum) * TR)
    # ...and, when it lies exactly on a row (even N), on that very row
    if n_volumes % 2 == 0:
        assert peak == pytest.approx(frequency)
