"""Heavy checks of the SUBJECTS_DIR reservation against a real recon-all.

The design relies on two recon-all behaviours: a reserved name (marker in
``$SUBJECTS_DIR/.swane``, no subject folder) is accepted by ``recon-all -i``,
while a subject folder created beforehand is refused.
"""

import shutil
import subprocess

import numpy as np
import pytest

from swane.utils.freesurfer_location import marker_owner, reserve_name

pytestmark = [
    pytest.mark.heavy,
    pytest.mark.skipif(shutil.which("recon-all") is None, reason="recon-all missing"),
]


@pytest.fixture
def t1_file(tmp_path):
    import nibabel as nib

    rng = np.random.default_rng(0)
    data = rng.random((64, 64, 64), dtype=np.float32)
    path = tmp_path / "t1.nii.gz"
    nib.save(nib.Nifti1Image(data, np.eye(4)), str(path))
    return str(path)


def _recon_all_import(subjects_dir, name, t1_file):
    return subprocess.run(
        [
            "recon-all",
            "-s",
            name,
            "-sd",
            str(subjects_dir),
            "-i",
            t1_file,
            "-no-isrunning",
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_recon_all_accepts_reserved_name(tmp_path, t1_file):
    subjects_dir = tmp_path / "subjects"
    subjects_dir.mkdir()
    name = reserve_name(str(subjects_dir), "subj_x", "A")

    result = _recon_all_import(subjects_dir, name, t1_file)

    # FreeSurfer 8 goes on past the input import (e.g. SynthStrip) and may fail
    # there on a synthetic volume: only the import of the reserved name matters
    output = result.stdout + result.stderr
    assert "existing subject" not in output, output[-2000:]
    assert (subjects_dir / name / "mri" / "orig" / "001.mgz").is_file()
    assert marker_owner(str(subjects_dir), name) == "A"


def test_recon_all_refuses_precreated_subject_folder(tmp_path, t1_file):
    subjects_dir = tmp_path / "subjects"
    (subjects_dir / "subj_x").mkdir(parents=True)

    result = _recon_all_import(subjects_dir, "subj_x", t1_file)

    assert result.returncode != 0
    assert "existing subject" in result.stdout + result.stderr
