"""Unit tests for :mod:`swane.utils.freesurfer_location`."""

import os
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from swane.utils.freesurfer_location import (
    RESERVATION_DIR,
    FreesurferLocation,
    clear_location,
    get_swane_id,
    is_usable_subjects_dir,
    marker_owner,
    recorded_location,
    release,
    reserve_name,
    save_location,
)


@pytest.fixture
def sd(tmp_path):
    path = tmp_path / "subjects"
    path.mkdir()
    return str(path)


def _marker(sd, name):
    return os.path.join(sd, RESERVATION_DIR, name + ".json")


def test_reserve_free_name_creates_marker_only(sd):
    assert reserve_name(sd, "subj_12", "A") == "subj_12"
    assert marker_owner(sd, "subj_12") == "A"
    assert not os.path.exists(os.path.join(sd, "subj_12"))


def test_reserve_own_marker_is_reused(sd):
    assert reserve_name(sd, "subj_12", "A") == "subj_12"
    assert reserve_name(sd, "subj_12", "A") == "subj_12"


def test_reserve_foreign_marker_takes_suffix(sd):
    assert reserve_name(sd, "subj_12", "A") == "subj_12"
    assert reserve_name(sd, "subj_12", "B") == "subj_12_2"
    assert reserve_name(sd, "subj_12", "C") == "subj_12_3"
    assert marker_owner(sd, "subj_12") == "A"
    assert marker_owner(sd, "subj_12_2") == "B"


def test_reserve_unmarked_existing_folder_is_foreign(sd):
    os.mkdir(os.path.join(sd, "subj_12"))
    assert reserve_name(sd, "subj_12", "A") == "subj_12_2"
    assert marker_owner(sd, "subj_12") is None
    assert not os.path.exists(_marker(sd, "subj_12"))


def test_reserve_is_exclusive(sd):
    with ThreadPoolExecutor(2) as pool:
        names = list(pool.map(lambda owner: reserve_name(sd, "subj_1", owner), "AB"))
    assert sorted(names) == ["subj_1", "subj_1_2"]


def test_marker_owner_missing_is_none(sd):
    assert marker_owner(sd, "nobody") is None


def test_marker_owner_malformed_is_none(sd):
    os.makedirs(os.path.join(sd, RESERVATION_DIR))
    with open(_marker(sd, "subj_12"), "w") as handle:
        handle.write("{")
    assert marker_owner(sd, "subj_12") is None


def test_release_own_deletes_folder_and_marker(sd):
    name = reserve_name(sd, "subj_12", "A")
    os.makedirs(os.path.join(sd, name, "mri"))
    assert release(FreesurferLocation(sd, name), "A") is True
    assert not os.path.exists(os.path.join(sd, name))
    assert not os.path.exists(_marker(sd, name))


def test_release_foreign_touches_nothing(sd):
    name = reserve_name(sd, "subj_12", "B")
    os.makedirs(os.path.join(sd, name, "mri"))
    assert release(FreesurferLocation(sd, name), "A") is False
    assert os.path.isdir(os.path.join(sd, name, "mri"))
    assert marker_owner(sd, name) == "B"


def test_release_unmarked_touches_nothing(sd):
    os.makedirs(os.path.join(sd, "bert", "mri"))
    assert release(FreesurferLocation(sd, "bert"), "A") is False
    assert os.path.isdir(os.path.join(sd, "bert", "mri"))


def test_location_path(sd):
    assert FreesurferLocation(sd, "subj_12").path == os.path.join(sd, "subj_12")


def test_record_roundtrip_and_clear_keeps_id(tmp_path):
    folder = str(tmp_path / "subj")
    os.mkdir(folder)
    swane_id = get_swane_id(folder)
    assert swane_id and get_swane_id(folder) == swane_id
    assert recorded_location(folder) is None

    location = FreesurferLocation(str(tmp_path / "sd"), "subj_12")
    save_location(folder, location)
    assert recorded_location(folder) == location

    clear_location(folder)
    assert recorded_location(folder) is None
    assert get_swane_id(folder) == swane_id


def test_malformed_record_reads_as_empty(tmp_path):
    from swane.utils.freesurfer_location import RECORD_FILE

    with open(tmp_path / RECORD_FILE, "w") as handle:
        handle.write("not json")
    assert recorded_location(str(tmp_path)) is None
    assert get_swane_id(str(tmp_path))


def test_is_usable_subjects_dir(tmp_path):
    assert is_usable_subjects_dir(None) is False
    assert is_usable_subjects_dir("") is False
    assert is_usable_subjects_dir(str(tmp_path / "missing")) is False
    assert is_usable_subjects_dir(str(tmp_path)) is True


@pytest.mark.skipif(
    sys.platform == "win32" or getattr(os, "geteuid", lambda: 1)() == 0,
    reason="POSIX permissions, not as root",
)
def test_read_only_subjects_dir_is_not_usable(tmp_path):
    read_only = tmp_path / "ro"
    read_only.mkdir()
    read_only.chmod(0o500)
    try:
        assert is_usable_subjects_dir(str(read_only)) is False
    finally:
        read_only.chmod(0o700)
