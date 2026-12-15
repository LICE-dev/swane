"""
Where a subject's recon-all output lives, and who owns it.

By default recon-all writes ``<subject folder>/FS``. When the user opts in,
it writes ``$SUBJECTS_DIR/<name>`` instead, a folder that other SWANe
subjects (from other working directories or instances) and manual FreeSurfer
runs may share. Two pieces make that safe:

- the **subject record**, ``<subject folder>/freesurfer_location.json``: the
  SWANe subject id (a uuid) and, once decided, the FreeSurfer location;
- the **reservation marker**, ``$SUBJECTS_DIR/.swane/<name>.json``: the id of
  the SWANe subject that owns ``<name>``. It lives outside the FreeSurfer
  subject folder because ``recon-all -i`` refuses a subject folder that
  already exists, and it is created exclusively (``O_CREAT | O_EXCL``) so that
  two subjects can never reserve the same name.

SWANe resumes or deletes a FreeSurfer folder in ``$SUBJECTS_DIR`` only when
its marker carries the subject's own id.
"""

import json
import os
import shutil
import tempfile
import uuid
from dataclasses import dataclass

RESERVATION_DIR = ".swane"
RECORD_FILE = "freesurfer_location.json"

_ID_KEY = "swane_id"
_SUBJECTS_DIR_KEY = "subjects_dir"
_SUBJECT_ID_KEY = "subject_id"


@dataclass(frozen=True)
class FreesurferLocation:
    """A FreeSurfer subject: its ``SUBJECTS_DIR`` and its subject id."""

    subjects_dir: str
    subject_id: str

    @property
    def path(self) -> str:
        return os.path.join(self.subjects_dir, self.subject_id)


def is_usable_subjects_dir(path: str | None) -> bool:
    """
    Returns
    -------
    True if path is an existing directory where new subjects can be written
    """
    return bool(path) and os.path.isdir(path) and os.access(path, os.W_OK | os.X_OK)


def _marker_path(subjects_dir: str, name: str) -> str:
    return os.path.join(subjects_dir, RESERVATION_DIR, name + ".json")


def marker_owner(subjects_dir: str, name: str) -> str | None:
    """
    Returns
    -------
    The SWANe subject id that reserved name, or None if the marker is missing,
    unreadable or malformed
    """
    try:
        with open(_marker_path(subjects_dir, name), encoding="utf-8") as handle:
            owner = json.load(handle).get(_ID_KEY)
    except (OSError, ValueError, AttributeError):
        return None
    return owner if isinstance(owner, str) and owner else None


def reserve_name(subjects_dir: str, base_name: str, owner_id: str) -> str:
    """
    Reserve a FreeSurfer subject name in subjects_dir for owner_id.

    Tries base_name, then base_name_2, base_name_3, ... A name already
    reserved by owner_id is returned as is; a name reserved by another id, or
    an existing folder without a marker, is skipped.

    Returns
    -------
    The reserved name. Its folder does not exist unless owner_id created it
    """
    os.makedirs(os.path.join(subjects_dir, RESERVATION_DIR), exist_ok=True)
    index = 1
    while True:
        name = base_name if index == 1 else "%s_%d" % (base_name, index)
        index += 1
        marker = _marker_path(subjects_dir, name)
        try:
            fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            if marker_owner(subjects_dir, name) == owner_id:
                return name
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump({_ID_KEY: owner_id}, handle)
        if os.path.lexists(os.path.join(subjects_dir, name)):
            # A FreeSurfer subject SWANe did not create: leave it alone
            os.remove(marker)
            continue
        return name


def release(location: FreesurferLocation, owner_id: str) -> bool:
    """
    Delete a FreeSurfer subject folder and its reservation, only if owned.

    Returns
    -------
    True if the folder belonged to owner_id and was deleted, False if nothing
    was touched
    """
    if marker_owner(location.subjects_dir, location.subject_id) != owner_id:
        return False
    shutil.rmtree(location.path, ignore_errors=True)
    try:
        os.remove(_marker_path(location.subjects_dir, location.subject_id))
    except FileNotFoundError:
        pass
    return True


def _record_path(subject_folder: str) -> str:
    return os.path.join(subject_folder, RECORD_FILE)


def _load_record(subject_folder: str) -> dict:
    try:
        with open(_record_path(subject_folder), encoding="utf-8") as handle:
            record = json.load(handle)
    except (OSError, ValueError):
        return {}
    return record if isinstance(record, dict) else {}


def _save_record(subject_folder: str, record: dict):
    fd, tmp_path = tempfile.mkstemp(dir=subject_folder, prefix=".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2)
        os.replace(tmp_path, _record_path(subject_folder))
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def get_swane_id(subject_folder: str) -> str:
    """
    Returns
    -------
    The SWANe subject id, generated and saved on first need
    """
    record = _load_record(subject_folder)
    swane_id = record.get(_ID_KEY)
    if not isinstance(swane_id, str) or not swane_id:
        swane_id = uuid.uuid4().hex
        record[_ID_KEY] = swane_id
        _save_record(subject_folder, record)
    return swane_id


def recorded_location(subject_folder: str) -> FreesurferLocation | None:
    """
    Returns
    -------
    The FreeSurfer location recorded for the subject, or None
    """
    record = _load_record(subject_folder)
    subjects_dir = record.get(_SUBJECTS_DIR_KEY)
    subject_id = record.get(_SUBJECT_ID_KEY)
    if not isinstance(subjects_dir, str) or not isinstance(subject_id, str):
        return None
    if not subjects_dir or not subject_id:
        return None
    return FreesurferLocation(subjects_dir, subject_id)


def save_location(subject_folder: str, location: FreesurferLocation):
    """Record the FreeSurfer location of the subject (the id is kept)."""
    record = _load_record(subject_folder)
    record.setdefault(_ID_KEY, uuid.uuid4().hex)
    record[_SUBJECTS_DIR_KEY] = os.path.abspath(location.subjects_dir)
    record[_SUBJECT_ID_KEY] = location.subject_id
    _save_record(subject_folder, record)


def clear_location(subject_folder: str):
    """Forget the recorded FreeSurfer location, keeping the subject id."""
    record = _load_record(subject_folder)
    if _SUBJECTS_DIR_KEY in record or _SUBJECT_ID_KEY in record:
        record.pop(_SUBJECTS_DIR_KEY, None)
        record.pop(_SUBJECT_ID_KEY, None)
        _save_record(subject_folder, record)
