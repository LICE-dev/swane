"""Regression tests for the aparc+aseg selection from the ReconAll output.

nipype's ``ReconAll.aparc_aseg`` is the glob ``mri/aparc*aseg.mgz``: it matches
``aparc+aseg.mgz`` but also ``aparc.a2009s+aseg.mgz`` and
``aparc.DKTatlas+aseg.mgz``, in unsorted filesystem order (a single match is
returned as a plain string). SWANe must always pick ``aparc+aseg.mgz``.
"""

import itertools

import pytest

from swane.nipype_pipeline.interfaces.utils import select_aparc_aseg

MRI = "/subjects/sub/mri"
DKT = f"{MRI}/aparc.DKTatlas+aseg.mgz"
DESTRIEUX = f"{MRI}/aparc.a2009s+aseg.mgz"
DESIKAN = f"{MRI}/aparc+aseg.mgz"


@pytest.mark.parametrize(
    "order", list(itertools.permutations([DKT, DESTRIEUX, DESIKAN]))
)
def test_picks_aparc_aseg_whatever_the_glob_order(order):
    assert select_aparc_aseg(list(order)) == DESIKAN


def test_single_file_returned_as_string_is_not_indexed():
    assert select_aparc_aseg(DESIKAN) == DESIKAN


def test_single_element_list():
    assert select_aparc_aseg([DESIKAN]) == DESIKAN


def test_missing_aparc_aseg_raises_instead_of_picking_another_parcellation():
    with pytest.raises(FileNotFoundError):
        select_aparc_aseg([DKT, DESTRIEUX])
    with pytest.raises(FileNotFoundError):
        select_aparc_aseg(DKT)
