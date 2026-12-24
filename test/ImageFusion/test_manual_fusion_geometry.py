"""Manual fusion geometry without the GUI (#163): the voxel-to-patient matrix, the frames, C and U, the refusals,
the saved-session tag and the imageFusion.json setting. The end-to-end contracts are in
test_manual_fusion_geometry_end_to_end.py."""

import json

import numpy as np
import pytest
from pydicom.dataset import Dataset

from src.Model import ManualFusionGeometry as geometry
from src.Model.ImageFusionSettings import (
    ManualTrueRelationSettingError,
    read_manual_true_relation,
    stored_manual_true_relation,
)

AXIAL = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]


def _slices(iop, positions, spacing=(0.5, 0.75)) -> list[Dataset]:
    slices = []
    for position in positions:
        ds = Dataset()
        ds.ImageOrientationPatient = list(iop)
        ds.ImagePositionPatient = list(position)
        ds.PixelSpacing = list(spacing)
        slices.append(ds)
    return slices


def _descending(n: int, step: float = 3.0) -> list[tuple[float, float, float]]:
    """An axial stack as image_stack_sort orders it: superior first."""
    return [(10.0, 20.0, 30.0 - k * step) for k in range(n)]


def test_the_matrix_takes_its_axes_from_the_tags() -> None:
    """Contract: column axis = IOP row vector x column spacing, row axis = IOP column vector x row spacing."""
    m = geometry.voxel_to_lps(_slices(AXIAL, _descending(4)), single_slice_mm=9.0)
    assert np.allclose(m[:3, 0], (0.75, 0, 0)) and np.allclose(m[:3, 1], (0, 0.5, 0))
    assert np.allclose(m[:3, 2], (0, 0, -3.0)) and np.allclose(m[:3, 3], (10, 20, 30))


@pytest.mark.parametrize("n", [1, 2])
def test_one_and_two_slices_give_a_slice_axis(n) -> None:
    """Boundary: n - 1 = 0 uses the thickness along -(row x column); n - 1 = 1 uses the one step."""
    m = geometry.voxel_to_lps(_slices(AXIAL, _descending(n)), single_slice_mm=9.0)
    assert np.allclose(m[:3, 2], (0, 0, -9.0) if n == 1 else (0, 0, -3.0))


def test_no_slices_is_refused() -> None:
    with pytest.raises(geometry.SeriesGeometryError, match="no slices"):
        geometry.voxel_to_lps([], single_slice_mm=1.0)


def test_slices_at_one_position_are_refused() -> None:
    """Boundary: a stack whose first and last slice coincide has no slice axis; never divide by zero."""
    with pytest.raises(geometry.SeriesGeometryError, match="same ImagePositionPatient"):
        geometry.voxel_to_lps(_slices(AXIAL, [(0, 0, 0), (0, 0, 0)]), single_slice_mm=1.0)


def test_a_tilted_stack_has_an_orthonormal_frame() -> None:
    """Contract: an IPP step with an in-plane component (gantry tilt) still gives a rigid frame along the normal."""
    m = geometry.voxel_to_lps(_slices(AXIAL, [(0, 0, 0), (0, 1.0, -3.0)]), single_slice_mm=1.0)
    axes = geometry.orthonormal_axes(m)
    assert np.allclose(axes.T @ axes, np.eye(3)) and np.allclose(axes[:, 2], (0, 0, -1))


def test_iop_vectors_that_are_not_orthogonal_are_refused() -> None:
    m = geometry.voxel_to_lps(_slices([1, 0, 0, 0.1, 0.995, 0], _descending(2)), single_slice_mm=1.0)
    with pytest.raises(geometry.SeriesGeometryError, match="not orthogonal"):
        geometry.orthonormal_axes(m)


def test_slices_advancing_within_the_plane_are_refused() -> None:
    m = geometry.voxel_to_lps(_slices(AXIAL, [(0, 0, 0), (2.0, 0, 0)]), single_slice_mm=1.0)
    with pytest.raises(geometry.SeriesGeometryError, match="within the image plane"):
        geometry.orthonormal_axes(m)


def test_aligning_the_first_voxels_maps_voxel_to_voxel() -> None:
    """Contract: C sends fixed voxel 0 to moving voxel 0, and fixed voxel axes onto moving ones, rigidly."""
    fixed = geometry.voxel_to_lps(_slices(AXIAL, _descending(3)), single_slice_mm=1.0)
    reversed_rows = [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0]  # normal flips, so image_stack_sort stacks inferior first
    moving = geometry.voxel_to_lps(_slices(reversed_rows, [(50.0, 0, -6.0), (50.0, 0, -3.0), (50.0, 0, 0)]), 1.0)
    c = geometry.first_voxel_alignment(fixed, moving)
    assert np.allclose(c @ fixed[:, 3], moving[:, 3])
    assert np.allclose(np.linalg.det(c[:3, :3]), 1.0)
    voxel = np.array((2.0, 3.0, 1.0, 1.0))
    assert np.allclose(np.linalg.inv(moving) @ c @ fixed @ voxel, voxel)


def test_aligning_frames_of_opposite_handedness_is_refused() -> None:
    """Contract: a stack not sorted as image_stack_sort sorts (here inferior first) would be mirrored: refused."""
    fixed = geometry.voxel_to_lps(_slices(AXIAL, _descending(3)), single_slice_mm=1.0)
    left_handed = geometry.voxel_to_lps(_slices(AXIAL, list(reversed(_descending(3)))), single_slice_mm=1.0)
    with pytest.raises(geometry.MirroringTransformError, match="not a proper rotation"):
        geometry.first_voxel_alignment(fixed, left_handed)


@pytest.mark.parametrize("matrix", [np.diag([1.0, 1.0, -1.0]), np.diag([1.0, 1.0, 1.01])], ids=["mirror", "scale"])
def test_a_matrix_that_is_not_a_proper_rotation_is_refused(matrix) -> None:
    with pytest.raises(geometry.MirroringTransformError):
        geometry.proper_rotation(matrix, "test")


def test_the_controls_rotate_about_the_pivot_and_translate_along_the_axes() -> None:
    """Contract: U fixes the pivot under a pure rotation, and a translation moves along the given axes."""
    axes, pivot = np.diag([1.0, 1.0, -1.0]), np.array((5.0, -7.0, 11.0))
    rotated = geometry.control_transform((0, 0, 0), (3, -2, 4), axes, pivot)
    assert np.allclose(rotated @ np.append(pivot, 1), np.append(pivot, 1))
    moved = geometry.control_transform((1.0, 2.0, 3.0), (0, 0, 0), axes, pivot)
    assert np.allclose(moved[:3, 3], (1.0, 2.0, -3.0)) and np.allclose(moved[:3, :3], np.eye(3))


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_each_rotation_control_turns_as_vtk_did(axis) -> None:
    """Contract: control_rotation matches vtkTransform.RotateX/Y/Z(-angle), the display before #163."""
    import vtk

    angles = [0.0, 0.0, 0.0]
    angles[axis] = 7.0
    t = vtk.vtkTransform()
    (t.RotateX, t.RotateY, t.RotateZ)[axis](-7.0)
    m = t.GetMatrix()
    expected = np.array([[m.GetElement(r, c) for c in range(3)] for r in range(3)])
    assert np.allclose(geometry.control_rotation(*angles), expected)


@pytest.mark.parametrize(("stored", "expected"), [("1", True), ("0", False)])
def test_a_saved_session_records_the_setting(stored, expected) -> None:
    ds = Dataset()
    geometry.write_true_relation(ds, expected)
    assert ds[geometry.TRUE_RELATION_TAG].value == stored
    assert geometry.saved_true_relation(ds) is expected


def test_a_session_saved_before_the_setting_reads_as_off() -> None:
    assert geometry.saved_true_relation(Dataset()) is False


def test_an_invalid_saved_setting_is_refused() -> None:
    ds = Dataset()
    ds.add_new(geometry.TRUE_RELATION_TAG, "LT", "yes")
    with pytest.raises(geometry.SavedTrueRelationError):
        geometry.saved_true_relation(ds)


def test_the_loader_passes_the_saved_setting_on() -> None:
    """Contract: ManualFusionLoader's transform data carries the session's setting (off without the tag)."""
    from src.View.ImageFusion.ManualFusionLoader import ManualFusionLoader

    ds = Dataset()
    matrix = Dataset()
    matrix.FrameOfReferenceTransformationMatrix = [float(v) for v in np.eye(4).flatten()]
    registration = Dataset()
    registration.MatrixRegistrationSequence = [matrix]
    ds.RegistrationSequence = [registration]
    assert ManualFusionLoader._extracted_from__load_with_vtk_62(None, ds, np, "f")["true_relation"] is False
    geometry.write_true_relation(ds, True)
    assert ManualFusionLoader._extracted_from__load_with_vtk_62(None, ds, np, "f")["true_relation"] is True


@pytest.mark.parametrize(
    ("settings", "expected"), [({}, True), ({"manual_true_relation": True}, True), ({"manual_true_relation": False}, False)]
)
def test_the_setting_reads_from_image_fusion_json(tmp_path, settings, expected) -> None:
    """Contract: no key means on; true and false are read as stored."""
    path = tmp_path / "imageFusion.json"
    path.write_text(json.dumps({"reg_method": "rigid", **settings}))
    assert read_manual_true_relation(path) is expected


def test_no_settings_file_means_on(tmp_path) -> None:
    assert read_manual_true_relation(tmp_path / "absent.json") is True


@pytest.mark.parametrize("value", ["false", 0, 1, None])
def test_a_setting_that_is_not_a_boolean_is_refused(value) -> None:
    """Contract: "false" (a string) or 0 is not guessed at; manual fusion refuses to load until it is fixed."""
    with pytest.raises(ManualTrueRelationSettingError):
        stored_manual_true_relation({"manual_true_relation": value})
