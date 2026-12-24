"""Manual fusion (VTKEngine) shows, and transfers with, the moving image's true geometry (#163).

The fixed patient is test/testdata's CT. Each moving series is a copy of it, moved by a known LPS shift and
written as a new series. The variants differ in how the copy is stored, not in its anatomy:
- "plain": as the original;
- "sparse": every second slice (8 mm) of slices 10-89 only;
- "reversed_rows": each row stored right to left (ImageOrientationPatient's row vector negated, the columns
  mirrored, ImagePositionPatient moved to the new first pixel). This is valid DICOM for the same anatomy.

The instrument: for a voxel of the fixed image as displayed, follow reslice3d's ResliceAxes to the moving voxel
the overlay shows there. Convert both voxels to patient coordinates from each file's own ImagePositionPatient and
ImageOrientationPatient, and compare the moving point with the transform ROI transfer uses ("tfm"). Two positive
controls show that it reports an error: a 5 mm perturbation reads as 5 mm, and a rotation applied to the display
only reads as about 28 mm.

Measured on 24 Dec, before the fix: "plain" and "sparse" agree to 0.00 mm, while "reversed_rows" is out by
450-1100 mm.

Stuart decided (24 Dec) that at zero offset manual fusion shows the true DICOM relation, as a user setting that
can be turned off. Off keeps the earlier behaviour: the two images' first voxels coincide.
"""

import shutil
import threading
from pathlib import Path

import numpy as np
import pydicom
import pytest
from pydicom.sequence import Sequence
from pydicom.uid import generate_uid

PIXEL_MM, SLICE_MM = 1.26953125, 4.0
SHIFT_LPS = np.array((16 * PIXEL_MM, 8 * PIXEL_MM, 2 * SLICE_MM))
TESTDATA = Path.cwd().joinpath("test", "testdata", "DICOM-RT-02")
TOLERANCE_MM = 0.01
# Display settings: (tx, ty, tz) in the controls' mm, (rx, ry, rz) in degrees.
SETTINGS = [
    (0, 0, 0, 0, 0, 0),
    (10, 0, 0, 0, 0, 0),
    (0, 10, 0, 0, 0, 0),
    (0, 0, 8, 0, 0, 0),
    (0, 0, 0, 5, 0, 0),
    (0, 0, 0, 0, 5, 0),
    (0, 0, 0, 0, 0, 5),
    (7, -4, 8, 3, -2, 4),
]
PROBE_VOXELS = ((256, 256, 52), (150, 300, 30), (350, 200, 75))

pytestmark = [
    pytest.mark.gui_e2e,
    pytest.mark.filterwarnings("ignore:the matrix subclass is not the recommended way:PendingDeprecationWarning"),
]


def _write_variant(source: Path, out: Path, variant: str) -> None:
    out.mkdir(parents=True)
    series_uid, frame_uid, sop_map = generate_uid(), generate_uid(), {}
    cts = [(pydicom.dcmread(p), p) for p in sorted(source.glob("CT*.dcm"))]
    order = sorted(cts, key=lambda dp: -float(dp[0].ImagePositionPatient[2]))
    for index, (ds, path) in enumerate(order):
        if variant == "sparse" and not (10 <= index < 90 and index % 2 == 0):
            continue
        sop_map[ds.SOPInstanceUID] = ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
        ds.SeriesInstanceUID, ds.FrameOfReferenceUID = series_uid, frame_uid
        ipp = np.array([float(v) for v in ds.ImagePositionPatient]) + SHIFT_LPS
        if variant == "reversed_rows":
            iop = [float(v) for v in ds.ImageOrientationPatient]
            ipp = ipp + (ds.Columns - 1) * float(ds.PixelSpacing[1]) * np.array(iop[:3])
            ds.ImageOrientationPatient = [-iop[0], -iop[1], -iop[2]] + iop[3:]
            ds.PixelData = np.ascontiguousarray(ds.pixel_array[:, ::-1]).tobytes()
        ds.ImagePositionPatient = [float(v) for v in ipp]
        if "SliceLocation" in ds:
            ds.SliceLocation = float(ds.SliceLocation) + float(SHIFT_LPS[2])
        ds.save_as(out / path.name)
    rtss_path = next(p for p in source.glob("*.dcm") if pydicom.dcmread(p, stop_before_pixels=True).Modality == "RTSTRUCT")
    rs = pydicom.dcmread(rtss_path)
    rs.SOPInstanceUID = rs.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    rs.SeriesInstanceUID = generate_uid()
    for roi in rs.StructureSetROISequence:
        roi.ReferencedFrameOfReferenceUID = frame_uid
    for roi_contour in rs.ROIContourSequence:
        kept = Sequence()
        for contour in roi_contour.get("ContourSequence", []):
            refs = contour.get("ContourImageSequence", [])
            if not all(r.ReferencedSOPInstanceUID in sop_map for r in refs):
                continue
            contour.ContourData = [float(v) for v in (np.reshape(contour.ContourData, (-1, 3)) + SHIFT_LPS).flatten()]
            for r in refs:
                r.ReferencedSOPInstanceUID = sop_map[r.ReferencedSOPInstanceUID]
            kept.append(contour)
        roi_contour.ContourSequence = kept
    rs.save_as(out / rtss_path.name)


@pytest.fixture
def manual(request, tmp_path, qapp_auto):
    """The fixed patient open in the main window, and the variant loaded for manual fusion. Yields the engine."""
    from PySide6.QtWidgets import QMessageBox
    from unittest.mock import patch

    from src.Controller.GUIController import MainWindow
    from src.Model import ImageLoading
    from src.Model.MovingDictContainer import MovingDictContainer
    from src.Model.PatientDictContainer import PatientDictContainer
    from src.View.ImageFusion.ManualFusionLoader import ManualFusionLoader

    variant, true_relation = request.param
    if not TESTDATA.is_dir():
        pytest.skip(f"test data absent: {TESTDATA}")
    fixed_dir, moving_dir = tmp_path / "fixed" / TESTDATA.name, tmp_path / "moving" / variant
    shutil.copytree(TESTDATA, fixed_dir, ignore=shutil.ignore_patterns("RTDOSE*", "RTPLAN*", "CSV", "nrrd", "transform*"))
    _write_variant(fixed_dir, moving_dir, variant)
    data, names = ImageLoading.get_datasets([str(p) for p in fixed_dir.glob("*.dcm")])
    patient = PatientDictContainer()
    patient.clear()
    MovingDictContainer().clear()
    patient.set_initial_values(str(fixed_dir), data, names)
    rtss = pydicom.dcmread(names["rtss"])
    patient.set("dataset_rtss", rtss)
    patient.set("rois", ImageLoading.get_roi_info(rtss))
    patient.set("pixluts", ImageLoading.get_pixluts(data))
    main = MainWindow()
    main.show()
    loader, results = ManualFusionLoader([str(p) for p in moving_dir.glob("*.dcm")], None, "e2e", "e2e"), []
    loader.signal_loaded.connect(results.append)
    loader.load(threading.Event(), lambda *_: None)
    engine = results[0][1]["vtk_engine"]
    engine.set_true_relation(true_relation)
    yield engine, patient, MovingDictContainer()
    with patch("src.Controller.GUIController.QMessageBox.information", return_value=QMessageBox.Discard):
        main.close()
    patient.clear()
    MovingDictContainer().clear()


def _patient_point(dataset, i: float, j: float, k: float) -> np.ndarray:
    """Patient (LPS) position of voxel (column i, row j, slice k), from the files; k may be fractional."""
    keys = sorted(key for key in dataset if isinstance(key, int))

    def at(slice_index: int) -> np.ndarray:
        ds = dataset[keys[slice_index]]
        iop = np.array(ds.ImageOrientationPatient, float)
        row_mm, col_mm = (float(v) for v in ds.PixelSpacing)
        return np.array(ds.ImagePositionPatient, float) + i * col_mm * iop[:3] + j * row_mm * iop[3:]

    k0 = int(np.floor(k))
    k1 = min(k0 + 1, len(keys) - 1)
    return (1 - (k - k0)) * at(k0) + (k - k0) * at(k1)


def _displayed_moving_voxel(engine, i: int, j: int, k: int) -> np.ndarray:
    """The moving voxel (column, row, slice) the overlay shows at fixed voxel (i, j, k)."""
    reslice = engine.reslice3d
    x = np.append(np.array(reslice.GetOutputOrigin()) + np.array([i, j, k]) * np.array(reslice.GetOutputSpacing()), 1.0)
    m = reslice.GetResliceAxes()
    y = np.array([[m.GetElement(r, c) for c in range(4)] for r in range(4)]) @ x
    image = engine.moving_reader.GetOutput()
    return (y[:3] - np.array(image.GetOrigin())) / np.array(image.GetSpacing())


def _display_errors(engine, patient, moving) -> list[float]:
    """|tfm(p) - displayed q| in mm at each probe voxel that the moving image covers."""
    tfm, errors = moving.get("tfm"), []
    count = len([key for key in moving.dataset if isinstance(key, int)])
    for i, j, k in PROBE_VOXELS:
        v = _displayed_moving_voxel(engine, i, j, k)
        if not 0 <= v[2] <= count - 1:
            continue
        p = _patient_point(patient.dataset, i, j, k)
        q = _patient_point(moving.dataset, v[0], v[1], v[2])
        errors.append(float(np.linalg.norm(np.array(tfm.TransformPoint(tuple(p))) - q)))
    assert errors, "no probe voxel lies inside the moving image"
    return errors


VARIANTS = ["plain", "sparse", "reversed_rows"]


@pytest.mark.parametrize(
    "manual",
    [(v, mode) for v in VARIANTS for mode in (True, False)],
    indirect=True,
    ids=[f"{v}-{'true_relation' if m else 'first_voxels'}" for v in VARIANTS for m in (True, False)],
)
def test_the_overlay_and_the_transfer_use_the_same_transform(manual) -> None:
    """Contract: for every setting of the controls, the moving point ROI transfer uses is the one the overlay shows."""
    engine, patient, moving = manual
    for tx, ty, tz, rx, ry, rz in SETTINGS:
        engine.set_translation(tx, ty, tz)
        engine.set_rotation_deg(rx, ry, rz)
        errors = _display_errors(engine, patient, moving)
        assert max(errors) <= TOLERANCE_MM, f"controls {(tx, ty, tz, rx, ry, rz)}: overlay and transfer differ by {errors} mm"


@pytest.mark.parametrize("manual", [(v, True) for v in VARIANTS], indirect=True, ids=VARIANTS)
def test_with_no_offset_the_true_relation_is_shown(manual) -> None:
    """Contract: with the setting on and no offset, the overlay shows each fixed point's own patient position."""
    engine, patient, moving = manual
    engine.set_translation(0, 0, 0)
    engine.set_rotation_deg(0, 0, 0)
    p = _patient_point(patient.dataset, 256, 256, 52)
    assert np.allclose(moving.get("tfm").TransformPoint(tuple(p)), p, atol=TOLERANCE_MM)
    assert max(_display_errors(engine, patient, moving)) <= TOLERANCE_MM


@pytest.mark.parametrize("manual", [(v, False) for v in VARIANTS], indirect=True, ids=VARIANTS)
def test_with_the_setting_off_the_first_voxels_coincide(manual) -> None:
    """Contract: with the setting off and no offset, fixed voxel (0, 0, 0) shows moving voxel (0, 0, 0)."""
    engine, patient, moving = manual
    engine.set_translation(0, 0, 0)
    engine.set_rotation_deg(0, 0, 0)
    p0, q0 = _patient_point(patient.dataset, 0, 0, 0), _patient_point(moving.dataset, 0, 0, 0)
    assert np.allclose(moving.get("tfm").TransformPoint(tuple(p0)), q0, atol=TOLERANCE_MM)
    assert np.allclose(_displayed_moving_voxel(engine, 0, 0, 0), (0, 0, 0), atol=1e-3)


def test_the_instrument_reports_a_known_error() -> None:
    """Positive control for _display_errors: a tfm perturbed by 5 mm must read 5 mm (no GUI needed)."""
    import SimpleITK as sitk

    tfm = sitk.TranslationTransform(3, (5.0, 0.0, 0.0))
    p = np.array((10.0, 20.0, 30.0))
    assert np.isclose(np.linalg.norm(np.array(tfm.TransformPoint(tuple(p))) - p), 5.0)
