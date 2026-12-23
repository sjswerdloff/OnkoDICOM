"""ROI transfer saves each transferred contour on the slice its mask is on.

End to end through the real save path, on the repository's test patient (test/testdata): a mask in the reference
image is saved by UITransferROIWindow.save_roi_to_patient_dict_container, and the saved contours must reference the
slice the mask is on and lie at that slice's position. Until this test, mask slice k was saved on slice
total - k - 1, mirrored about the middle of the volume.
"""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import SimpleITK as sitk
from platipy.imaging.registration.utils import apply_linear_transform
from pydicom import dcmread

from src.Model import ImageLoading
from src.Model.GetPatientInfo import dict_instance_uid
from src.Model.PatientDictContainer import PatientDictContainer
from src.Model.ROITransfer import transform_point_set_from_dicom_struct
from src.View.util.PatientDictContainerHelper import read_dicom_image_to_sitk

TESTDATA = Path.cwd().joinpath("test", "testdata")

# The save path calls into a dependency that uses numpy.matrix, which warns on every call: about 650,000
# PendingDeprecationWarnings for these two tests. pytest keeps every warning it records, which cost the small
# Windows runner memory it does not have. The warning is not about the code under test.
pytestmark = pytest.mark.filterwarnings("ignore:the matrix subclass is not the recommended way:PendingDeprecationWarning")


@pytest.fixture
def patient():
    """The test patient in a PatientDictContainer, set up as ROI transfer reads it. Cleared afterwards."""
    from test.test_model_roi import find_DICOM_files

    files = find_DICOM_files(TESTDATA)
    if not files:
        pytest.skip(f"test data absent under {TESTDATA}")
    data, names = ImageLoading.get_datasets(files)
    container = PatientDictContainer()
    container.clear()
    container.set_initial_values(os.path.dirname(os.path.commonprefix(files)), data, names)
    rtss = dcmread(names["rtss"])
    container.set("dataset_rtss", rtss)
    container.set("rois", ImageLoading.get_roi_info(rtss))
    container.set("pixluts", ImageLoading.get_pixluts(data))
    container.set("dict_uid", dict_instance_uid(data))
    yield container, read_dicom_image_to_sitk(container.filepaths)
    container.clear()


def _save(container, voxels: np.ndarray, name: str):
    """Save mask voxels (slice, row, column) as ROI name, as the transfer does; return the new ROI's contours."""
    from src.View.ImageFusion.UITransferROIWindow import UITransferROIWindow

    before = len(container.get("dataset_rtss").StructureSetROISequence)
    window = SimpleNamespace(patient_dict_container=container, moving_dict_container=None)
    UITransferROIWindow.save_roi_to_patient_dict_container(window, voxels, name, container)
    rtss = container.get("dataset_rtss")
    assert len(rtss.StructureSetROISequence) == before + 1, f"{name} was not saved"
    return rtss.ROIContourSequence[-1].ContourSequence


def _slice_of(container, sop_instance_uid: str) -> int:
    return next(k for k, ds in container.dataset.items() if isinstance(k, int) and ds.SOPInstanceUID == sop_instance_uid)


def test_a_mask_on_one_slice_is_saved_on_that_slice(patient) -> None:
    """Contract: a mask on slice k is saved as contours referencing slice k, at slice k's position.

    Checked on the second, the middle and the third-last slice: a mirrored mapping is right only in the middle.
    """
    container, image = patient
    n = image.GetSize()[2]
    for k in (2, n // 2, n - 3):
        voxels = np.array([(k, r, c) for r in range(200, 230) for c in range(240, 280)])
        contours = _save(container, voxels, f"Box{k}")
        slices = {_slice_of(container, c.ContourImageSequence[0].ReferencedSOPInstanceUID) for c in contours}
        assert slices == {k}, f"mask slice {k} saved on slices {sorted(slices)}"
        z = float(container.dataset[k].ImagePositionPatient[2])
        assert {float(c.ContourData[2]) for c in contours} == {round(z)}


def test_a_real_roi_transferred_with_no_motion_stays_on_its_slices(patient) -> None:
    """Contract: rasterise a real ROI, transfer it with the identity transform, save it: it is on the slices it was on.

    The whole model path of a transfer: transform_point_set_from_dicom_struct, apply_linear_transform onto the
    reference image, then the save.
    """
    container, image = patient
    rtss = container.get("dataset_rtss")
    names = ["_".join(roi.ROIName.split()) for roi in rtss.StructureSetROISequence]
    index = max(range(len(names)), key=lambda i: len(getattr(rtss.ROIContourSequence[i], "ContourSequence", [])))
    original = {
        _slice_of(container, c.ContourImageSequence[0].ReferencedSOPInstanceUID)
        for c in rtss.ROIContourSequence[index].ContourSequence
    }
    masks, _ = transform_point_set_from_dicom_struct(image, rtss, [names[index]])
    moved = apply_linear_transform(masks[0], image, sitk.Transform(3, sitk.sitkIdentity), is_structure=True)
    voxels = np.transpose(sitk.GetArrayViewFromImage(moved).nonzero())
    contours = _save(container, voxels, f"{names[index]}_transferred")
    saved = {_slice_of(container, c.ContourImageSequence[0].ReferencedSOPInstanceUID) for c in contours}
    assert saved == original, f"{names[index]} was on slices {sorted(original)}, saved on {sorted(saved)}"
