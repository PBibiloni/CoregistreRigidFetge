import itertools
import os

import matplotlib
import numpy as np
import pydicom
import highdicom as hd
from matplotlib import pyplot as plt


def load_ct(ct_info):
    dicomdir_path = ct_info['path']
    acquisition_number = ct_info['acquisition_number']

    dcm_slices = [
        pydicom.dcmread(slice_path)
        for slice_path in dicomdir_path.glob("*.dcm")
    ]
    if acquisition_number is not None:
        dcm_slices = [slice for slice in dcm_slices if slice.AcquisitionNumber == acquisition_number]
    dcm_slices.sort(key=lambda slice: -slice.SliceLocation)

    ct = np.stack(
        [slice.pixel_array for slice in dcm_slices],
        axis=0
    )
    return dcm_slices, ct


def load_segmentation(dicom_path):
    # Returns as a 3D array [x, y, z] in Superior-Anterior-Right orientation
    dicom_seg = hd.seg.segread(dicom_path)
    seg_segments = dicom_seg.get_volume().array
    seg_liver = seg_segments[:, :, :, 0]
    seg_tumor = seg_segments[:, :, :, 1]
    mask = np.logical_or(seg_liver, seg_tumor)
    return dicom_seg, mask


def visualize(img, mask, mask_color_rgb=(0, 1, 0), slice_idx=(None, None, None), alpha=0.5, spatial_resolution=(1, 1, 1), path_to_save=None):
    fig, fig_axes = plt.subplots(
        2, 2,
        layout='compressed',
        gridspec_kw={'height_ratios': [spatial_resolution[0], spatial_resolution[1]]}
    )
    fig.delaxes(fig_axes[0, 1])

    # Hide axis ticks
    for i, j in itertools.product(range(2), range(2)):
        fig_axes[i, j].get_xaxis().set_visible(False)
        fig_axes[i, j].get_yaxis().set_visible(False)

    norm = matplotlib.colors.Normalize(vmin=700, vmax=1500)

    ax_np2fig = {
        0: (0, 0),
        1: (1, 0),
        2: (1, 1),
    }

    for np_ax in range(3):
        slice_index = slice_idx[np_ax]
        if slice_index is None:
            slice_index = img.shape[np_ax] // 2

        img_slice = img.take(slice_index, axis=np_ax)
        img_cmapped = matplotlib.colormaps['bone'](norm(img_slice))[..., :3]
        mask_slice = mask.take(slice_index, axis=np_ax)
        mask_nonzero = np.tile((mask_slice > 0)[..., np.newaxis], [1, 1, 3])
        mask_cmapped = mask_slice[..., np.newaxis] * np.array(mask_color_rgb).reshape(1, 1, 3)
        # mask_cmapped = matplotlib.colormaps['Set1'](mask_slice)[..., :3]
        # mask_cmapped[~mask_nonzero] = 0
        img_and_mask = img_cmapped * (1 - alpha * mask_nonzero) + mask_cmapped * alpha * mask_nonzero
        px_resolution = np.delete(spatial_resolution, np_ax)
        fig_axes[ax_np2fig[np_ax]].imshow(
            img_and_mask,
            aspect=px_resolution[0] / px_resolution[1])

    # Save or show
    if path_to_save is not None:
        os.makedirs(path_to_save.parent, exist_ok=True)
        plt.savefig(path_to_save)
    else:
        plt.show()

    plt.close()


def get_spatial_resolution(dcm_object):
    res_slice = None
    for field_name in ['SpacingBetweenSlices', 'SliceThickness']:
        if field_name in dcm_object:
            res_slice = dcm_object[field_name].value.real
            break
    return (
        res_slice,
        dcm_object.PixelSpacing[0].real,
        dcm_object.PixelSpacing[1].real,
    )