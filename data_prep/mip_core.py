"""
MIP helpers: projection, slab MIPs, resizing and breast cropping. No I/O.
"""

import numpy as np
import SimpleITK as sitk


def Create_MIP(img_sitk, remove_slices=0, target_orientation="LPS"):
    """Maximum-intensity projection along z after reorienting to LPS. Returns a 2D image."""
    img_sitk = sitk.DICOMOrient(img_sitk, target_orientation)

    if remove_slices != 0:
        z_start = remove_slices
        z_end = img_sitk.GetSize()[2] - z_start
        size_z = z_end - z_start + 1
        img_sitk = sitk.RegionOfInterest(img_sitk, size=[img_sitk.GetSize()[0],
                                                         img_sitk.GetSize()[1], size_z], index=[0, 0, z_start])

    mip_filter = sitk.MaximumProjectionImageFilter()
    mip_filter.SetProjectionDimension(2)
    mip_sitk = mip_filter.Execute(img_sitk)

    size = list(mip_sitk.GetSize())
    size[2] = 0
    extractor = sitk.ExtractImageFilter()
    extractor.SetSize(size)
    extractor.SetIndex([0, 0, 0])
    return extractor.Execute(mip_sitk)


def slab_ranges(n_z, n_slab, stride):
    """
    [start, stop) z ranges of n_slab slices, one every `stride` slices, covering
    slices 0..n_z-1. If the regular tiling misses the last slice, one more slab
    ending on it is added. n_z <= n_slab gives a single slab of all slices.
    """
    if n_slab < 1 or stride < 1:
        raise ValueError(f"n_slab and stride must be >= 1, got {n_slab}, {stride}")
    if n_z <= n_slab:
        return [(0, n_z)]
    starts = list(range(0, n_z - n_slab + 1, stride))
    if starts[-1] + n_slab < n_z:
        starts.append(n_z - n_slab)
    return [(s, s + n_slab) for s in starts]


def Create_Slab_MIPs(img_sitk, n_slab, stride, target_orientation="LPS"):
    """
    One MIP per slab of consecutive z slices after DICOMOrient, slabs from
    slab_ranges. Each slab MIP gets Create_MIP's 2D geometry, so Crop_MIP_zoom
    cuts the same window from every slab. The pixelwise max over slabs is
    asserted equal to Create_MIP's output.

    Returns (mips, ranges): 2D images, and (start, stop) z indices.
    """
    full_mip = Create_MIP(img_sitk, target_orientation=target_orientation)
    img = sitk.DICOMOrient(img_sitk, target_orientation)
    size = img.GetSize()
    ranges = slab_ranges(size[2], n_slab, stride)

    mip_filter = sitk.MaximumProjectionImageFilter()
    mip_filter.SetProjectionDimension(2)
    mips = []
    for start, stop in ranges:
        sub = sitk.RegionOfInterest(img, size=[size[0], size[1], stop - start], index=[0, 0, start])
        arr = sitk.GetArrayFromImage(mip_filter.Execute(sub))[0]  # (1, y, x) -> (y, x)
        mip = sitk.GetImageFromArray(arr)
        mip.CopyInformation(full_mip)
        mips.append(mip)

    stacked = np.max([sitk.GetArrayFromImage(m) for m in mips], axis=0)
    assert np.array_equal(stacked, sitk.GetArrayFromImage(full_mip)), "max over slab MIPs differs from Create_MIP"
    return mips, ranges


def Resize(img_sitk, output_size):
    size = img_sitk.GetSize()
    spacing = img_sitk.GetSpacing()
    new_spacing = [spacing[i] * size[i] / output_size[i] for i in range(len(size))]

    resampler = sitk.ResampleImageFilter()
    resampler.SetSize(list(output_size))
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetOutputOrigin(img_sitk.GetOrigin())
    resampler.SetOutputDirection(img_sitk.GetDirection())
    resampler.SetTransform(sitk.Transform())
    resampler.SetInterpolator(sitk.sitkLinear)
    return resampler.Execute(img_sitk)


def Crop_MIP_zoom(dwi_mip_sitk, coords):
    """
    Square left and right breast crops of a 2D MIP, resized to 224x224.

    coords: breast bounding box in physical (mm) coordinates, ((x0, y0, ...), (x1, y1, ...)).
    The two squares sit on either side of the FOV centre line, sized from the bbox.
    Returns (left, right), anatomical (the MIP is in LPS, so lower x is the right breast).
    """
    img_size = dwi_mip_sitk.GetSize()
    spacing = dwi_mip_sitk.GetSpacing()

    bbox_pad_left, bbox_pad_right, bbox_pad_top, bbox_pad_bottom = 4, 4, 12, 0
    start_dilated = [coords[0][0] - bbox_pad_left * spacing[0], coords[0][1] + bbox_pad_bottom * spacing[1]]
    end_dilated = [coords[1][0] + bbox_pad_right * spacing[0], coords[1][1] - bbox_pad_top * spacing[1]]

    start_idx = list(dwi_mip_sitk.TransformPhysicalPointToIndex(start_dilated))
    end_idx = list(dwi_mip_sitk.TransformPhysicalPointToIndex(end_dilated))

    lo_idx = [min(s, e) for s, e in zip(start_idx, end_idx)]
    hi_idx = [max(s, e) for s, e in zip(start_idx, end_idx)]
    for i in range(2):
        lo_idx[i] = max(0, lo_idx[i])
        hi_idx[i] = min(img_size[i] - 1, hi_idx[i])

    width = hi_idx[0] - lo_idx[0] + 1
    height = hi_idx[1] - lo_idx[1] + 1
    cx = img_size[0] // 2
    bbox_cy = (lo_idx[1] + hi_idx[1]) // 2
    square_size = max(width // 2, height)

    lx, rx = cx - square_size, cx
    ly = ry = bbox_cy - square_size // 2

    pad_left = max(0, -lx)
    pad_top = max(0, -ly)
    pad_right = max(0, rx + square_size - img_size[0])
    pad_bottom = max(0, ly + square_size - img_size[1])

    pad_filter = sitk.ConstantPadImageFilter()
    pad_filter.SetPadLowerBound([pad_left, pad_top])
    pad_filter.SetPadUpperBound([pad_right, pad_bottom])
    pad_filter.SetConstant(0)
    dwi_mip_sitk = pad_filter.Execute(dwi_mip_sitk)

    lx += pad_left
    ly += pad_top
    rx += pad_left
    ry += pad_top

    roi_filter = sitk.RegionOfInterestImageFilter()
    roi_filter.SetIndex([lx, ly])
    roi_filter.SetSize([square_size, square_size])
    crop_lower_x = roi_filter.Execute(dwi_mip_sitk)

    roi_filter = sitk.RegionOfInterestImageFilter()
    roi_filter.SetIndex([rx, ry])
    roi_filter.SetSize([square_size, square_size])
    crop_upper_x = roi_filter.Execute(dwi_mip_sitk)

    crop_lower_x = Resize(crop_lower_x, (224, 224))
    crop_upper_x = Resize(crop_upper_x, (224, 224))
    return crop_upper_x, crop_lower_x  # (left, right)


def check_same_grid(a, b, tol=1e-3):
    """True if two images share a voxel grid (size, spacing, origin, direction). Returns (ok, reason)."""
    if a.GetSize() != b.GetSize():
        return False, f"size {a.GetSize()} vs {b.GetSize()}"
    for attr in ("GetSpacing", "GetOrigin", "GetDirection"):
        x, y = getattr(a, attr)(), getattr(b, attr)()
        if not np.allclose(x, y, atol=tol):
            return False, f"{attr[3:].lower()} {x} vs {y}"
    return True, ""
