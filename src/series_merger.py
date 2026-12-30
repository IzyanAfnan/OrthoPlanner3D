# src/series_merger.py

# Merges two NIfTI CT series covering different anatomical regions into one continuous volume along the Z axis.

#   from src.series_merger import merge_ct_series, inspect_volumes

#  First inspect to understand your data
#   inspect_volumes("./data/raw/patient_01_torso.nii.gz",
#                   "./data/raw/patient_01_lower.nii.gz")

#  Then merge
#   merged_path = merge_ct_series(
#       series_a_path="./data/raw/patient_01_torso.nii.gz",
#       series_b_path="./data/raw/patient_01_lower.nii.gz",
#       output_path="./data/raw/patient_01_merged.nii.gz"
#   )


import SimpleITK as sitk
from pathlib import Path
from typing import Dict, Tuple
import nibabel as nib
import numpy as np
from scipy.ndimage import zoom
from scipy.ndimage import shift as ndi_shift


def inspect_volumes(path_a: str, path_b: str) -> Dict:
    """
    Inspect two NIfTI volumes and prints a full diagnostic report.
    """
    img_a = nib.load(path_a)
    img_b = nib.load(path_b)

    data_a = img_a.get_fdata()
    data_b = img_b.get_fdata()
    aff_a = img_a.affine
    aff_b = img_b.affine

    spacing_a = np.abs([aff_a[0, 0], aff_a[1, 1], aff_a[2, 2]])
    spacing_b = np.abs([aff_b[0, 0], aff_b[1, 1], aff_b[2, 2]])

    z_origin_a = aff_a[2, 3]
    z_origin_b = aff_b[2, 3]
    z_end_a = z_origin_a + data_a.shape[2] * aff_a[2, 2]
    z_end_b = z_origin_b + data_b.shape[2] * aff_b[2, 2]

    z_min_a = min(z_origin_a, z_end_a)
    z_max_a = max(z_origin_a, z_end_a)
    z_min_b = min(z_origin_b, z_end_b)
    z_max_b = max(z_origin_b, z_end_b)

    coverage_a = data_a.shape[2] * spacing_a[2]
    coverage_b = data_b.shape[2] * spacing_b[2]

    overlap = min(z_max_a, z_max_b) - max(z_min_a, z_min_b)
    gap = max(z_min_a, z_min_b) - min(z_max_a, z_max_b)

    print("=" * 60)
    print("  CT SERIES INSPECTION REPORT")
    print("=" * 60)
    print(f"\nSeries A: {Path(path_a).name}")
    print(f"   Shape:       {data_a.shape}")
    print(f"   Spacing:     {spacing_a.round(3)} mm")
    print(f"   Z range:     {z_min_a:.1f} to {z_max_a:.1f} mm")
    print(f"   Z coverage:  {coverage_a:.0f} mm ({coverage_a/10:.1f} cm)")
    print(f"   HU range:    {data_a.min():.0f} to {data_a.max():.0f}")

    print(f"\nSeries B: {Path(path_b).name}")
    print(f"    Shape:      {data_b.shape}")
    print(f"    Spacing:    {spacing_b.round(3)} mm")
    print(f"    Z range:    {z_min_b:.1f} to {z_max_b:.1f} mm")
    print(f"    Z coverage: {coverage_b:.0f} mm ({coverage_b/10:.1f} cm)")
    print(f"    HU range:   {data_b.min():.0f} to {data_b.max():.0f}")

    print("\nRelationship:")
    if abs(spacing_a[2] - spacing_b[2]) > 0.01:
        print(f"  WARNING: Z spacings differ ({spacing_a[2]:.2f} vs {spacing_b[2]:.2f} mm)")
    else:
        print(f"  Z spacing:    {spacing_a[2]:.2f} mm (MATCH)")

    if abs(spacing_a[0] - spacing_b[0]) > 0.01:
        print(f"  X/Y spacing:  DIFFER ({spacing_a[0]:.3f} vs {spacing_b[0]:.3f} mm)")
    else:
        print(f"  X/Y spacing:  {spacing_a[0]:.3f} mm (MATCH)")

    if overlap > 0:
        print(f"  Overlap zone: {overlap:.1f} mm ({int(overlap/spacing_a[2])} slices)")
    elif gap > 0:
        print(f"  GAP DETECTED: {gap:.1f} mm of missing anatomy.")
    else:
        print("  No overlap, no gap — volumes adjoin exactly.")

    total_coverage = max(z_max_a, z_max_b) - min(z_min_a, z_min_b)
    print(f"\n  Combined coverage: {total_coverage:.0f} mm ({total_coverage/10:.1f} cm)")

    info = {
        "z_min_a": z_min_a, "z_max_a": z_max_a,
        "z_min_b": z_min_b, "z_max_b": z_max_b,
        "spacing_a": spacing_a, "spacing_b": spacing_b,
        "overlap_mm": overlap if overlap > 0 else 0,
        "gap_mm": gap if gap > 0 else 0,
        "total_coverage_mm": total_coverage,
    }

    print("=" * 60)
    return info


def _compute_rigid_transform(
    fixed_arr: np.ndarray,
    moving_arr: np.ndarray,
    spacing: np.ndarray,
    max_iters: int = 50,
) -> sitk.Transform:
    """
    Computes (but does NOT apply) a 3D rigid transform aligning moving_arr to
    fixed_arr, using only the overlap-region crop.
    """
    fixed_img = sitk.GetImageFromArray(np.transpose(fixed_arr, (2, 1, 0)))
    moving_img = sitk.GetImageFromArray(np.transpose(moving_arr, (2, 1, 0)))

    fixed_img.SetSpacing([float(spacing[0]), float(spacing[1]), float(spacing[2])])
    moving_img.SetSpacing([float(spacing[0]), float(spacing[1]), float(spacing[2])])

    fixed_f32 = sitk.Cast(fixed_img, sitk.sitkFloat32)
    moving_f32 = sitk.Cast(moving_img, sitk.sitkFloat32)

    initial_transform = sitk.CenteredTransformInitializer(
        fixed_f32,
        moving_f32,
        sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.MOMENTS,
    )

    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.15, seed=42)  # fixed seed -> reproducible merges
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsGradientDescent(
        learningRate=1.0, numberOfIterations=max_iters, convergenceMinimumValue=1e-5
    )
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetInitialTransform(initial_transform, inPlace=False)

    final_transform = reg.Execute(fixed_f32, moving_f32)
    print(f"  Registration optimizer stop: {reg.GetOptimizerStopConditionDescription()}")
    return final_transform


def _apply_transform_to_full_volume(
    volume: np.ndarray,
    spacing: np.ndarray,
    transform: sitk.Transform,
) -> np.ndarray:
    """
    Applies a rigid transform (estimated from a small overlap crop) to the
    ENTIRE inferior volume, warping it onto its own original grid so the
    output shape matches the input shape exactly — no slices are dropped.
    """
    img = sitk.GetImageFromArray(np.transpose(volume, (2, 1, 0)))
    img.SetSpacing([float(spacing[0]), float(spacing[1]), float(spacing[2])])
    img_f32 = sitk.Cast(img, sitk.sitkFloat32)

    resampled = sitk.Resample(
        img_f32,
        img_f32,
        transform,
        sitk.sitkLinear,
        -1024.0,
        img_f32.GetPixelID(),
    )
    return np.transpose(sitk.GetArrayFromImage(resampled), (2, 1, 0))


def merge_ct_series(
    series_a_path: str,
    series_b_path: str,
    output_path: str,
    resample_order: int = 1,
    enable_registration: bool = True,
) -> str:
    """Merge two overlapping NIfTI CT series into one continuous volume."""
    print("=" * 60)
    print(" SERIES MERGER (v3 - fixed registration data-loss bug)")
    print("=" * 60)

    img_a = nib.load(series_a_path)
    img_b = nib.load(series_b_path)
    data_a = img_a.get_fdata()
    data_b = img_b.get_fdata()
    aff_a = img_a.affine
    aff_b = img_b.affine

    spacing_a = np.abs([aff_a[0, 0], aff_a[1, 1], aff_a[2, 2]])
    spacing_b = np.abs([aff_b[0, 0], aff_b[1, 1], aff_b[2, 2]])

    z_origin_a = aff_a[2, 3]
    z_origin_b = aff_b[2, 3]
    z_end_a = z_origin_a + data_a.shape[2] * aff_a[2, 2]
    z_end_b = z_origin_b + data_b.shape[2] * aff_b[2, 2]

    z_min_a = min(z_origin_a, z_end_a)
    z_max_a = max(z_origin_a, z_end_a)
    z_min_b = min(z_origin_b, z_end_b)
    z_max_b = max(z_origin_b, z_end_b)

    if z_max_a >= z_max_b:
        sup_data, sup_aff, sup_spacing = data_a, aff_a, spacing_a
        inf_data, inf_aff, inf_spacing = data_b, aff_b, spacing_b
        sup_z_min, sup_z_max = z_min_a, z_max_a
        inf_z_min, inf_z_max = z_min_b, z_max_b
        print(f"\nSuperior (torso): {Path(series_a_path).name}")
        print(f"Inferior (lower): {Path(series_b_path).name}")
    else:
        sup_data, sup_aff, sup_spacing = data_b, aff_b, spacing_b
        inf_data, inf_aff, inf_spacing = data_a, aff_a, spacing_a
        sup_z_min, sup_z_max = z_min_b, z_max_b
        inf_z_min, inf_z_max = z_min_a, z_max_a
        print(f"\nSuperior (torso): {Path(series_b_path).name}")
        print(f"Inferior (lower): {Path(series_a_path).name}")

    gap_mm = sup_z_min - inf_z_max
    if gap_mm > sup_spacing[2] * 2:
        raise ValueError(f"GAP of {gap_mm:.1f} mm detected between series.")

    overlap_mm = inf_z_max - sup_z_min
    z_step = sup_spacing[2]
    print(f"Overlap: {max(0, overlap_mm):.1f} mm")

    if abs(sup_spacing[0] - inf_spacing[0]) > 0.001:
        zoom_xy = inf_spacing[0] / sup_spacing[0]
        print(f"Resampling inferior X/Y by factor {zoom_xy:.4f}...")
        inf_resampled = zoom(inf_data, (zoom_xy, zoom_xy, 1.0), order=resample_order)
    else:
        inf_resampled = inf_data

    target_xy = sup_data.shape[0]
    current_xy = inf_resampled.shape[0]

    if current_xy != target_xy:
        diff = target_xy - current_xy
        if diff > 0:
            pad = diff // 2
            pad_extra = diff - pad * 2
            inf_resampled = np.pad(
                inf_resampled,
                ((pad, pad + pad_extra), (pad, pad + pad_extra), (0, 0)),
                mode="constant",
                constant_values=-1024,
            )
        else:
            start = (-diff) // 2
            inf_resampled = inf_resampled[start : start + target_xy, start : start + target_xy, :]


    # Pre-align physical X/Y world origins using the NIfTI affine translations
    shift_x_mm = inf_aff[0, 3] - sup_aff[0, 3]
    shift_y_mm = inf_aff[1, 3] - sup_aff[1, 3]
    shift_x_vox = (shift_x_mm / sup_spacing[0]) * np.sign(sup_aff[0, 0])
    shift_y_vox = (shift_y_mm / sup_spacing[1]) * np.sign(sup_aff[1, 1])

    if abs(shift_x_vox) > 0.5 or abs(shift_y_vox) > 0.5:
        print(f"Pre-aligning physical X/Y origin shift: dx={shift_x_mm:.1f} mm, dy={shift_y_mm:.1f} mm")
        inf_resampled = ndi_shift(
            inf_resampled,
            shift=(shift_x_vox, shift_y_vox, 0.0),
            order=resample_order,
            mode="constant",
            cval=-1024.0,
        )    




        
    if overlap_mm > 0:
        slice_above_sup = int(round((inf_z_max - sup_z_min) / z_step))

        if enable_registration and slice_above_sup > 5:
            fixed_crop = sup_data[:, :, :slice_above_sup]
            moving_crop = inf_resampled[:, :, -slice_above_sup:]

            if fixed_crop.shape != moving_crop.shape:
                print(f"  Registration SKIPPED: crop shape mismatch "
                      f"{fixed_crop.shape} vs {moving_crop.shape}. "
                      f"Proceeding with unshifted array.")
            else:
                print(f"\n⚙ Estimating rigid transform from {slice_above_sup} overlap slices...")
                try:
                    transform = _compute_rigid_transform(
                        fixed_arr=fixed_crop, moving_arr=moving_crop, spacing=sup_spacing,
                    )
                    inf_resampled = _apply_transform_to_full_volume(inf_resampled, sup_spacing, transform)
                    print(f"  ✓ Registration applied to full inferior volume "
                          f"{inf_resampled.shape} (no slices dropped).")
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    print(f"  Registration warning ({e}). Proceeding with unshifted array.")

        inf_below_sup = (
            inf_resampled[:, :, :-slice_above_sup] if slice_above_sup > 0 else inf_resampled
        )
    else:
        inf_below_sup = inf_resampled

    merged_data = np.concatenate([inf_below_sup, sup_data], axis=2)
    total_coverage_mm = merged_data.shape[2] * z_step

    merged_aff = sup_aff.copy()
    merged_aff[0, 0] = sup_spacing[0]
    merged_aff[1, 1] = sup_spacing[1]
    merged_aff[2, 2] = z_step
    merged_aff[2, 3] = inf_z_min

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    merged_img = nib.Nifti1Image(merged_data.astype(np.int16), merged_aff)
    nib.save(merged_img, output_path)

    print(f"\n✓ Aligned merged volume saved → {output_path}")
    print(f"  Shape: {merged_data.shape} | Coverage: {total_coverage_mm/10:.1f} cm")
    print("=" * 60)
    return output_path


def verify_merge(merged_path: str) -> None:
    """
    Loads a merged volume and prints a quick verification summary.
    Run this after merge_ct_series to confirm the output looks right.
    """
    img = nib.load(merged_path)
    data = img.get_fdata()
    spacing = np.abs([img.affine[0, 0], img.affine[1, 1], img.affine[2, 2]])

    print(f"\nVerification: {Path(merged_path).name}")
    print(f"  Shape:    {data.shape}")
    print(f"  Spacing:  {spacing.round(3)} mm")
    print(f"  Coverage: {data.shape[2] * spacing[2] / 10:.1f} cm")
    print(f"  HU range: {data.min():.0f} to {data.max():.0f}")

    if data.shape[2] * spacing[2] < 600:
        print("  WARNING: Coverage under 60cm — may not include full hip-to-ankle range.")
    else:
        print("  Coverage sufficient for lower extremity analysis.")