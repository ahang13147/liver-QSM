"""Run the archived CondFlow R1 on its native input grid with a selectable TKD kernel."""
import argparse
from functools import partial
from pathlib import Path
import sys
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import torch


def physical_kernel(shape, device, b0_dir, *, spacing):
    frequencies = [torch.fft.fftfreq(n, d=float(step), device=device)
                   for n, step in zip(shape, spacing)]
    axes = torch.meshgrid(*frequencies, indexing="ij")
    b0 = torch.as_tensor(b0_dir, dtype=torch.float32, device=device)
    b0 = b0 / b0.norm()
    squared_norm = sum(k.square() for k in axes)
    projection = sum(b * k for b, k in zip(b0, axes))
    return torch.where(squared_norm > 0, 1 / 3 - projection.square()
                       / squared_norm.clamp_min(1e-30), 0.0)


def input_geometry(affine, shape, b0, orientation):
    transform = np.eye(3)
    forward = back = None
    if orientation == "LAS":
        src = nib.orientations.io_orientation(affine)
        dst = nib.orientations.axcodes2ornt(("L", "A", "S"))
        forward = nib.orientations.ornt_transform(src, dst)
        back = nib.orientations.ornt_transform(dst, src)
        transform = nib.orientations.inv_ornt_aff(forward, shape)[:3, :3]
    basis = affine[:3, :3] @ transform
    spacing = np.linalg.norm(basis, axis=0)
    return forward, back, transform.T @ b0, basis, spacing


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path, help="condflow_first_version directory")
    parser.add_argument("--field", required=True, type=Path, help="3-D local field in ppm")
    parser.add_argument("--mask", required=True, type=Path)
    parser.add_argument("--b0", required=True, type=float, nargs=3, help="unit direction in input voxel axes")
    parser.add_argument("--orientation", required=True, choices=["native", "LAS"])
    parser.add_argument("--kernel", choices=["unit", "physical"], default="unit")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    bundle = args.bundle.resolve()
    if not (bundle / "reconstruct.py").is_file():
        parser.error("--bundle must point to the archived CondFlow first version")
    sys.path.insert(0, str(bundle))
    import reconstruct as archive

    ref = nib.load(args.field)
    mask_image = nib.load(args.mask)
    if len(ref.shape) != 3 or ref.shape != mask_image.shape or not np.allclose(
            ref.affine, mask_image.affine, rtol=0, atol=0.0002):
        raise ValueError("Field and mask must have matching 3-D grids")
    mask = np.asarray(mask_image.dataobj) > 0.5
    field = np.asarray(ref.dataobj, dtype=np.float32)
    b0 = np.asarray(args.b0, dtype=float)
    if not mask.any() or not np.isfinite(field[mask]).all() or not np.isclose(np.linalg.norm(b0), 1, atol=.001):
        raise ValueError("Invalid mask, field or B0 direction")
    field = np.where(mask, field, 0)
    forward, back, b0, basis, spacing = input_geometry(ref.affine, ref.shape, b0, args.orientation)
    if forward is not None:
        field = np.ascontiguousarray(nib.orientations.apply_orientation(field, forward))
        mask = np.ascontiguousarray(nib.orientations.apply_orientation(mask, forward))
    inference = archive.inf
    if args.kernel == "physical":
        if not np.all(np.isfinite(spacing) & (spacing > 0)):
            raise ValueError("Invalid voxel spacing")
        directions = basis / spacing
        if not np.allclose(directions.T @ directions, np.eye(3), atol=1e-4):
            raise ValueError("The physical kernel requires orthogonal voxel axes")
        inference = SimpleNamespace(
            _build_dipole_kernel=partial(physical_kernel, spacing=spacing),
            _tkd_window=inference._tkd_window, _unpad=inference._unpad)
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    scale = float(np.std(field[mask], dtype=np.float64)) * float(archive.ADAPTIVE_RATIO)
    if scale < 1e-6:
        raise ValueError("Field has negligible variation")
    item = dict(phi=(field / scale).astype(np.float32), scale=scale, mask=mask, b0=b0)
    net = archive.load(archive.DETAIL / "best_student.pt",
                       archive.load_model(str(archive.V4 / "config/model_cond_v3.json")), dev)
    qsm, _ = archive.reconstruct(item, net, inference, dev, 0, 48, True)
    residual = archive.load(archive.R1 / "residual.pt", archive.Residual(), dev)
    qsm = archive.correct(qsm, field, mask, residual, dev)
    if back is not None:
        qsm = nib.orientations.apply_orientation(qsm, back)
    if not np.isfinite(qsm).all():
        raise ValueError("Nonfinite QSM")
    image = nib.Nifti1Image(qsm, ref.affine, ref.header.copy())
    image.set_data_dtype(np.float32)
    for form in ("qform", "sform"):
        matrix, code = getattr(ref, "get_" + form)(coded=True)
        getattr(image, "set_" + form)(matrix, int(code))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    nib.save(image, args.output)
    print(f"R1 kernel={args.kernel}, spacing in model axes={spacing.tolist()}, output={args.output}")


if __name__ == "__main__":
    main()
