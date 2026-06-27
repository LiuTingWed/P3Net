import argparse
from pathlib import Path

import h5py
import numpy as np
import SimpleITK as sitk


def convert_acdc_to_slices(image_dir, label_dir, output_dir):
    image_dir = Path(image_dir)
    label_dir = Path(label_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    slice_num = 0
    image_paths = sorted(image_dir.glob("*.nii.gz"))
    for image_path in image_paths:
        img_itk = sitk.ReadImage(str(image_path))
        image = sitk.GetArrayFromImage(img_itk)

        case_id = image_path.name.replace(".nii.gz", "")
        label_path = label_dir / f"{case_id}_gt.nii.gz"
        if not label_path.exists():
            print(f"[skip] missing label: {label_path}")
            continue

        print(label_path)
        mask = sitk.GetArrayFromImage(sitk.ReadImage(str(label_path)))
        denom = image.max() - image.min()
        if denom == 0:
            print(f"[skip] constant image: {image_path}")
            continue
        image = ((image - image.min()) / denom).astype(np.float32)

        if image.shape != mask.shape:
            raise ValueError(f"Image/label shape mismatch for {case_id}: {image.shape} vs {mask.shape}")

        print(case_id, image.shape)
        for slice_ind in range(image.shape[0]):
            out_path = output_dir / f"{case_id}_slice_{slice_ind}.h5"
            with h5py.File(out_path, "w") as f:
                f.create_dataset("image", data=image[slice_ind], compression="gzip")
                f.create_dataset("label", data=mask[slice_ind], compression="gzip")
            slice_num += 1

    print("Converted all ACDC volumes to 2D slices")
    print(f"Total {slice_num} slices")


def parse_args():
    parser = argparse.ArgumentParser(description="Convert ACDC NIfTI volumes to slice-level HDF5 files.")
    parser.add_argument("--image-dir", default="../data/ACDC/image", help="Directory containing image .nii.gz files.")
    parser.add_argument("--label-dir", default="../data/ACDC/label", help="Directory containing label *_gt.nii.gz files.")
    parser.add_argument("--output-dir", default="../data/ACDC/data/slices", help="Output directory for slice .h5 files.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    convert_acdc_to_slices(args.image_dir, args.label_dir, args.output_dir)
