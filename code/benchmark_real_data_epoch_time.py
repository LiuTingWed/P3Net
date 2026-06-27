import argparse
import csv
import random
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from benchmark_boundary_loss_overhead_real import (  # noqa: E402
    BoundaryFocusedLoss,
    UNet,
    VNet,
    apply_crop_flip_mix,
    make_boxes,
    standard_seg_loss,
    update_ema_variables,
)


class ACDCPngDataset(Dataset):
    def __init__(self, root, split="train", output_size=(256, 256)):
        self.root = Path(root)
        self.output_size = output_size
        image_root = self.root / split / "images"
        gt_root = self.root / split / "gts"
        self.image_paths = sorted(image_root.rglob("*.png"))
        if not self.image_paths:
            raise FileNotFoundError(f"No PNG files found under {image_root}")
        self.gt_paths = []
        for image_path in self.image_paths:
            rel = image_path.relative_to(image_root)
            gt_path = gt_root / rel
            if not gt_path.exists():
                raise FileNotFoundError(f"Missing label for {image_path}: {gt_path}")
            self.gt_paths.append(gt_path)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("L")
        label = Image.open(self.gt_paths[idx]).convert("L")
        image = image.resize(self.output_size[::-1], Image.BILINEAR)
        label = label.resize(self.output_size[::-1], Image.NEAREST)
        image = np.asarray(image, dtype=np.float32) / 255.0
        label = (np.asarray(label, dtype=np.uint8) // 85).astype(np.int64)
        return {
            "image": torch.from_numpy(image).unsqueeze(0),
            "label": torch.from_numpy(label),
        }


class NIHPancreasDataset(Dataset):
    def __init__(self, root, split="train", output_size=(96, 96, 96)):
        self.root = Path(root)
        self.output_size = output_size
        list_path = self.root / f"{split}.txt"
        self.names = [line.strip() for line in list_path.read_text().splitlines() if line.strip()]
        if not self.names:
            raise FileNotFoundError(f"No cases found in {list_path}")

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        path = self.root / "data" / self.names[idx]
        with h5py.File(path, "r") as f:
            image = f["image"][:].astype(np.float32)
            label = f["label"][:].astype(np.int64)
        image, label = self.random_crop(image, label)
        return {
            "image": torch.from_numpy(image).unsqueeze(0),
            "label": torch.from_numpy(label),
        }

    def random_crop(self, image, label):
        pads = []
        for dim, out in zip(label.shape, self.output_size):
            pad = max((out - dim) // 2 + 3, 0)
            pads.append((pad, pad))
        if any(pad != (0, 0) for pad in pads):
            image = np.pad(image, pads, mode="constant", constant_values=0)
            label = np.pad(label, pads, mode="constant", constant_values=0)

        starts = []
        for dim, out in zip(image.shape, self.output_size):
            starts.append(np.random.randint(0, max(dim - out, 1)))
        slices = tuple(slice(start, start + out) for start, out in zip(starts, self.output_size))
        image = image[slices]
        label = label[slices]
        if random.random() > 0.5:
            axis = random.randrange(len(self.output_size))
            image = np.flip(image, axis=axis).copy()
            label = np.flip(label, axis=axis).copy()
        return image.astype(np.float32), label.astype(np.int64)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(case, device):
    if case["backbone"] == "unet":
        return UNet(in_chns=1, class_num=case["num_classes"]).to(device)
    if case["backbone"] == "vnet":
        return VNet(
            n_channels=1,
            n_classes=case["num_classes"],
            normalization="batchnorm",
            has_dropout=True,
        ).to(device)
    raise ValueError(case["backbone"])


def pad_to_batch(image, label, batch_size):
    current = image.shape[0]
    if current == batch_size:
        return image, label
    repeats = batch_size - current
    return (
        torch.cat([image, image[:repeats]], dim=0),
        torch.cat([label, label[:repeats]], dim=0),
    )


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_pass(case, method, loader, device, student, teacher, optimizer, bfl, max_batches=None):
    labeled_bs = case["labeled_bs"]
    batch_size = case["batch_size"]
    spatial_shape = case["spatial_shape"]
    boxes = make_boxes(batch_size - labeled_bs, spatial_shape, device)

    synchronize(device)
    start = time.perf_counter()
    num_iters = 0
    for batch in loader:
        if max_batches is not None and num_iters >= max_batches:
            break
        image = batch["image"].to(device, non_blocking=True)
        label = batch["label"].to(device, non_blocking=True).long()
        image, label = pad_to_batch(image, label, batch_size)

        optimizer.zero_grad(set_to_none=True)
        student_input = image
        student_target = label
        mixed_target = None

        if method in ("p3m", "p3net"):
            mixed_image, mixed_target = apply_crop_flip_mix(
                image[labeled_bs:], label[labeled_bs:], boxes
            )
            student_input = torch.cat([image[:labeled_bs], mixed_image], dim=0)
            student_target = torch.cat([label[:labeled_bs], mixed_target], dim=0)

        student_logits = student(student_input)
        student_probs = torch.softmax(student_logits, dim=1)
        supervised_loss = standard_seg_loss(
            student_logits[:labeled_bs], student_target[:labeled_bs]
        )

        teacher_input = student_input[labeled_bs:]
        noise = torch.clamp(torch.randn_like(teacher_input) * 0.1, -0.2, 0.2)
        with torch.no_grad():
            teacher_probs = torch.softmax(teacher(teacher_input + noise), dim=1)

        loss = supervised_loss + 0.1 * F.mse_loss(student_probs[labeled_bs:], teacher_probs)
        if method == "p3m":
            loss = loss + standard_seg_loss(student_logits[labeled_bs:], mixed_target)
        elif method == "p3net":
            loss = loss + bfl(student_logits[labeled_bs:], mixed_target, boxes=boxes)

        loss.backward()
        optimizer.step()
        update_ema_variables(student, teacher, alpha=0.99)
        num_iters += 1

    synchronize(device)
    elapsed = time.perf_counter() - start
    return elapsed, num_iters


def run_epoch(case, method, loader, device, warmup_batches):
    student = build_model(case, device)
    teacher = build_model(case, device)
    teacher.load_state_dict(student.state_dict())
    for param in teacher.parameters():
        param.requires_grad_(False)
    student.train()
    teacher.train()
    optimizer = torch.optim.AdamW(student.parameters(), lr=3e-4, weight_decay=1e-4)
    bfl = BoundaryFocusedLoss(case["num_classes"], window_size=5, epsilon=13).to(device)

    if warmup_batches > 0:
        run_pass(
            case,
            method,
            loader,
            device,
            student,
            teacher,
            optimizer,
            bfl,
            max_batches=warmup_batches,
        )

    elapsed, num_iters = run_pass(case, method, loader, device, student, teacher, optimizer, bfl)
    del student, teacher, optimizer, bfl
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return elapsed, num_iters


def make_loader(case, datasets_root, num_workers):
    if case["dataset"] == "ACDC":
        dataset = ACDCPngDataset(Path(datasets_root) / "ACDC_PNG")
    elif case["dataset"] == "Pancreas-NIH":
        dataset = NIHPancreasDataset(Path(datasets_root) / "NIH_pancreas")
    else:
        raise ValueError(case["dataset"])
    kwargs = {}
    if num_workers > 0:
        kwargs["persistent_workers"] = True
    return DataLoader(
        dataset,
        batch_size=case["batch_size"],
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        **kwargs,
    )


def warm_data_cache(loader):
    for _ in loader:
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets-root", default=str(ROOT / "data"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--warmup-batches", type=int, default=5)
    parser.add_argument("--out", default=str(ROOT / "outputs" / "real_data_epoch_time_check.csv"))
    args = parser.parse_args()

    set_seed(2026)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    cases = [
        {
            "dataset": "ACDC",
            "backbone": "unet",
            "num_classes": 4,
            "batch_size": 16,
            "labeled_bs": 8,
            "spatial_shape": (256, 256),
        },
        {
            "dataset": "Pancreas-NIH",
            "backbone": "vnet",
            "num_classes": 2,
            "batch_size": 4,
            "labeled_bs": 2,
            "spatial_shape": (96, 96, 96),
        },
    ]
    methods = [
        ("mean_teacher", "Mean Teacher"),
        ("p3m", "Mean Teacher + P3M"),
        ("p3net", "P3Net (P3M + BFL)"),
    ]

    rows = []
    for case in cases:
        cache_loader = make_loader(case, args.datasets_root, args.num_workers)
        warm_data_cache(cache_loader)
        del cache_loader
        baseline = None
        for method_key, method_name in methods:
            loader = make_loader(case, args.datasets_root, args.num_workers)
            elapsed, num_iters = run_epoch(
                case, method_key, loader, device, warmup_batches=args.warmup_batches
            )
            if baseline is None:
                baseline = elapsed
            rows.append(
                {
                    "dataset": case["dataset"],
                    "method": method_name,
                    "num_iters": num_iters,
                    "time_per_epoch_s": elapsed,
                    "additional_cost_s": elapsed - baseline,
                }
            )
            print(
                f"{case['dataset']} | {method_name}: "
                f"{elapsed:.2f}s/epoch, iters={num_iters}, delta={elapsed - baseline:+.2f}s"
            )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "method",
                "num_iters",
                "time_per_epoch_s",
                "additional_cost_s",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **row,
                    "time_per_epoch_s": f"{row['time_per_epoch_s']:.2f}",
                    "additional_cost_s": f"{row['additional_cost_s']:.2f}",
                }
            )
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
