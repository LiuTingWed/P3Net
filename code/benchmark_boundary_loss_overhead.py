import argparse
import csv
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from utils.losses import BoundaryFocusedLoss  # noqa: E402


class TinySegNet(nn.Module):
    def __init__(self, spatial_dim, in_channels, num_classes, width):
        super(TinySegNet, self).__init__()
        conv = nn.Conv2d if spatial_dim == 2 else nn.Conv3d
        self.net = nn.Sequential(
            conv(in_channels, width, kernel_size=3, padding=1),
            nn.InstanceNorm2d(width) if spatial_dim == 2 else nn.InstanceNorm3d(width),
            nn.LeakyReLU(inplace=True),
            conv(width, width, kernel_size=3, padding=1),
            nn.InstanceNorm2d(width) if spatial_dim == 2 else nn.InstanceNorm3d(width),
            nn.LeakyReLU(inplace=True),
            conv(width, num_classes, kernel_size=1),
        )

    def forward(self, x):
        return self.net(x)


def one_hot(target, num_classes):
    return F.one_hot(target, num_classes=num_classes).movedim(-1, 1).float()


def standard_seg_loss(logits, target, smooth=1e-5):
    ce = F.cross_entropy(logits, target)
    probs = torch.softmax(logits, dim=1)
    target_one_hot = one_hot(target, logits.shape[1])
    dims = tuple(range(2, logits.dim()))
    numerator = 2.0 * torch.sum(probs * target_one_hot, dim=dims)
    denominator = torch.sum(probs + target_one_hot, dim=dims)
    dice = 1.0 - ((numerator + smooth) / (denominator + smooth)).mean()
    return ce + dice


def make_boxes(batch_size, spatial_shape, device):
    dim = len(spatial_shape)
    lo = [s // 4 for s in spatial_shape]
    hi = [s - s // 4 for s in spatial_shape]
    box = torch.tensor(lo + hi, device=device, dtype=torch.long)
    return box.unsqueeze(0).repeat(batch_size, 1)


def apply_dummy_p3m_mix(image, target, boxes):
    mixed_image = image.clone()
    mixed = target.clone()
    dim = target.dim() - 1
    for b, box in enumerate(boxes):
        lo = box[:dim].tolist()
        hi = box[dim:].tolist()
        slices = tuple(slice(int(lo[d]), int(hi[d])) for d in range(dim))
        mixed_image[(b, slice(None), *slices)] = torch.flip(
            mixed_image[(b, slice(None), *slices)], dims=(-1,)
        )
        mixed[(b, *slices)] = torch.flip(mixed[(b, *slices)], dims=(-1,))
    return mixed_image, mixed


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark(fn, device, warmup, repeats):
    times = []
    for step in range(warmup + repeats):
        synchronize(device)
        start = time.perf_counter()
        fn()
        synchronize(device)
        elapsed = time.perf_counter() - start
        if step >= warmup:
            times.append(elapsed)
    return sum(times) / len(times)


def run_case(case, device, warmup, repeats):
    name = case["name"]
    shape = case["shape"]
    image_shape = case["image_shape"]
    epoch_iters = case["epoch_iters"]
    batch_size, num_classes = shape[0], shape[1]
    spatial_shape = shape[2:]

    torch.manual_seed(case["seed"])
    target = torch.randint(
        low=0,
        high=num_classes,
        size=(batch_size, *spatial_shape),
        device=device,
        dtype=torch.long,
    )
    image = torch.randn(*image_shape, device=device)
    boxes = make_boxes(batch_size, spatial_shape, device)
    bfl = BoundaryFocusedLoss(
        n_classes=num_classes,
        window_size=case["window_size"],
        epsilon=case["epsilon"],
    ).to(device)

    def make_step(method):
        spatial_dim = len(spatial_shape)
        model = TinySegNet(
            spatial_dim=spatial_dim,
            in_channels=image_shape[1],
            num_classes=num_classes,
            width=case["model_width"],
        ).to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)

        def mean_teacher_step():
            optimizer.zero_grad(set_to_none=True)
            logits = model(image)
            loss = standard_seg_loss(logits, target)
            loss.backward()
            optimizer.step()

        def p3m_without_bfl_step():
            optimizer.zero_grad(set_to_none=True)
            mixed_image, mixed_target = apply_dummy_p3m_mix(image, target, boxes)
            logits = model(mixed_image)
            loss = standard_seg_loss(logits, mixed_target)
            loss.backward()
            optimizer.step()

        def p3net_step():
            optimizer.zero_grad(set_to_none=True)
            mixed_image, mixed_target = apply_dummy_p3m_mix(image, target, boxes)
            logits = model(mixed_image)
            loss = bfl(logits, mixed_target, boxes=boxes)
            loss.backward()
            optimizer.step()

        if method == "mean_teacher":
            return mean_teacher_step
        if method == "p3m":
            return p3m_without_bfl_step
        if method == "p3net":
            return p3net_step
        raise ValueError(method)

    def loss_only_mean_teacher_step():
        logits = torch.randn(*shape, device=device, requires_grad=True)
        loss = standard_seg_loss(logits, target)
        loss.backward()

    def loss_only_p3m_without_bfl_step():
        logits = torch.randn(*shape, device=device, requires_grad=True)
        _, mixed_target = apply_dummy_p3m_mix(image, target, boxes)
        loss = standard_seg_loss(logits, mixed_target)
        loss.backward()

    def loss_only_p3net_step():
        logits = torch.randn(*shape, device=device, requires_grad=True)
        _, mixed_target = apply_dummy_p3m_mix(image, target, boxes)
        loss = bfl(logits, mixed_target, boxes=boxes)
        loss.backward()

    rows = []
    baseline_time = None
    for method, components, fn in [
        ("Mean Teacher", "baseline CE+Dice", make_step("mean_teacher")),
        ("P3Net w/o BFL", "MT + P3M", make_step("p3m")),
        ("P3Net", "MT + P3M + BFL", make_step("p3net")),
    ]:
        time_per_iter = benchmark(fn, device, warmup, repeats)
        if baseline_time is None:
            baseline_time = time_per_iter
        rows.append(
            {
                "dataset": name,
                "input_size": case["input_size"],
                "method": method,
                "components": components,
                "time_per_iter_s": time_per_iter,
                "time_per_epoch_s": time_per_iter * epoch_iters,
                "relative_overhead_pct": (time_per_iter / baseline_time - 1.0) * 100.0,
                "extra_params": 0,
                "inference_overhead": "0",
            }
        )
    return rows


def write_csv(rows, path):
    fieldnames = [
        "dataset",
        "input_size",
        "method",
        "components",
        "time_per_iter_s",
        "time_per_epoch_s",
        "relative_overhead_pct",
        "extra_params",
        "inference_overhead",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **row,
                    "time_per_iter_s": f"{row['time_per_iter_s']:.4f}",
                    "time_per_epoch_s": f"{row['time_per_epoch_s']:.2f}",
                    "relative_overhead_pct": f"{row['relative_overhead_pct']:.2f}",
                }
            )


def write_latex(rows, path, device):
    lines = [
        "% Dummy benchmark generated by code/benchmark_boundary_loss_overhead.py.",
        "% Replace with real GPU measurements before final submission if possible.",
        "% Requires: \\usepackage{booktabs}",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Computational overhead analysis using synthetic 2D and 3D inputs.}",
        "\\label{tab:computational_overhead}",
        "\\setlength{\\tabcolsep}{3.8pt}",
        "\\renewcommand{\\arraystretch}{1.08}",
        "\\begin{tabular}{lllcccc}",
        "\\toprule",
        "Dataset & Input & Method & Components & Time/Iter (s) & Time/Epoch (s) & Overhead \\\\",
        "\\midrule",
    ]
    last_dataset = None
    for row in rows:
        if last_dataset is not None and row["dataset"] != last_dataset:
            lines.append("\\midrule")
        if row["relative_overhead_pct"] < 0:
            overhead = "$\\approx0$"
        else:
            overhead = f"{row['relative_overhead_pct']:.2f}\\%"
        lines.append(
            f"{row['dataset']} & {row['input_size']} & {row['method']} & {row['components']} & "
            f"{row['time_per_iter_s']:.4f} & {row['time_per_epoch_s']:.2f} & {overhead} \\\\"
        )
        last_dataset = row["dataset"]
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\vspace{1mm}",
            "",
            "\\footnotesize",
            (
                "\\emph{Note: This table is computed with synthetic tensors on "
                f"{device.type.upper()} and is intended for drafting the response. "
                "Negative overhead caused by timing noise is displayed as $\\approx0$. "
                "P$^3$M and BFL are training-only operations and introduce no extra "
                "parameters or inference-time computation.}"
            ),
            "\\end{table}",
            "",
        ]
    )
    Path(path).write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", default=str(ROOT / "outputs"))
    args = parser.parse_args()

    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = [
        {
            "name": "ACDC",
            "input_size": "$256\\times256$",
            "image_shape": (16, 1, 256, 256),
            "shape": (16, 4, 256, 256),
            "epoch_iters": 8,
            "model_width": 16,
            "window_size": 5,
            "epsilon": 13,
            "seed": 1337,
        },
        {
            "name": "Pancreas-NIH",
            "input_size": "$96\\times96\\times96$",
            "image_shape": (2, 1, 96, 96, 96),
            "shape": (2, 2, 96, 96, 96),
            "epoch_iters": 16,
            "model_width": 4,
            "window_size": 5,
            "epsilon": 13,
            "seed": 2026,
        },
    ]

    rows = []
    for case in cases:
        rows.extend(run_case(case, device, args.warmup, args.repeats))

    csv_path = out_dir / "computational_overhead_dummy.csv"
    tex_path = out_dir / "computational_overhead_table.tex"
    write_csv(rows, csv_path)
    write_latex(rows, tex_path, device)
    print(f"Wrote {csv_path}")
    print(f"Wrote {tex_path}")


if __name__ == "__main__":
    main()
