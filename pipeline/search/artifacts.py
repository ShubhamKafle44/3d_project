import csv
import json
from pathlib import Path
from datetime import datetime
from typing import Optional

from openpyxl import Workbook, load_workbook
import torch

import numpy as np
from PIL import Image, ImageDraw
import config


def create_optimization_workbook(metrics_csv: Optional[str]) -> Optional[Path]:
    """Create a unique workbook beside metrics.csv for a single search run."""
    if metrics_csv is None:
        return None
    metrics_path = Path(metrics_csv)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    workbook_path = metrics_path.parent / f"gradient_descent_{timestamp}.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Optimization"
    sheet.append((
        "step", "property", "loss", "validation_probability",
        "highest_class", "highest_class_probability", "position",
        "optimized_parameters", "gradients", "optimizer_state",
        "learning_rates", "snapshot_name",
    ))
    workbook.save(workbook_path)
    return workbook_path


def append_optimization_record(
    workbook_path: Optional[Path], *, step: int, property_name: str,
    loss: Optional[float], validation_probability: Optional[float], position,
    parameters, gradients, optimizer, snapshot_name: str = "",
    highest_class: str = "", highest_class_probability: Optional[float] = None,
) -> None:
    """Append one optimizer-step observation, keeping tensors Excel-friendly."""
    if workbook_path is None:
        return

    def encode(value):
        def normalize(item):
            if isinstance(item, torch.Tensor):
                item = item.detach().cpu().numpy()
            if isinstance(item, np.ndarray):
                if item.size > 10000:
                    return {
                        "shape": list(item.shape),
                        "min": float(item.min()),
                        "mean": float(item.mean()),
                        "max": float(item.max()),
                    }
                item = item.tolist()
            if isinstance(item, dict):
                return {str(key): normalize(val) for key, val in item.items()}
            if isinstance(item, (list, tuple)):
                return [normalize(val) for val in item]
            if isinstance(item, np.generic):
                return item.item()
            return item
        return json.dumps(normalize(value), sort_keys=True)

    optimizer_state = []
    for parameter in parameters:
        state = optimizer.state.get(parameter, {}) if optimizer is not None else {}
        optimizer_state.append({
            key: (value.item() if isinstance(value, torch.Tensor) and value.numel() == 1
                  else _compact_tensor(value) if isinstance(value, torch.Tensor)
                  else value)
            for key, value in state.items()
        })
    learning_rates = [group["lr"] for group in optimizer.param_groups] if optimizer is not None else []

    workbook = load_workbook(workbook_path)
    workbook.active.append((
        step, property_name, loss, validation_probability,
        highest_class, highest_class_probability,
        encode(position), encode(parameters), encode(gradients),
        json.dumps(optimizer_state, sort_keys=True, default=str),
        encode(learning_rates), snapshot_name,
    ))
    workbook.save(workbook_path)


def _compact_tensor(value: torch.Tensor):
    """Keep image-sized Adam moments compact in optimization workbooks."""
    value = value.detach().cpu()
    if value.numel() > 10000:
        return {
            "shape": list(value.shape),
            "min": float(value.min()),
            "mean": float(value.mean()),
            "max": float(value.max()),
        }
    return value.tolist()


def save_image(img: np.ndarray, path: str) -> None:
    Image.fromarray(img.astype(np.uint8)).save(path)


def save_detection_image(img: np.ndarray, path: str, detections=()) -> None:
    """Save a render, optionally overlaying the detector's predicted boxes."""
    image = Image.fromarray(img.astype(np.uint8)).convert("RGB")
    if config.SHOW_BOUNDING_BOX:
        draw = ImageDraw.Draw(image)
        width, height = image.size
        for detection in detections:
            box = detection.get("box")
            if not box or len(box) != 4:
                continue
            x1, y1, x2, y2 = box
            x1, x2 = sorted((max(0, min(width - 1, int(round(x1)))), max(0, min(width - 1, int(round(x2))))))
            y1, y2 = sorted((max(0, min(height - 1, int(round(y1)))), max(0, min(height - 1, int(round(y2))))))
            draw.rectangle((x1, y1, x2, y2), outline="red", width=max(2, width // 320))
            label = detection.get("label", "object")
            confidence = detection.get("confidence")
            text = f"{label} {confidence:.2f}" if confidence is not None else str(label)
            draw.text((x1 + 2, max(0, y1 - 12)), text, fill="red")
    image.save(path)


def save_loss_plot(losses: list[float], path: str) -> None:
    """Render the current loss history as a lightweight, refreshable PNG."""
    width, height = 1000, 600
    left, top, right, bottom = 90, 55, width - 35, height - 75
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)

    draw.text((left, 18), "Optimization loss", fill="black")
    draw.line((left, top, left, bottom), fill="#333333", width=2)
    draw.line((left, bottom, right, bottom), fill="#333333", width=2)
    draw.text((left, bottom + 28), "Iteration 1", fill="black")
    draw.text((right - 95, bottom + 28), f"Iteration {len(losses)}", fill="black")

    low, high = min(losses), max(losses)
    if high == low:
        padding = max(abs(low) * 0.05, 0.05)
    else:
        padding = (high - low) * 0.08
    low -= padding
    high += padding
    draw.text((4, top), f"{high:.4g}", fill="black")
    draw.text((4, bottom - 12), f"{low:.4g}", fill="black")

    points = []
    for index, loss in enumerate(losses):
        x = left if len(losses) == 1 else left + index * (right - left) / (len(losses) - 1)
        y = bottom - (loss - low) * (bottom - top) / (high - low)
        points.append((round(x), round(y)))
    if len(points) == 1:
        x, y = points[0]
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#1769aa")
    else:
        draw.line(points, fill="#1769aa", width=3)

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def initialize_metrics_file(metrics_csv: Optional[str]) -> None:
    if metrics_csv is None:
        return
    metrics_path = Path(metrics_csv)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", newline="", encoding="utf-8") as csv_file:
        csv.writer(csv_file).writerow(
            (
                "step", "parameter", "probability_percent", "highest_class",
                "highest_class_probability_percent", "snapshot_name",
            )
        )


def append_metrics_row(
    metrics_csv: Optional[str],
    step: int,
    parameter: str,
    probability: float,
    snapshot_name: str,
    highest_class: str = "",
    highest_class_probability: Optional[float] = None,
) -> None:
    if metrics_csv is None:
        return
    with Path(metrics_csv).open("a", newline="", encoding="utf-8") as csv_file:
        csv.writer(csv_file).writerow(
            (
                step, parameter, probability * 100.0, highest_class,
                None if highest_class_probability is None else highest_class_probability * 100.0,
                snapshot_name,
            )
        )
