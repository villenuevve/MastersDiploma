import csv
import random
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor


ROOT = Path(__file__).resolve().parent.parent
ZIP_PATH = Path.home() / "Downloads" / "Left.zip"
MODEL_PATH = ROOT / "models" / "segformer_b3_infraparis_full_512_e3"
OUTPUT_DIR = ROOT / "results" / "experiment_2_robustness"

SAMPLE_SIZE = 50
SEED = 42
MAX_SIDE = 512
NOISE_SIGMA = 25

MODEL_NAME = "nvidia/segformer-b3-finetuned-cityscapes-1024-1024"

# Cityscapes palette
PALETTE = [
    (128, 64, 128), (244, 35, 232), (70, 70, 70),
    (102, 102, 156), (190, 153, 153), (153, 153, 153),
    (250, 170, 30), (220, 220, 0), (107, 142, 35),
    (152, 251, 152), (70, 130, 180), (220, 20, 60),
    (255, 0, 0), (0, 0, 142), (0, 0, 70),
    (0, 60, 100), (0, 80, 100), (0, 0, 230),
    (119, 11, 32),
]

CONDITIONS = ["original", "blur", "low_brightness", "gaussian_noise"]


def resize_image(image):
    w, h = image.size
    scale = min(1.0, MAX_SIDE / max(w, h))
    if scale < 1:
        image = image.resize(
            (round(w * scale), round(h * scale)),
            Image.Resampling.BILINEAR,
        )
    return image


def make_corruption(image, condition, image_seed):
    if condition == "original":
        return image.copy()

    if condition == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=1.5))

    if condition == "low_brightness":
        return ImageEnhance.Brightness(image).enhance(0.6)

    if condition == "gaussian_noise":
        arr = np.asarray(image).astype(np.float32)
        rng = np.random.default_rng(image_seed)
        noise = rng.normal(0, NOISE_SIGMA, arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    raise ValueError(condition)


def colorize_mask(mask):
    h, w = mask.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)
    for class_id, rgb in enumerate(PALETTE):
        color[mask == class_id] = rgb
    return Image.fromarray(color)


def save_overlay(image, mask, path):
    colored = colorize_mask(mask)
    overlay = Image.blend(image.convert("RGB"), colored, alpha=0.5)
    overlay.save(path)


def load_image_names(archive):
    names = [
        name for name in archive.namelist()
        if name.lower().endswith((".png", ".jpg", ".jpeg"))
        and "/val/" in name
        and not name.startswith("__MACOSX/")
    ]
    return sorted(names)


def main():
    if not ZIP_PATH.exists():
        raise FileNotFoundError(f"Archive not found: {ZIP_PATH}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {MODEL_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    random.seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    print("Loading image processor...")
    try:
        processor = SegformerImageProcessor.from_pretrained(str(MODEL_PATH))
    except Exception:
        processor = SegformerImageProcessor.from_pretrained(MODEL_NAME)

    # Images are resized manually to MAX_SIDE, matching the experiment setup.
    processor.do_resize = False

    print("Loading fine-tuned SegFormer-B3...")
    model = SegformerForSemanticSegmentation.from_pretrained(str(MODEL_PATH))
    model.to(device)
    model.eval()

    with zipfile.ZipFile(ZIP_PATH) as archive:
        names = load_image_names(archive)
        if not names:
            raise RuntimeError("No validation images found in Left.zip")

        sample_names = random.sample(names, min(SAMPLE_SIZE, len(names)))
        sample_names.sort()

        print(f"Validation images in archive: {len(names)}")
        print(f"Selected for experiment: {len(sample_names)}")

        rows = []

        for index, name in enumerate(sample_names, start=1):
            print(f"[{index}/{len(sample_names)}] {Path(name).name}")

            with archive.open(name) as file:
                image = Image.open(file).convert("RGB")

            image = resize_image(image)
            image_id = Path(name).stem
            image_dir = OUTPUT_DIR / image_id
            image_dir.mkdir(parents=True, exist_ok=True)

            image.save(image_dir / "input_original.png")

            for condition in CONDITIONS:
                corrupted = make_corruption(image, condition, SEED + index)

                input_data = processor(
                    images=corrupted,
                    return_tensors="pt",
                    do_resize=False,
                )
                pixel_values = input_data["pixel_values"].to(device)

                with torch.inference_mode():
                    outputs = model(pixel_values=pixel_values)
                    logits = F.interpolate(
                        outputs.logits,
                        size=(image.height, image.width),
                        mode="bilinear",
                        align_corners=False,
                    )
                    mask = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

                condition_dir = image_dir / condition
                condition_dir.mkdir(exist_ok=True)

                corrupted.save(condition_dir / "input.png")
                colorize_mask(mask).save(condition_dir / "mask.png")
                save_overlay(
                    corrupted,
                    mask,
                    condition_dir / "overlay.png",
                )

                rows.append({
                    "image": name,
                    "condition": condition,
                    "width": image.width,
                    "height": image.height,
                    "overlay": str(
                        (condition_dir / "overlay.png").relative_to(ROOT)
                    ),
                })

    csv_path = OUTPUT_DIR / "results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\nExperiment completed.")
    print(f"Results: {OUTPUT_DIR}")
    print(f"CSV: {csv_path}")
    print(f"Images processed: {len(sample_names)}")
    print(f"Predictions generated: {len(rows)}")


if __name__ == "__main__":
    main()
