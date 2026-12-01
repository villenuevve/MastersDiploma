import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import backend.segmentation as segmentation
from backend.evaluate_cityscapes_full import (
    IMAGE_DIR,
    MASK_DIR,
    NUM_CLASSES,
    convert_ground_truth,
    update_confusion_matrix,
    calculate_metrics,
)

RESOLUTIONS = [1280, 1600, 1920]
OUTPUT_PATH = Path("results/resolution_comparison.json")
WARMUP_RUNS = 3


def synchronize_device():
    if segmentation.DEVICE.type == "mps":
        torch.mps.synchronize()
    elif segmentation.DEVICE.type == "cuda":
        torch.cuda.synchronize()


def save_results(results):
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    output = {
        "model": segmentation.MODEL_NAME,
        "device": str(segmentation.DEVICE),
        "dataset": "Cityscapes",
        "split": "val",
        "images": 500,
        "resolutions": RESOLUTIONS,
        "warmup_runs": WARMUP_RUNS,
        "results": results,
    }

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False, indent=2)


def evaluate_resolution(images, resolution):
    segmentation.MAX_INPUT_SIDE = resolution

    confusion = np.zeros(
        (NUM_CLASSES, NUM_CLASSES),
        dtype=np.int64,
    )

    inference_times = []
    start_total = time.perf_counter()

    print(f"\n=== MAX INPUT SIDE: {resolution} ===")

    for index, image_path in enumerate(images, start=1):
        mask_name = image_path.name.replace(
            "_leftImg8bit.png",
            "_gtFine_labelIds.png",
        )
        mask_path = (
            MASK_DIR / image_path.parent.name / mask_name
        )

        if not mask_path.exists():
            raise FileNotFoundError(
                f"Ground Truth mask not found: {mask_path}"
            )

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        with Image.open(mask_path) as mask:
            target = convert_ground_truth(mask)

        synchronize_device()
        start = time.perf_counter()

        prediction = segmentation.predict_mask(image)

        synchronize_device()
        inference_ms = (time.perf_counter() - start) * 1000

        prediction = np.asarray(prediction, dtype=np.uint8)

        if prediction.shape != target.shape:
            raise ValueError(
                f"Shape mismatch for {image_path.name}: "
                f"prediction={prediction.shape}, "
                f"target={target.shape}"
            )

        update_confusion_matrix(
            confusion,
            prediction,
            target,
        )

        inference_times.append(inference_ms)

        if index % 25 == 0 or index == len(images):
            elapsed = (
                time.perf_counter() - start_total
            ) / 60

            print(
                f"[{index}/{len(images)}] "
                f"Elapsed: {elapsed:.1f} min | "
                f"Inference: {inference_ms:.1f} ms"
            )

        del image, target, prediction

    metrics = calculate_metrics(confusion)
    total_time = time.perf_counter() - start_total

    mean_ms = float(np.mean(inference_times))

    return {
        "max_input_side": resolution,
        "images_evaluated": len(images),
        "mIoU_percent": metrics["mIoU_percent"],
        "pixel_accuracy_percent": metrics["pixel_accuracy_percent"],
        "inference_time_ms": {
            "mean": round(mean_ms, 2),
            "median": round(float(np.median(inference_times)), 2),
            "min": round(float(np.min(inference_times)), 2),
            "max": round(float(np.max(inference_times)), 2),
        },
        "fps": round(1000.0 / mean_ms, 3),
        "total_time_seconds": round(total_time, 2),
        "per_class": metrics["per_class"],
    }


def main():
    images = sorted(
        IMAGE_DIR.rglob("*_leftImg8bit.png")
    )

    if len(images) != 500:
        raise ValueError(
            f"Expected 500 validation images, found {len(images)}"
        )

    print("Model:", segmentation.MODEL_NAME)
    print("Device:", segmentation.DEVICE)
    print("Validation images:", len(images))
    print("Resolutions:", RESOLUTIONS)

    # Load model before any timing measurements.
    print("\nLoading model...")
    segmentation.load_model()

    # Warm-up to exclude first-run initialization overhead.
    print(f"Running {WARMUP_RUNS} warm-up inferences...")

    with Image.open(images[0]) as img:
        warmup_image = img.convert("RGB")

    segmentation.MAX_INPUT_SIDE = RESOLUTIONS[0]

    for run in range(WARMUP_RUNS):
        segmentation.predict_mask(warmup_image)
        synchronize_device()
        print(f"Warm-up {run + 1}/{WARMUP_RUNS} completed")

    del warmup_image
    gc.collect()

    results = []

    for resolution in RESOLUTIONS:
        try:
            result = evaluate_resolution(
                images,
                resolution,
            )
            results.append(result)

            print(
                f"\nRESULT {resolution}: "
                f"mIoU={result['mIoU_percent']}%, "
                f"Pixel Accuracy="
                f"{result['pixel_accuracy_percent']}%, "
                f"Mean inference="
                f"{result['inference_time_ms']['mean']} ms, "
                f"FPS={result['fps']}"
            )

        except Exception as error:
            print(
                f"\nERROR at resolution {resolution}: {error}"
            )

            results.append({
                "max_input_side": resolution,
                "error": str(error),
            })

            if segmentation.DEVICE.type == "mps":
                try:
                    torch.mps.empty_cache()
                except Exception:
                    pass

        finally:
            gc.collect()
            save_results(results)

    print("\n=== COMPARISON SUMMARY ===")

    for result in results:
        if "error" in result:
            print(
                f"{result['max_input_side']} px: "
                f"FAILED — {result['error']}"
            )
        else:
            print(
                f"{result['max_input_side']} px | "
                f"mIoU: {result['mIoU_percent']}% | "
                f"Pixel Accuracy: "
                f"{result['pixel_accuracy_percent']}% | "
                f"Mean inference: "
                f"{result['inference_time_ms']['mean']} ms | "
                f"FPS: {result['fps']}"
            )

    print(f"\nResults saved to: {OUTPUT_PATH.resolve()}")


if __name__ == "__main__":
    main()
