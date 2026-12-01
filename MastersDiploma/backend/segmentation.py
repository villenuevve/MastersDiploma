import time
from pathlib import Path

import numpy as np
import cv2
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import (
    SegformerImageProcessor,
    SegformerForSemanticSegmentation,
)

# Local checkpoint fine-tuned on the full InfraParis dataset.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "segformer_b3_infraparis_full_512_e3"
)

MODEL_NAME = "SegFormer-B3 InfraParis full 512 e3"

# Keep the original Cityscapes processor for compatible normalization.
# Use the checkpoint's own processor if it was saved with the model.
PROCESSOR_NAME = (
    str(MODEL_DIR)
    if (MODEL_DIR / "preprocessor_config.json").exists()
    else "nvidia/segformer-b3-finetuned-cityscapes-1024-1024"
)

# Limit the input size to avoid excessive memory consumption.
MAX_INPUT_SIDE = 1600

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

# Model and processor are loaded only when inference is requested.
processor = None
model = None


def load_model():
    global processor, model

    if model is not None and processor is not None:
        return

    print(f"Loading model: {MODEL_NAME}")
    print(f"Device: {DEVICE}")

    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(
            f"InfraParis checkpoint directory not found: {MODEL_DIR}"
        )

    loaded_processor = SegformerImageProcessor.from_pretrained(
        PROCESSOR_NAME
    )
    loaded_processor.do_resize = False
    loaded_processor.do_pad = False

    load_dtype = (
        torch.float16 if DEVICE.type == "mps"
        else torch.float32
    )

    loaded_model = SegformerForSemanticSegmentation.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True,
        torch_dtype=load_dtype
    )

    if loaded_model.config.num_labels != 19:
        raise ValueError(
            "Expected an InfraParis checkpoint with 19 classes, "
            f"got {loaded_model.config.num_labels}."
        )
    loaded_model.to(DEVICE)
    loaded_model.eval()

    processor = loaded_processor
    model = loaded_model

    print("Model loaded successfully.")


CITYSCAPES_CLASSES = [
    "road", "sidewalk", "building", "wall", "fence",
    "pole", "traffic light", "traffic sign", "vegetation",
    "terrain", "sky", "person", "rider", "car", "truck",
    "bus", "train", "motorcycle", "bicycle",
]

CITYSCAPES_COLORS = np.array([
    [128, 64, 128],
    [244, 35, 232],
    [70, 70, 70],
    [102, 102, 156],
    [190, 153, 153],
    [153, 153, 153],
    [250, 170, 30],
    [220, 220, 0],
    [107, 142, 35],
    [152, 251, 152],
    [70, 130, 180],
    [220, 20, 60],
    [255, 0, 0],
    [0, 0, 142],
    [0, 0, 70],
    [0, 60, 100],
    [0, 80, 100],
    [0, 0, 230],
    [119, 11, 32],
], dtype=np.uint8)


def predict_mask(image: Image.Image, return_stats=False, return_confidence=False, return_uncertainty=False, profile=False):
    load_model()

    image = image.convert("RGB")
    source_width, source_height = image.size

    if max(image.size) > MAX_INPUT_SIDE:
        scale = MAX_INPUT_SIDE / max(image.size)
        resized_size = (
            round(source_width * scale),
            round(source_height * scale),
        )
        image = image.resize(
            resized_size,
            Image.Resampling.LANCZOS,
        )

    original_width, original_height = image.size

    tile_size = 1024
    overlap = 256
    stride = tile_size - overlap

    def get_positions(length):
        if length <= tile_size:
            return [0]

        positions = list(range(0, length - tile_size + 1, stride))
        last_position = length - tile_size

        if positions[-1] != last_position:
            positions.append(last_position)

        return positions

    x_positions = get_positions(original_width)
    y_positions = get_positions(original_height)

    total_tiles = len(x_positions) * len(y_positions)

    mask = np.zeros(
        (original_height, original_width),
        dtype=np.uint8,
    )

    best_score = np.full(
        (original_height, original_width),
        -1.0,
        dtype=np.float32,
    )

    confidence_map = np.zeros(
        (original_height, original_width),
        dtype=np.float32,
    )

    uncertainty_map = (
        np.zeros((original_height, original_width), dtype=np.float32)
        if return_uncertainty else None
    )

    if DEVICE.type == "mps":
        torch.mps.synchronize()
    elif DEVICE.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    profile_times = {
        "preprocess_ms": 0.0,
        "device_transfer_ms": 0.0,
        "forward_ms": 0.0,
        "interpolation_ms": 0.0,
        "softmax_confidence_ms": 0.0,
        "uncertainty_ms": 0.0,
        "cpu_transfer_ms": 0.0,
        "merge_ms": 0.0,
    }

    def synchronize():
        if DEVICE.type == "mps":
            torch.mps.synchronize()
        elif DEVICE.type == "cuda":
            torch.cuda.synchronize()

    batch_size = 2

    tile_coordinates = [
        (x0, y0)
        for y0 in y_positions
        for x0 in x_positions
    ]

    for batch_start in range(0, len(tile_coordinates), batch_size):
        batch_coords = tile_coordinates[
            batch_start:batch_start + batch_size
        ]

        stage_start = time.perf_counter() if profile else 0.0

        tiles = []
        tile_records = []

        for x0, y0 in batch_coords:
            x1 = min(x0 + tile_size, original_width)
            y1 = min(y0 + tile_size, original_height)

            tile = image.crop((x0, y0, x1, y1))
            tiles.append(tile)

            tile_records.append((
                x0, y0, x1, y1,
                tile.size[0], tile.size[1]
            ))

        inputs = processor(images=tiles, return_tensors="pt")

        if profile:
            profile_times["preprocess_ms"] += (
                time.perf_counter() - stage_start
            ) * 1000
            stage_start = time.perf_counter()

        inputs = {
            key: (
                value.to(DEVICE, dtype=model.dtype)
                if key == "pixel_values"
                else value.to(DEVICE)
            )
            for key, value in inputs.items()
        }

        if profile:
            synchronize()
            profile_times["device_transfer_ms"] += (
                time.perf_counter() - stage_start
            ) * 1000

        with torch.inference_mode():
            if profile:
                stage_start = time.perf_counter()

            outputs = model(**inputs)


            if profile:
                synchronize()
                profile_times["forward_ms"] += (
                    time.perf_counter() - stage_start
                ) * 1000
                stage_start = time.perf_counter()

            logits = F.interpolate(
                outputs.logits.float(),
                size=(tiles[0].size[1], tiles[0].size[0]),
                mode="bilinear",
                align_corners=False,
            )

            if profile:
                synchronize()
                profile_times["interpolation_ms"] += (
                    time.perf_counter() - stage_start
                ) * 1000
                stage_start = time.perf_counter()

            tile_mask_batch = logits.argmax(dim=1)

            if profile:
                stage_start = time.perf_counter()

            native_logits = outputs.logits.float()
            log_probabilities = F.log_softmax(native_logits, dim=1)
            probabilities = log_probabilities.exp()

            native_confidence = probabilities.max(dim=1).values

            tile_confidence_batch = F.interpolate(
                native_confidence.unsqueeze(1),
                size=(tiles[0].size[1], tiles[0].size[0]),
                mode="bilinear",
                align_corners=False,
            ).squeeze(1)

            if profile:
                synchronize()
                profile_times["softmax_confidence_ms"] += (
                    time.perf_counter() - stage_start
                ) * 1000

            if return_uncertainty:
                if profile:
                    stage_start = time.perf_counter()

                entropy = -(
                    probabilities * log_probabilities
                ).sum(dim=1)

                num_classes = probabilities.shape[1]
                native_uncertainty = (
                    entropy / np.log(num_classes)
                ).clamp(0.0, 1.0)

                tile_uncertainty_batch = F.interpolate(
                    native_uncertainty.unsqueeze(1),
                    size=(tiles[0].size[1], tiles[0].size[0]),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(1)

                if profile:
                    synchronize()
                    profile_times["uncertainty_ms"] += (
                        time.perf_counter() - stage_start
                    ) * 1000

            if profile:
                stage_start = time.perf_counter()

            tile_outputs = [
                tile_mask_batch.to(torch.float32),
                tile_confidence_batch,
            ]

            if return_uncertainty:
                tile_outputs.append(tile_uncertainty_batch)

            tile_outputs_cpu = torch.stack(
                tile_outputs, dim=1
            ).cpu().numpy()

            if profile:
                synchronize()
                profile_times["cpu_transfer_ms"] += (
                    time.perf_counter() - stage_start
                ) * 1000

        for index, record in enumerate(tile_records):
            x0, y0, x1, y1, tile_width, tile_height = record

            tile_mask = tile_outputs_cpu[index, 0].astype(np.uint8)
            tile_confidence = tile_outputs_cpu[index, 1].astype(
                np.float32, copy=False
            )

            if return_uncertainty:
                tile_uncertainty = tile_outputs_cpu[index, 2].astype(
                    np.float32, copy=False
                )

            if profile:
                stage_start = time.perf_counter()

            # Reduce the influence of predictions near artificial tile edges.
            # Real image boundaries are not penalized.
            ramp = min(
                overlap // 2,
                tile_width // 4,
                tile_height // 4
            )

            weight_x = np.ones(tile_width, dtype=np.float32)
            weight_y = np.ones(tile_height, dtype=np.float32)

            if ramp > 0:
                ramp_values = np.linspace(
                    0.5, 1.0, ramp, dtype=np.float32
                )

                if x0 > 0:
                    weight_x[:ramp] = ramp_values

                if x1 < original_width:
                    weight_x[-ramp:] = ramp_values[::-1]

                if y0 > 0:
                    weight_y[:ramp] = ramp_values

                if y1 < original_height:
                    weight_y[-ramp:] = ramp_values[::-1]

            tile_weight = np.outer(weight_y, weight_x)
            tile_score = tile_confidence * tile_weight

            region_score = best_score[y0:y1, x0:x1]
            update = tile_score > region_score

            region_mask = mask[y0:y1, x0:x1]
            region_confidence = confidence_map[y0:y1, x0:x1]

            region_mask[update] = tile_mask[update]
            region_confidence[update] = tile_confidence[update]

            if return_uncertainty:
                region_uncertainty = uncertainty_map[y0:y1, x0:x1]
                region_uncertainty[update] = tile_uncertainty[update]

            region_score[update] = tile_score[update]

            if profile:
                profile_times["merge_ms"] += (
                    time.perf_counter() - stage_start
                ) * 1000

        del inputs, outputs, logits, probabilities
        del tile_mask_batch, tile_confidence_batch
        del tile_outputs, tile_outputs_cpu, tiles, tile_records

        if return_uncertainty:
            del entropy, tile_uncertainty_batch

    # Restore all outputs to the source image dimensions.
    if (original_width, original_height) != (source_width, source_height):
        mask = cv2.resize(
            mask,
            (source_width, source_height),
            interpolation=cv2.INTER_NEAREST,
        )
        confidence_map = cv2.resize(
            confidence_map,
            (source_width, source_height),
            interpolation=cv2.INTER_LINEAR,
        )
        if return_uncertainty:
            uncertainty_map = cv2.resize(
                uncertainty_map,
                (source_width, source_height),
                interpolation=cv2.INTER_LINEAR,
            )

    if DEVICE.type == "mps":
        torch.mps.synchronize()
    elif DEVICE.type == "cuda":
        torch.cuda.synchronize()

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    if not return_stats and not return_confidence and not return_uncertainty:
        return mask

    total_pixels = int(mask.size)
    detected_classes = []

    for class_id in np.unique(mask):
        class_id = int(class_id)
        pixel_count = int(np.count_nonzero(mask == class_id))

        if 0 <= class_id < len(CITYSCAPES_CLASSES):
            detected_classes.append({
                "id": class_id,
                "name": CITYSCAPES_CLASSES[class_id],
                "pixel_count": pixel_count,
                "percentage": round(
                    100 * pixel_count / total_pixels, 2
                ),
            })

    stats = {
        "model": MODEL_NAME,
        "device": str(DEVICE),
        "inference_time_ms": round(elapsed_ms, 2),
        "image_width": source_width,
        "image_height": source_height,
        "inference_width": original_width,
        "inference_height": original_height,
        "inference_mode": "tiled",
        "tile_size": tile_size,
        "tile_overlap": overlap,
        "tile_count": total_tiles,
        "detected_classes": detected_classes,
    }

    if profile:
        stats["profile"] = {
            key: round(value, 2)
            for key, value in profile_times.items()
        }
        stats["profile"]["tile_count"] = total_tiles
        stats["profile"]["sum_ms"] = round(
            sum(profile_times.values()), 2
        )
        print("SEGMENTATION PROFILE:", stats["profile"])

    if return_uncertainty:
        return (
            mask,
            stats,
            np.clip(confidence_map, 0.0, 1.0),
            np.clip(uncertainty_map, 0.0, 1.0),
        )

    if return_confidence:
        return mask, stats, np.clip(confidence_map, 0.0, 1.0)

    return mask, stats


def colorize_mask(mask: np.ndarray):
    colored = np.zeros(
        (mask.shape[0], mask.shape[1], 3),
        dtype=np.uint8,
    )

    valid = (mask >= 0) & (mask < len(CITYSCAPES_COLORS))
    colored[valid] = CITYSCAPES_COLORS[mask[valid]]

    return colored


def get_detected_classes(mask: np.ndarray):
    detected = []

    for class_id in np.unique(mask):
        class_id = int(class_id)

        if 0 <= class_id < len(CITYSCAPES_CLASSES):
            detected.append({
                "id": class_id,
                "name": CITYSCAPES_CLASSES[class_id],
            })

    return detected


def create_traversability_map(
    mask: np.ndarray,
    confidence_map: np.ndarray = None,
    obstacle_radius: int = 12
):
    """
    Estimate traversability using semantic classes, model confidence
    and obstacle inflation.

    Values:
        255 - high traversability
        150 - medium traversability
         70 - low traversability
          0 - obstacle or unknown surface

    Areas near obstacles receive an additional risk penalty.
    """

    mask = np.asarray(mask)

    if mask.ndim != 2:
        raise ValueError("Segmentation mask must be a 2D array.")

    if obstacle_radius < 1:
        raise ValueError("obstacle_radius must be at least 1.")

    class_weights = {
        0: 255,  # road
        1: 220,  # sidewalk
        8: 70,   # vegetation
        9: 150,  # terrain
    }

    traversability = np.zeros(mask.shape, dtype=np.float32)

    for class_id, weight in class_weights.items():
        traversability[mask == class_id] = weight

    if confidence_map is not None:
        confidence_map = np.asarray(
            confidence_map,
            dtype=np.float32
        )

        if confidence_map.shape != mask.shape:
            raise ValueError(
                "Confidence map and segmentation mask "
                "must have the same dimensions."
            )

        confidence_map = np.nan_to_num(
            confidence_map,
            nan=0.0,
            posinf=1.0,
            neginf=0.0
        )
        confidence_map = np.clip(confidence_map, 0.0, 1.0)

        traversability *= confidence_map

    # Physical and dynamic obstacles in Cityscapes.
    obstacle_classes = [2, 3, 4, 5, 6, 7, 11, 12, 13, 14, 15, 16, 17, 18]
    obstacle_mask = np.isin(mask, obstacle_classes)

    if np.any(obstacle_mask):
        # Distance from every free pixel to the nearest obstacle.
        free_mask = (~obstacle_mask).astype(np.uint8)

        distances = cv2.distanceTransform(
            free_mask,
            cv2.DIST_L2,
            cv2.DIST_MASK_PRECISE
        )

        # Risk gradually decreases with distance from obstacles.
        near_obstacles = (
            (distances > 0)
            & (distances < obstacle_radius)
            & (traversability > 0)
        )

        risk_factor = (
            0.35
            + 0.65 * distances / obstacle_radius
        )

        traversability[near_obstacles] *= (
            risk_factor[near_obstacles]
        )

    # Obstacles must always remain non-traversable.
    traversability[obstacle_mask] = 0

    return np.clip(
        np.rint(traversability),
        0,
        255
    ).astype(np.uint8)


def colorize_traversability_map(traversability: np.ndarray):
    """
    Convert traversability values into a color visualization:
    green - high, yellow - medium, orange - low, red - not recommended.
    """
    colored = np.zeros(
        (*traversability.shape, 3),
        dtype=np.uint8,
    )

    colored[traversability == 0] = [220, 65, 65]
    colored[
        (traversability > 0) & (traversability < 100)
    ] = [240, 145, 55]
    colored[
        (traversability >= 100) & (traversability < 200)
    ] = [235, 205, 65]
    colored[traversability >= 200] = [65, 180, 110]

    return colored
