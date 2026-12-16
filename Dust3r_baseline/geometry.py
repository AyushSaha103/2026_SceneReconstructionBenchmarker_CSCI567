"""Track upstream 512-pixel resize/crop; score both models at the same original pixels."""

import hashlib

import numpy as np
from scipy.ndimage import map_coordinates

PROTOCOL = "anchor_pixel_correspondence_v1_dust3r_common_crop_v1"


def image_transform(width, height):
    """Match pinned dust3r.utils.image.load_images(size=512, patch_size=16).

    Pixel-center coordinates: q = A @ [u, v, 1]. This adapter intentionally
    supports only the frozen experiment's landscape 518x392 source images.
    The actual upstream loader still performs all image preprocessing.
    """
    if (width, height) != (518, 392):
        raise ValueError("This baseline requires the frozen 518x392 input grid")
    resized_width, resized_height = 512, round(height * 512 / width)
    crop_width = (resized_width // 16) * 16
    crop_height = (resized_height // 16) * 16
    left = resized_width // 2 - crop_width // 2
    top = resized_height // 2 - crop_height // 2
    sx, sy = resized_width / width, resized_height / height
    matrix = np.array([[sx, 0, (sx - 1) / 2 - left],
                       [0, sy, (sy - 1) / 2 - top], [0, 0, 1.]])
    return matrix, (crop_height, crop_width)


def coordinates(width, height):
    matrix, (out_height, out_width) = image_transform(width, height)
    v, u = np.indices((height, width), dtype=float)
    x = matrix[0, 0] * u + matrix[0, 2]
    y = matrix[1, 1] * v + matrix[1, 2]
    valid = (x >= 0) & (x <= out_width - 1) & (y >= 0) & (y <= out_height - 1)
    return matrix, np.array([y, x]), valid


def common_target(target):
    """Keep GT and stride-8 shared-mask samples on their original pixel grid."""
    matrix, _, valid = coordinates(target["width"], target["height"])
    columns, rows = target["pixels"].T
    keep = valid[rows, columns]
    if keep.sum() < 4:
        raise ValueError("Too few GT pixels inside the shared preprocessing region")
    result = dict(target)
    for key in ("points", "pixels", "depth", "sharedPoints"):
        result[key] = target[key][keep]
    result["identity"] = hashlib.sha256(
        (target["identity"] + PROTOCOL).encode() + matrix.tobytes() + keep.tobytes()
    ).hexdigest()
    result["originalTargetPointCount"] = len(keep)
    return result


def restore_original_grid(prediction, width=518, height=392):
    """Interpolate predictions, never GT, at corresponding original pixel centers.

    Out-of-crop pixels remain NaN and are excluded geometrically by common_target;
    invalid predictions *inside* that fixed region still count against coverage.
    """
    matrix, sample_coordinates, _ = coordinates(width, height)
    expected_shape = image_transform(width, height)[1]
    if prediction["depth"].shape != expected_shape or prediction["world_points"].shape != (*expected_shape, 3):
        raise ValueError("Upstream preprocessing/output shape changed; do not silently resize it")
    def sample(array):
        return map_coordinates(np.asarray(array, dtype=float), sample_coordinates,
                               order=1, mode="constant", cval=np.nan, prefilter=False)
    return {
        "depth": sample(prediction["depth"]),
        "world_points": np.stack([sample(prediction["world_points"][..., i]) for i in range(3)], axis=-1),
        "world_to_camera": prediction["world_to_camera"],
        "intrinsics": np.linalg.inv(matrix) @ prediction["intrinsics"],
    }


def crop_description():
    matrix, shape = image_transform(518, 392)
    return {"protocol": PROTOCOL, "originalSizeWH": [518, 392], "resizedSizeWH": [512, 387],
            "cropLeftTop": [0, 1], "modelSizeHW": list(shape), "originalToModel": matrix.tolist(),
            "sampling": "bilinear_predictions_at_original_pixel_centers_no_GT_interpolation"}
