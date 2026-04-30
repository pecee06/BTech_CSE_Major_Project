"""
SSIM (Structural Similarity Index) Metric for Crack Regions
============================================================
Computes mask-guided SSIM between two raw images in the overlapping
region defined by their homography, evaluating only crack pixels.

Workflow:
    1. Build a shared canvas large enough for both images when aligned
       by their homography.
    2. Warp both raw images and both crack masks onto this canvas.
    3. Identify the overlap where both images contribute pixels.
       For adjacent tiles with zero overlap, a boundary band is used.
    4. Use the union of the binary crack masks to select only crack pixels
       within the overlap — all blank concrete is ignored.
    5. Compute SSIM on the crack-only region using the standard formula
       with Gaussian-weighted local statistics (implemented via OpenCV).

SSIM Formula (per window):
    SSIM(x, y) = (2·μx·μy + C1)(2·σxy + C2) / ((μx² + μy² + C1)(σx² + σy² + C2))
    where C1 = (K1·L)², C2 = (K2·L)², L = 255 (dynamic range)
"""

import os
import cv2
import pickle
import numpy as np


# Width (in pixels) of the boundary band for adjacent (zero-overlap) tiles.
BOUNDARY_BAND_PX = 10


# ---------------------------------------------------------------------------
# Core SSIM computation (OpenCV-based)
# ---------------------------------------------------------------------------
def _ssim_map(img_a: np.ndarray, img_b: np.ndarray,
              k1: float = 0.01, k2: float = 0.03,
              win_size: int = 11) -> np.ndarray:
    """
    Compute the per-pixel SSIM map between two grayscale images using
    Gaussian-weighted local statistics via OpenCV's GaussianBlur.

    Parameters
    ----------
    img_a, img_b : np.ndarray
        Grayscale images (same shape), dtype float64.
    k1, k2 : float
        Stabilization constants (standard defaults).
    win_size : int
        Size of the Gaussian window (must be odd).

    Returns
    -------
    np.ndarray — SSIM map (same shape as inputs), values in [-1, 1].
    """
    L = 255.0  # dynamic range for 8-bit images
    C1 = (k1 * L) ** 2
    C2 = (k2 * L) ** 2

    img_a = img_a.astype(np.float64)
    img_b = img_b.astype(np.float64)

    # Gaussian-weighted local means
    mu_a = cv2.GaussianBlur(img_a, (win_size, win_size), 1.5)
    mu_b = cv2.GaussianBlur(img_b, (win_size, win_size), 1.5)

    mu_a_sq = mu_a ** 2
    mu_b_sq = mu_b ** 2
    mu_ab = mu_a * mu_b

    # Gaussian-weighted local variances and covariance
    sigma_a_sq = cv2.GaussianBlur(img_a ** 2, (win_size, win_size), 1.5) - mu_a_sq
    sigma_b_sq = cv2.GaussianBlur(img_b ** 2, (win_size, win_size), 1.5) - mu_b_sq
    sigma_ab = cv2.GaussianBlur(img_a * img_b, (win_size, win_size), 1.5) - mu_ab

    # SSIM formula
    numerator = (2.0 * mu_ab + C1) * (2.0 * sigma_ab + C2)
    denominator = (mu_a_sq + mu_b_sq + C1) * (sigma_a_sq + sigma_b_sq + C2)

    ssim_map = numerator / denominator
    return ssim_map


# ---------------------------------------------------------------------------
# Pairwise SSIM with mask-guided ROI (shared canvas approach)
# ---------------------------------------------------------------------------
def compute_pairwise_ssim(img_a: np.ndarray, img_b: np.ndarray,
                          mask_a: np.ndarray, mask_b: np.ndarray,
                          homography: np.ndarray) -> dict:
    """
    Compute SSIM between two raw images, restricted to crack pixels
    in their overlapping region on a shared canvas.

    Parameters
    ----------
    img_a : np.ndarray
        Raw grayscale image A (H×W).
    img_b : np.ndarray
        Raw grayscale image B (H×W).
    mask_a : np.ndarray
        Binary crack mask for Image A (H×W, values 0 or 255).
    mask_b : np.ndarray
        Binary crack mask for Image B (H×W, values 0 or 255).
    homography : np.ndarray
        3×3 matrix mapping Image A's coords → Image B's coords
        (as stored in the adjacency graph).

    Returns
    -------
    dict with keys:
        "ssim"           : float  — Mean SSIM over crack pixels [−1, 1]
        "crack_pixels"   : int    — Number of crack pixels evaluated
        "overlap_area"   : int    — Total pixels in the overlap region
        "boundary_band"  : bool   — True if a boundary band was used
    """
    h_a, w_a = img_a.shape[:2]
    h_b, w_b = img_b.shape[:2]

    # Transforms in Image A's coordinate system
    M_a = np.eye(3, dtype=np.float64)
    M_b_to_a = np.linalg.inv(homography)

    # --- Step 1: Compute shared canvas bounds ---
    corners_a = np.float32([[0, 0], [w_a, 0], [w_a, h_a], [0, h_a]]).reshape(-1, 1, 2)
    corners_b = np.float32([[0, 0], [w_b, 0], [w_b, h_b], [0, h_b]]).reshape(-1, 1, 2)
    warped_corners_b = cv2.perspectiveTransform(corners_b, M_b_to_a)

    all_corners = np.concatenate([corners_a, warped_corners_b], axis=0)
    [xmin, ymin] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
    [xmax, ymax] = np.int32(all_corners.max(axis=0).ravel() + 0.5)

    canvas_w = xmax - xmin
    canvas_h = ymax - ymin

    if canvas_w > 20000 or canvas_h > 20000 or canvas_w <= 0 or canvas_h <= 0:
        return _empty_result()

    T = np.array([[1, 0, -xmin],
                  [0, 1, -ymin],
                  [0, 0, 1]], dtype=np.float64)

    # --- Step 2: Warp images and masks onto shared canvas ---
    warped_img_a = cv2.warpPerspective(img_a, T @ M_a, (canvas_w, canvas_h),
                                       flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    warped_img_b = cv2.warpPerspective(img_b, T @ M_b_to_a, (canvas_w, canvas_h),
                                       flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    warped_mask_a = cv2.warpPerspective(mask_a, T @ M_a, (canvas_w, canvas_h),
                                        flags=cv2.INTER_NEAREST,
                                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    warped_mask_b = cv2.warpPerspective(mask_b, T @ M_b_to_a, (canvas_w, canvas_h),
                                        flags=cv2.INTER_NEAREST,
                                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # --- Step 3: Compute coverage and overlap ---
    cov_a = cv2.warpPerspective(np.ones((h_a, w_a), dtype=np.uint8) * 255,
                                T @ M_a, (canvas_w, canvas_h),
                                flags=cv2.INTER_NEAREST,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    cov_b = cv2.warpPerspective(np.ones((h_b, w_b), dtype=np.uint8) * 255,
                                T @ M_b_to_a, (canvas_w, canvas_h),
                                flags=cv2.INTER_NEAREST,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    overlap = cv2.bitwise_and(cov_a, cov_b)
    overlap_area = int(np.count_nonzero(overlap))
    used_band = False

    # For adjacent tiles with zero overlap, create a boundary band
    if overlap_area == 0:
        kernel = np.ones((2 * BOUNDARY_BAND_PX + 1, 2 * BOUNDARY_BAND_PX + 1), np.uint8)
        cov_a_d = cv2.dilate(cov_a, kernel)
        cov_b_d = cv2.dilate(cov_b, kernel)
        overlap = cv2.bitwise_and(cov_a_d, cov_b_d)
        overlap_area = int(np.count_nonzero(overlap))
        used_band = True

    if overlap_area == 0:
        return _empty_result()

    # --- Step 4: Mask-guided ROI — crack pixels in overlap only ---
    # For adjacent tiles, dilate crack masks so they extend across the seam
    # (same rationale as the IoU module).
    if used_band:
        dilate_k = np.ones((2 * BOUNDARY_BAND_PX + 1, 2 * BOUNDARY_BAND_PX + 1), np.uint8)
        warped_mask_a = cv2.dilate(warped_mask_a, dilate_k)
        warped_mask_b = cv2.dilate(warped_mask_b, dilate_k)

    crack_roi = cv2.bitwise_or(warped_mask_a, warped_mask_b)
    crack_roi = cv2.bitwise_and(crack_roi, overlap)

    crack_pixels = int(np.count_nonzero(crack_roi))
    if crack_pixels == 0:
        return {"ssim": 0.0, "crack_pixels": 0,
                "overlap_area": overlap_area, "boundary_band": used_band}

    # --- Step 5: Compute SSIM on the shared canvas, then extract crack values ---
    ssim_full = _ssim_map(warped_img_a, warped_img_b)

    crack_mask_bool = crack_roi > 0
    ssim_values = ssim_full[crack_mask_bool]
    mean_ssim = float(np.mean(ssim_values))

    return {
        "ssim": mean_ssim,
        "crack_pixels": crack_pixels,
        "overlap_area": overlap_area,
        "boundary_band": used_band,
    }


def _empty_result() -> dict:
    return {
        "ssim": 0.0,
        "crack_pixels": 0,
        "overlap_area": 0,
        "boundary_band": False,
    }


# ---------------------------------------------------------------------------
# Batch computation over all matched pairs
# ---------------------------------------------------------------------------
def compute_all_ssim(input_dir: str, mask_dir: str,
                     adjacency_path: str) -> list[dict]:
    """
    Compute mask-guided SSIM for every matched pair in the adjacency graph.

    Parameters
    ----------
    input_dir : str
        Directory containing raw input images (test_program/input).
    mask_dir : str
        Directory containing binary mask PNGs (test_program/binary_masks).
    adjacency_path : str
        Path to the serialized adjacency graph pickle.

    Returns
    -------
    list of dicts, each containing:
        "image_a", "image_b", "ssim", "crack_pixels",
        "overlap_area", "boundary_band"
    """
    if not os.path.exists(adjacency_path):
        print(f"[ERROR] Adjacency graph not found at {adjacency_path}")
        return []

    with open(adjacency_path, 'rb') as f:
        adjacency_graph = pickle.load(f)

    # Track processed pairs to avoid duplicate computation
    processed = set()
    results = []

    for img_name, neighbors in adjacency_graph.items():
        for edge in neighbors:
            neighbor = edge['adjacent_to']
            pair_key = tuple(sorted([img_name, neighbor]))

            if pair_key in processed:
                continue
            processed.add(pair_key)

            # Locate raw images (try common extensions)
            img_a_path = _find_image(input_dir, img_name)
            img_b_path = _find_image(input_dir, neighbor)

            if img_a_path is None:
                print(f"  [WARN] Raw image not found for {img_name}")
                continue
            if img_b_path is None:
                print(f"  [WARN] Raw image not found for {neighbor}")
                continue

            # Locate masks
            mask_a_path = os.path.join(mask_dir, img_name + ".png")
            mask_b_path = os.path.join(mask_dir, neighbor + ".png")

            if not os.path.exists(mask_a_path) or not os.path.exists(mask_b_path):
                print(f"  [WARN] Mask not found for pair ({img_name}, {neighbor})")
                continue

            # Read everything as grayscale
            img_a = cv2.imread(img_a_path, cv2.IMREAD_GRAYSCALE)
            img_b = cv2.imread(img_b_path, cv2.IMREAD_GRAYSCALE)
            mask_a = cv2.imread(mask_a_path, cv2.IMREAD_GRAYSCALE)
            mask_b = cv2.imread(mask_b_path, cv2.IMREAD_GRAYSCALE)

            if any(x is None for x in [img_a, img_b, mask_a, mask_b]):
                print(f"  [WARN] Failed to read images for pair ({img_name}, {neighbor})")
                continue

            homography = edge['homography']
            metrics = compute_pairwise_ssim(img_a, img_b, mask_a, mask_b, homography)

            result = {
                "image_a": img_name,
                "image_b": neighbor,
                **metrics,
            }
            results.append(result)

            band_note = " [boundary band]" if metrics['boundary_band'] else ""
            print(f"  {img_name} <-> {neighbor}:  "
                  f"SSIM = {metrics['ssim']:.4f}  "
                  f"(crack_pixels={metrics['crack_pixels']}, "
                  f"overlap={metrics['overlap_area']}){band_note}")

    # Aggregate summary
    if results:
        ssims = [r['ssim'] for r in results]
        print(f"\n  Mean SSIM : {np.mean(ssims):.4f}")
        print(f"  Min  SSIM : {np.min(ssims):.4f}")
        print(f"  Max  SSIM : {np.max(ssims):.4f}")

    return results


def _find_image(directory: str, base_name: str) -> str | None:
    """Find a raw image file by base name, trying common extensions."""
    for ext in ('.jpg', '.jpeg', '.png', '.bmp'):
        path = os.path.join(directory, base_name + ext)
        if os.path.exists(path):
            return path
    return None


if __name__ == "__main__":
    # Example usage - in production, use main.py which provides all paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.dirname(script_dir)
    project_root = os.path.dirname(src_dir)

    input_dir = os.path.join(project_root, "test_program", "input")
    mask_dir = os.path.join(project_root, "test_program", "binary_masks")
    adjacency_path = os.path.join(project_root, "test_program", "adjacency_graph.pkl")

    print("Computing mask-guided SSIM for all matched pairs...\n")
    compute_all_ssim(input_dir, mask_dir, adjacency_path)
