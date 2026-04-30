"""
IoU (Intersection over Union) Metric for Crack Mask Pairs
==========================================================
Computes the IoU between two binary crack masks that share a known
geometric relationship (homography from SIFT matching).

Workflow:
    1. Load Mask A and Mask B (binary outputs from segmentation model).
    2. Build a shared canvas large enough to contain both masks when
       aligned by their homography.
    3. Warp both masks onto this common canvas.
    4. Identify the spatial overlap region where both images contribute pixels.
       For adjacent tiles with zero pixel overlap, a boundary band is used.
    5. Compute IoU = Intersection / Union on the binary masks within the
       overlap region.
"""

import os
import cv2
import pickle
import numpy as np


# Width (in pixels) of the boundary band used for adjacent tiles that
# have zero natural pixel overlap.  Each image's coverage is dilated by
# this amount so their boundary zones intersect.
BOUNDARY_BAND_PX = 10


def compute_pairwise_iou(mask_a: np.ndarray, mask_b: np.ndarray,
                         homography: np.ndarray) -> dict:
    """
    Compute IoU between two binary crack masks after warping both
    onto a shared canvas aligned by the homography.

    Parameters
    ----------
    mask_a : np.ndarray
        Binary mask of the crack in Image A (H×W, values 0 or 255).
    mask_b : np.ndarray
        Binary mask of the crack in Image B (H×W, values 0 or 255).
    homography : np.ndarray
        3×3 homography matrix that maps Image A's coordinates → Image B's
        coordinate system (as stored in the adjacency graph).

    Returns
    -------
    dict with keys:
        "iou"               : float  — Intersection over Union score [0, 1]
        "intersection_area" : int    — Number of pixels in intersection
        "union_area"        : int    — Number of pixels in union
        "overlap_area"      : int    — Total pixels in the overlapping region
        "boundary_band"     : bool   — True if a boundary band was used
    """
    h_a, w_a = mask_a.shape[:2]
    h_b, w_b = mask_b.shape[:2]

    # Transforms in Image A's coordinate system
    M_a = np.eye(3, dtype=np.float64)                    # A stays in place
    M_b_to_a = np.linalg.inv(homography)                 # B warped into A's space

    # --- Step 1: Compute a shared canvas that fits both images ---
    corners_a = np.float32([[0, 0], [w_a, 0], [w_a, h_a], [0, h_a]]).reshape(-1, 1, 2)
    corners_b = np.float32([[0, 0], [w_b, 0], [w_b, h_b], [0, h_b]]).reshape(-1, 1, 2)
    warped_corners_b = cv2.perspectiveTransform(corners_b, M_b_to_a)

    all_corners = np.concatenate([corners_a, warped_corners_b], axis=0)
    [xmin, ymin] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
    [xmax, ymax] = np.int32(all_corners.max(axis=0).ravel() + 0.5)

    canvas_w = xmax - xmin
    canvas_h = ymax - ymin

    # Safety check
    if canvas_w > 20000 or canvas_h > 20000 or canvas_w <= 0 or canvas_h <= 0:
        return _empty_result()

    # Translation to shift everything into positive coordinates
    T = np.array([[1, 0, -xmin],
                  [0, 1, -ymin],
                  [0, 0, 1]], dtype=np.float64)

    # --- Step 2: Warp both masks onto the shared canvas ---
    warped_a = cv2.warpPerspective(mask_a, T @ M_a, (canvas_w, canvas_h),
                                   flags=cv2.INTER_NEAREST,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    warped_b = cv2.warpPerspective(mask_b, T @ M_b_to_a, (canvas_w, canvas_h),
                                   flags=cv2.INTER_NEAREST,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # --- Step 3: Compute coverage maps and find overlap ---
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

    # For adjacent tiles with zero natural overlap, create a boundary band
    # by dilating each coverage map so their edges intersect.
    if overlap_area == 0:
        kernel = np.ones((2 * BOUNDARY_BAND_PX + 1, 2 * BOUNDARY_BAND_PX + 1), np.uint8)
        cov_a_d = cv2.dilate(cov_a, kernel)
        cov_b_d = cv2.dilate(cov_b, kernel)
        overlap = cv2.bitwise_and(cov_a_d, cov_b_d)
        overlap_area = int(np.count_nonzero(overlap))
        used_band = True

    if overlap_area == 0:
        return _empty_result()

    # --- Step 4: Crop both masks to the overlap region and compute IoU ---
    # For adjacent tiles with zero natural overlap, the crack pixels from each
    # tile sit on opposite sides of the boundary seam and will never share the
    # same pixel coordinates.  We dilate both crack masks so they extend into
    # the shared boundary band — IoU then measures crack continuity at the seam.
    if used_band:
        dilate_k = np.ones((2 * BOUNDARY_BAND_PX + 1, 2 * BOUNDARY_BAND_PX + 1), np.uint8)
        warped_a = cv2.dilate(warped_a, dilate_k)
        warped_b = cv2.dilate(warped_b, dilate_k)

    bin_a = ((warped_a > 127) & (overlap > 0)).astype(np.uint8)
    bin_b = ((warped_b > 127) & (overlap > 0)).astype(np.uint8)

    intersection = cv2.bitwise_and(bin_a, bin_b)
    union = cv2.bitwise_or(bin_a, bin_b)

    intersection_area = int(np.count_nonzero(intersection))
    union_area = int(np.count_nonzero(union))

    iou = intersection_area / union_area if union_area > 0 else 0.0

    return {
        "iou": iou,
        "intersection_area": intersection_area,
        "union_area": union_area,
        "overlap_area": overlap_area,
        "boundary_band": used_band,
    }


def _empty_result() -> dict:
    return {
        "iou": 0.0,
        "intersection_area": 0,
        "union_area": 0,
        "overlap_area": 0,
        "boundary_band": False,
    }


def compute_all_iou(mask_dir: str, adjacency_path: str) -> list[dict]:
    """
    Compute IoU for every matched pair in the adjacency graph.

    Parameters
    ----------
    mask_dir : str
        Directory containing the binary mask PNGs (test_program/binary_masks).
    adjacency_path : str
        Path to the serialized adjacency graph pickle.

    Returns
    -------
    list of dicts, each containing:
        "image_a", "image_b", "iou", "intersection_area",
        "union_area", "overlap_area", "boundary_band"
    """
    if not os.path.exists(adjacency_path):
        print(f"[ERROR] Adjacency graph not found at {adjacency_path}")
        return []

    with open(adjacency_path, 'rb') as f:
        adjacency_graph = pickle.load(f)

    # Track processed pairs to avoid duplicate computation (A→B and B→A)
    processed = set()
    results = []

    for img_name, neighbors in adjacency_graph.items():
        for edge in neighbors:
            neighbor = edge['adjacent_to']
            pair_key = tuple(sorted([img_name, neighbor]))

            if pair_key in processed:
                continue
            processed.add(pair_key)

            # Load masks
            mask_a_path = os.path.join(mask_dir, img_name + ".png")
            mask_b_path = os.path.join(mask_dir, neighbor + ".png")

            if not os.path.exists(mask_a_path):
                print(f"  [WARN] Mask not found: {mask_a_path}")
                continue
            if not os.path.exists(mask_b_path):
                print(f"  [WARN] Mask not found: {mask_b_path}")
                continue

            mask_a = cv2.imread(mask_a_path, cv2.IMREAD_GRAYSCALE)
            mask_b = cv2.imread(mask_b_path, cv2.IMREAD_GRAYSCALE)

            if mask_a is None or mask_b is None:
                print(f"  [WARN] Failed to read masks for pair ({img_name}, {neighbor})")
                continue

            homography = edge['homography']
            metrics = compute_pairwise_iou(mask_a, mask_b, homography)

            result = {
                "image_a": img_name,
                "image_b": neighbor,
                **metrics,
            }
            results.append(result)

            band_note = " [boundary band]" if metrics['boundary_band'] else ""
            print(f"  {img_name} <-> {neighbor}:  "
                  f"IoU = {metrics['iou']:.4f}  "
                  f"(intersection={metrics['intersection_area']}, "
                  f"union={metrics['union_area']}, "
                  f"overlap={metrics['overlap_area']}){band_note}")

    # Print aggregate summary
    if results:
        ious = [r['iou'] for r in results]
        print(f"\n  Mean IoU : {np.mean(ious):.4f}")
        print(f"  Min IoU  : {np.min(ious):.4f}")
        print(f"  Max IoU  : {np.max(ious):.4f}")

    return results


if __name__ == "__main__":
    # Example usage - in production, use main.py which provides all paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.dirname(script_dir)
    project_root = os.path.dirname(src_dir)

    mask_dir = os.path.join(project_root, "test_program", "binary_masks")
    adjacency_path = os.path.join(project_root, "test_program", "adjacency_graph.pkl")

    print("Computing IoU for all matched pairs...\n")
    compute_all_iou(mask_dir, adjacency_path)
