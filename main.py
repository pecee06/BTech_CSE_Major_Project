"""
Wall Crack Segmentation & Stitching Pipeline
=============================================
Single-step demonstration workflow that chains all modules:
    1. Generate binary masks   (src/generate_binary_mask.py)
    2. Extract SIFT keypoints  (src/detect_keypoint.py)
    3. Match keypoint pairs    (src/match_keypoints.py)
    4. Warp & stitch masks     (src/warp_masks.py)

Usage:
    Place input images in  test_program/input/
    Run this script and choose:
        [P] Process  — runs the full pipeline and outputs stitched masks
        [C] Clear    — deletes all contents from input, output, and stitched_masks
"""

import os
import sys
import shutil
import pickle
import time

# ---------------------------------------------------------------------------
# Resolve paths relative to this script (project root)
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_DIR      = os.path.join(PROJECT_ROOT, "src")
MODEL_PATH   = os.path.join(PROJECT_ROOT, "model", "best.onnx")
DATA_DIR     = os.path.join(PROJECT_ROOT, "data")
TST_PROG      = os.path.join(PROJECT_ROOT, "test_program")

INPUT_DIR       = os.path.join(TST_PROG, "input")
BIN_MASK_DIR      = os.path.join(TST_PROG, "binary_masks")
OUTPUT_DIR    = os.path.join(TST_PROG, "output")
FEATURES_PATH   = os.path.join(TST_PROG, "sift_features.pkl")
ADJACENCY_PATH  = os.path.join(TST_PROG, "adjacency_graph.pkl")

# Add src/ to the module search path so we can import our modules directly
sys.path.insert(0, SRC_DIR)

from generate_binary_mask import process_images
from detect_keypoint import extract_keypoints_and_descriptors
from match_keypoints import load_features, match_all_pairs
from warp_masks import warp_and_stitch_masks
from metrics.iou import compute_all_iou
from metrics.ssim import compute_all_ssim


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------
def _separator(title: str) -> None:
    """Print a visible section separator."""
    width = 60
    print(f"\n{'=' * width}")
    print(f"  {title}")
    print(f"{'=' * width}\n")


def _count_images(directory: str) -> int:
    """Count image files in a directory."""
    if not os.path.isdir(directory):
        return 0
    exts = ('.jpg', '.jpeg', '.png', '.bmp')
    return sum(1 for f in os.listdir(directory) if f.lower().endswith(exts))


def _clear_directory(directory: str) -> int:
    """Delete all files inside a directory. Returns number of items removed."""
    if not os.path.isdir(directory):
        return 0
    items = os.listdir(directory)
    for item in items:
        path = os.path.join(directory, item)
        if os.path.isfile(path):
            os.remove(path)
        elif os.path.isdir(path):
            shutil.rmtree(path)
    return len(items)


# ---------------------------------------------------------------------------
# Workflow: Process
# ---------------------------------------------------------------------------
def run_pipeline() -> None:
    """Execute the full crack segmentation & stitching pipeline."""

    # Ensure all directories exist
    for d in [INPUT_DIR, BIN_MASK_DIR, OUTPUT_DIR]:
        os.makedirs(d, exist_ok=True)

    # Pre-flight check — make sure there are images to process
    img_count = _count_images(INPUT_DIR)
    if img_count == 0:
        print(f"[ERROR] No images found in {INPUT_DIR}")
        print("        Please paste your input images into the input folder and try again.")
        return

    print(f"Found {img_count} image(s) in {INPUT_DIR}\n")
    start_time = time.time()

    # ------------------------------------------------------------------
    # Step 1: Generate binary masks via YOLO-ONNX segmentation model
    # ------------------------------------------------------------------
    _separator("Step 1 / 4 — Generating Binary Masks")
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model not found at {MODEL_PATH}")
        return
    process_images(MODEL_PATH, INPUT_DIR, BIN_MASK_DIR)

    mask_count = _count_images(BIN_MASK_DIR)
    if mask_count == 0:
        print("[ERROR] No masks were generated. Check the model or input images.")
        return
    print(f"\n[OK] {mask_count} binary mask(s) generated in {BIN_MASK_DIR}")

    # ------------------------------------------------------------------
    # Step 2: Extract SIFT keypoints and crack boundaries
    # ------------------------------------------------------------------
    _separator("Step 2 / 4 — Extracting SIFT Keypoints")
    extract_keypoints_and_descriptors(INPUT_DIR, BIN_MASK_DIR, FEATURES_PATH)
    print(f"\n[OK] Features saved to {FEATURES_PATH}")

    # ------------------------------------------------------------------
    # Step 3: Pairwise keypoint matching (3-tier strategy)
    # ------------------------------------------------------------------
    _separator("Step 3 / 4 — Matching Keypoint Pairs")
    sift_data = load_features(FEATURES_PATH)
    adjacency = match_all_pairs(sift_data)

    # Save the adjacency graph for step 4
    with open(ADJACENCY_PATH, 'wb') as f:
        pickle.dump(adjacency, f)

    # Quick summary
    matched_pairs = sum(1 for v in adjacency.values() if v) // 2
    print(f"\n[OK] {matched_pairs} matched pair(s) found.")
    print(f"     Adjacency graph saved to {ADJACENCY_PATH}")

    # ------------------------------------------------------------------
    # Step 4: Warp and stitch masks
    # ------------------------------------------------------------------
    _separator("Step 4 / 4 — Warping & Stitching Masks")
    warp_and_stitch_masks(BIN_MASK_DIR, ADJACENCY_PATH, OUTPUT_DIR)

    # ------------------------------------------------------------------
    # Done
    # ------------------------------------------------------------------
    elapsed = time.time() - start_time
    _separator("Pipeline Complete")
    stitched_count = _count_images(OUTPUT_DIR)
    print(f"  Input images   : {img_count}")
    print(f"  Binary masks   : {mask_count}")
    print(f"  Stitched masks : {stitched_count}")
    print(f"  Time elapsed   : {elapsed:.1f}s")
    print(f"\n  Results saved in: {OUTPUT_DIR}")


# ---------------------------------------------------------------------------
# Workflow: Metrics
# ---------------------------------------------------------------------------
def run_metrics() -> None:
    """Compute and display IoU and SSIM metrics for all matched pairs."""

    # Pre-flight checks
    if not os.path.exists(ADJACENCY_PATH):
        print("[ERROR] Adjacency graph not found.")
        print("        Run the pipeline (option P) first to generate matched pairs.")
        return

    if not os.path.isdir(BIN_MASK_DIR) or _count_images(BIN_MASK_DIR) == 0:
        print("[ERROR] No binary masks found in the output folder.")
        print("        Run the pipeline (option P) first.")
        return

    # ---- IoU ----
    _separator("IoU — Intersection over Union")
    iou_results = compute_all_iou(BIN_MASK_DIR, ADJACENCY_PATH)

    if not iou_results:
        print("  No IoU results (no matched pairs with valid masks).")

    # ---- SSIM ----
    _separator("SSIM — Structural Similarity (crack region)")
    ssim_results = compute_all_ssim(INPUT_DIR, BIN_MASK_DIR, ADJACENCY_PATH)

    if not ssim_results:
        print("  No SSIM results (no matched pairs with valid images/masks).")

    # ---- Combined summary table ----
    if iou_results or ssim_results:
        _separator("Metrics Summary")

        # Build a lookup from pair key → metrics
        pair_metrics = {}
        for r in iou_results:
            key = tuple(sorted([r['image_a'], r['image_b']]))
            pair_metrics.setdefault(key, {})['iou'] = r['iou']
        for r in ssim_results:
            key = tuple(sorted([r['image_a'], r['image_b']]))
            pair_metrics.setdefault(key, {})['ssim'] = r['ssim']

        # Print table
        header = f"  {'Pair':<45} {'IoU':>8}  {'SSIM':>8}"
        print(header)
        print(f"  {'-' * 45} {'-' * 8}  {'-' * 8}")
        for (a, b), m in sorted(pair_metrics.items()):
            iou_str = f"{m['iou']:.4f}" if 'iou' in m else "  N/A "
            ssim_str = f"{m['ssim']:.4f}" if 'ssim' in m else "  N/A "
            print(f"  {a} ↔ {b:<25} {iou_str:>8}  {ssim_str:>8}")


# ---------------------------------------------------------------------------
# Workflow: Clear
# ---------------------------------------------------------------------------
def run_clear() -> None:
    """Delete contents of input, output, and stitched_masks folders + intermediates."""
    _separator("Clearing All Data")

    dirs_to_clear = {
        "Input images":   INPUT_DIR,
        "Output masks":   BIN_MASK_DIR,
        "Stitched masks": OUTPUT_DIR,
    }

    total_removed = 0
    for label, path in dirs_to_clear.items():
        removed = _clear_directory(path)
        total_removed += removed
        status = f"{removed} item(s) removed" if removed else "already empty"
        print(f"  {label:20s} ({os.path.relpath(path, PROJECT_ROOT)}) — {status}")

    # Remove intermediate pickle files
    for pkl in [FEATURES_PATH, ADJACENCY_PATH]:
        if os.path.exists(pkl):
            os.remove(pkl)
            total_removed += 1
            print(f"  {'Intermediate':20s} ({os.path.relpath(pkl, PROJECT_ROOT)}) — removed")

    print(f"\n[OK] Cleared {total_removed} item(s) total. Workspace is clean.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    _separator("Wall Crack Segmentation & Stitching Pipeline")

    print("  [P] Process  — Run the full segmentation & stitching pipeline")
    print("  [M] Metrics  — Compute IoU & SSIM for matched pairs")
    print("  [C] Clear    — Delete all input, output, and stitched data")
    print("  [Q] Quit\n")

    while True:
        choice = input("  Enter your choice (P / M / C / Q): ").strip().upper()

        if choice == 'P':
            run_pipeline()
            break
        elif choice == 'M':
            run_metrics()
            break
        elif choice == 'C':
            confirm = input("  Are you sure? This will delete all data. (Y/N): ").strip().upper()
            if confirm == 'Y':
                run_clear()
            else:
                print("  Clear cancelled.")
            break
        elif choice == 'Q':
            print("  Exiting.")
            break
        else:
            print("  Invalid choice. Please enter P, M, C, or Q.\n")


if __name__ == "__main__":
    main()
