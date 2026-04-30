import pickle
import cv2
import numpy as np
import itertools
import os
import re
from collections import Counter

LOWE_RATIO = 0.85


def load_features(filepath):
    with open(filepath, 'rb') as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# Tier 1: Grid Coordinate Matching (for CRACK500-style tiles)
# ---------------------------------------------------------------------------
def _try_grid_coordinates(img1_name, img2_name, data1, data2):
    """
    If filenames contain grid coordinates (e.g., CRACK500_..._1281_721),
    compute the exact translation from the coordinate difference.
    Then run SIFT matching to find all keypoints consistent with this
    known translation, so they can be visualized on the stitched output.
    Returns (M_3x3, score, src_pts, dst_pts) or (None, 0, None, None).
    """
    m1 = re.search(r'_(\d+)_(\d+)$', img1_name)
    m2 = re.search(r'_(\d+)_(\d+)$', img2_name)
    
    if not (m1 and m2):
        return None, 0, None, None
    
    x1, y1 = int(m1.group(1)), int(m1.group(2))
    x2, y2 = int(m2.group(1)), int(m2.group(2))
    dx_orig, dy_orig = x2 - x1, y2 - y1
    
    # Only use if tiles are roughly one tile apart
    if not ((abs(dx_orig) > 100 or abs(dy_orig) > 100) and
            (abs(dx_orig) < 2000 and abs(dy_orig) < 2000)):
        return None, 0, None, None
    
    # Compute scale dynamically from actual image dimensions.
    # Filenames encode positions in the original 640x640 grid,
    # but the images may have been resized.
    img_h, img_w = data1.get('image_size', (448, 448))
    scale = img_w / 640.0
    dx = dx_orig * scale
    dy = dy_orig * scale
    
    print(f"  Tier 1 (Grid): dx={dx:.1f}, dy={dy:.1f} (scale={scale:.3f})")
    
    # M maps img1 coordinates to img2's coordinate space
    M = np.array([
        [1.0, 0.0, -dx],
        [0.0, 1.0, -dy],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)
    
    # Run SIFT matching to find keypoints consistent with the known translation.
    # The grid translation is exact, so we use it as ground truth and collect
    # all SIFT keypoint pairs whose displacement agrees (within tolerance).
    src_pts, dst_pts = _find_consistent_sift_points(data1, data2, dx, dy)
    
    # For zero-overlap grid tiles, SIFT typically finds no cross-tile matches.
    # Fall back to crack boundary crossing points — the actual pixels where the
    # crack exits one tile and enters the adjacent tile.
    if len(src_pts) == 0:
        src_pts, dst_pts = _crack_boundary_points(data1, data2, dx, dy)
        print(f"    Crack boundary merge points: {len(src_pts)}")
    else:
        print(f"    Consistent SIFT keypoints: {len(src_pts)}")
    
    return M, 10, src_pts, dst_pts


def _crack_boundary_points(data1, data2, dx, dy):
    """
    For grid tiles with no pixel overlap, extract the crack boundary pixels
    where the crack exits img1 and enters img2. These represent the actual
    merge points on the stitched crack.
    
    Returns (src_pts, dst_pts) as Nx2 float32 arrays in each image's local coords.
    """
    cb1 = data1.get('crack_boundaries', {})
    cb2 = data2.get('crack_boundaries', {})
    h1, w1 = data1.get('image_size', (448, 448))
    h2, w2 = data2.get('image_size', (448, 448))
    
    src_list = []
    dst_list = []
    
    if abs(dx) > abs(dy):
        # Horizontal neighbors
        if dx > 0:
            # img2 is to the right of img1
            exit_positions = cb1.get('right', [])    # y-coords on img1's right edge
            entry_positions = cb2.get('left', [])    # y-coords on img2's left edge
            for y in exit_positions:
                src_list.append([w1 - 1, y])
            for y in entry_positions:
                dst_list.append([0, y])
        else:
            # img2 is to the left of img1
            exit_positions = cb1.get('left', [])
            entry_positions = cb2.get('right', [])
            for y in exit_positions:
                src_list.append([0, y])
            for y in entry_positions:
                dst_list.append([w2 - 1, y])
    else:
        # Vertical neighbors
        if dy > 0:
            # img2 is below img1
            exit_positions = cb1.get('bottom', [])   # x-coords on img1's bottom edge
            entry_positions = cb2.get('top', [])     # x-coords on img2's top edge
            for x in exit_positions:
                src_list.append([x, h1 - 1])
            for x in entry_positions:
                dst_list.append([x, 0])
        else:
            # img2 is above img1
            exit_positions = cb1.get('top', [])
            entry_positions = cb2.get('bottom', [])
            for x in exit_positions:
                src_list.append([x, 0])
            for x in entry_positions:
                dst_list.append([x, h2 - 1])
    
    if src_list:
        src_pts = np.array(src_list, dtype=np.float32)
    else:
        src_pts = np.empty((0, 2), dtype=np.float32)
    
    if dst_list:
        dst_pts = np.array(dst_list, dtype=np.float32)
    else:
        dst_pts = np.empty((0, 2), dtype=np.float32)
    
    return src_pts, dst_pts


def _find_consistent_sift_points(data1, data2, dx, dy, tolerance=10.0):
    """
    Run SIFT matching between two images and return all keypoint pairs
    whose displacement is consistent with the known translation (dx, dy).
    
    This is used by Tier 1 (grid) to collect real keypoints for visualization,
    since the translation itself is computed from filename coordinates.
    """
    des1 = data1.get('descriptors')
    des2 = data2.get('descriptors')
    
    if des1 is None or len(des1) < 2 or des2 is None or len(des2) < 2:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)
    
    des1 = np.float32(des1)
    des2 = np.float32(des2)
    
    bf = cv2.BFMatcher(cv2.NORM_L2)
    matches = bf.knnMatch(des1, des2, k=2)
    
    # Lowe's ratio test (relaxed to catch more points for visualization)
    good = []
    for pair in matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < 0.9 * n.distance:
                good.append(m)
    
    if not good:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)
    
    # Expected displacement: img1(x,y) + (dx,dy) = img2(x,y)
    # So dst - src should equal (dx, dy) if consistent
    expected = np.array([dx, dy], dtype=np.float32)
    
    consistent_src = []
    consistent_dst = []
    for m in good:
        src_pt = np.array(data1['keypoints'][m.queryIdx]['pt'], dtype=np.float32)
        dst_pt = np.array(data2['keypoints'][m.trainIdx]['pt'], dtype=np.float32)
        actual_disp = dst_pt - src_pt
        if np.linalg.norm(actual_disp - expected) < tolerance:
            consistent_src.append(src_pt)
            consistent_dst.append(dst_pt)
    
    if consistent_src:
        return np.array(consistent_src, dtype=np.float32), np.array(consistent_dst, dtype=np.float32)
    return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)


# ---------------------------------------------------------------------------
# Tier 2: SIFT Feature Matching
# ---------------------------------------------------------------------------
def _try_sift_matching(data1, data2, min_match_count):
    """
    Full-image SIFT with BFMatcher. Falls back through:
    Homography -> Rigid Affine -> Pure Translation consensus.
    Returns (M_3x3, inlier_count, src_inlier_pts, dst_inlier_pts) or (None, 0, None, None).
    """
    des1 = data1['descriptors']
    des2 = data2['descriptors']
    
    if des1 is None or len(des1) < 2 or des2 is None or len(des2) < 2:
        return None, 0, None, None
    
    des1 = np.float32(des1)
    des2 = np.float32(des2)
    
    # BFMatcher is more reliable than FLANN for moderate feature counts
    bf = cv2.BFMatcher(cv2.NORM_L2)
    matches = bf.knnMatch(des1, des2, k=2)
    
    # Lowe's ratio test
    good = []
    for pair in matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < LOWE_RATIO * n.distance:
                good.append(m)
    
    if len(good) < 4:
        return None, 0, None, None
    
    # Adaptive threshold: require at least 5% of good matches as inliers,
    # with a minimum floor of 8. This prevents false positives when there are
    # many spurious matches (e.g., 340 good matches but only 5 random inliers).
    adaptive_min = max(min_match_count, 8, int(len(good) * 0.05))
    
    print(f"  Tier 2 (SIFT): {len(matches)} raw, {len(good)} good (ratio={LOWE_RATIO}, min_inliers={adaptive_min})")
    
    src = np.float32([data1['keypoints'][m.queryIdx]['pt'] for m in good]).reshape(-1, 1, 2)
    dst = np.float32([data2['keypoints'][m.trainIdx]['pt'] for m in good]).reshape(-1, 1, 2)
    
    # Strategy A: Homography
    M_h, mask_h = cv2.findHomography(src, dst, cv2.RANSAC, 5.0, maxIters=2000)
    if M_h is not None:
        inl = int(np.sum(mask_h))
        det = np.linalg.det(M_h)
        if inl >= adaptive_min and 0.3 < det < 3.0:
            print(f"    Homography: {inl} inliers, det={det:.3f}")
            inlier_mask = mask_h.ravel().astype(bool)
            return M_h, inl, src[inlier_mask].reshape(-1, 2), dst[inlier_mask].reshape(-1, 2)
    
    # Strategy B: Rigid Affine
    A, mask_a = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                             ransacReprojThreshold=5.0, maxIters=2000)
    if A is not None:
        M_a = np.vstack([A, [0, 0, 1]])
        inl = int(np.sum(mask_a))
        det = np.linalg.det(M_a)
        if inl >= adaptive_min and 0.3 < abs(det) < 3.0:
            print(f"    Affine: {inl} inliers, det={det:.3f}")
            inlier_mask = mask_a.ravel().astype(bool)
            return M_a, inl, src[inlier_mask].reshape(-1, 2), dst[inlier_mask].reshape(-1, 2)
    
    # Strategy C: Translation consensus
    diffs = dst.reshape(-1, 2) - src.reshape(-1, 2)
    if len(diffs) > 0:
        rounded = np.round(diffs / 15.0) * 15.0
        counts = Counter(tuple(d) for d in rounded)
        if counts:
            best_bin, count = counts.most_common(1)[0]
            if count >= 3:
                t_c = np.array(best_bin)
                inlier_mask = np.linalg.norm(diffs - t_c, axis=1) < 20.0
                if np.sum(inlier_mask) >= adaptive_min:
                    exact_t = np.mean(diffs[inlier_mask], axis=0)
                    # Recount with same tolerance for consistency
                    final_mask = np.linalg.norm(diffs - exact_t, axis=1) < 20.0
                    inl = int(np.sum(final_mask))
                    if inl >= adaptive_min:
                        M = np.array([
                            [1.0, 0.0, exact_t[0]],
                            [0.0, 1.0, exact_t[1]],
                            [0.0, 0.0, 1.0]
                        ], dtype=np.float64)
                        print(f"    Translation: {inl} inliers, t=({exact_t[0]:.1f}, {exact_t[1]:.1f})")
                        return M, inl, src.reshape(-1, 2)[final_mask], dst.reshape(-1, 2)[final_mask]
    
    return None, 0, None, None


# ---------------------------------------------------------------------------
# Tier 3: Crack-Boundary Matching (for sequential photos, no pixel overlap)
# ---------------------------------------------------------------------------
def _try_crack_boundary_matching(data1, data2):
    """
    Checks if a crack exits one image's boundary and enters the adjacent
    image's boundary at a compatible position. If so, computes a pure
    translation that places the images side-by-side with matching crack
    endpoints.
    
    Returns (M_3x3, score, src_pts, dst_pts) or (None, 0, None, None).
    """
    cb1 = data1.get('crack_boundaries')
    cb2 = data2.get('crack_boundaries')
    
    if not cb1 or not cb2:
        return None, 0, None, None
    
    h1, w1 = data1.get('image_size', (448, 448))
    h2, w2 = data2.get('image_size', (448, 448))
    
    # Maximum allowed offset (pixels) between exit and entry centroids
    MAX_OFFSET = 80
    
    best_M = None
    best_score = 0
    best_desc = ""
    best_src_pts = None
    best_dst_pts = None
    
    # Each tuple: (exit_edge_on_img1, entry_edge_on_img2)
    # For horizontal neighbors (left-right), crack positions are y-coordinates.
    # For vertical neighbors (top-bottom), crack positions are x-coordinates.
    checks = [
        # img1.right -> img2.left: img2 is to the right
        ("right", "left"),
        # img1.left -> img2.right: img2 is to the left
        ("left", "right"),
        # img1.bottom -> img2.top: img2 is below
        ("bottom", "top"),
        # img1.top -> img2.bottom: img2 is above
        ("top", "bottom"),
    ]
    
    for exit_edge, entry_edge in checks:
        exit_pts = cb1.get(exit_edge, [])
        entry_pts = cb2.get(entry_edge, [])
        
        if not exit_pts or not entry_pts:
            continue
        
        exit_c = np.mean(exit_pts)
        entry_c = np.mean(entry_pts)
        score = len(exit_pts) + len(entry_pts)
        
        # Horizontal neighbors: right<->left
        if exit_edge in ("right", "left"):
            offset = abs(exit_c - entry_c)
            if offset > MAX_OFFSET:
                continue
            # dy aligns the crack centroids vertically
            dy = exit_c - entry_c
            # dx places images side-by-side
            dx = w1 if exit_edge == "right" else -w2
            desc = f"{exit_edge}->{entry_edge}, dx={dx}, dy={dy:.1f}"
            # Matched points: exit centroid in img1, entry centroid in img2
            if exit_edge == "right":
                s_pts = np.array([[w1 - 1, exit_c]], dtype=np.float32)
                d_pts = np.array([[0, entry_c]], dtype=np.float32)
            else:
                s_pts = np.array([[0, exit_c]], dtype=np.float32)
                d_pts = np.array([[w2 - 1, entry_c]], dtype=np.float32)
        else:
            # Vertical neighbors: bottom<->top
            offset = abs(exit_c - entry_c)
            if offset > MAX_OFFSET:
                continue
            dx = exit_c - entry_c
            dy = h1 if exit_edge == "bottom" else -h2
            desc = f"{exit_edge}->{entry_edge}, dx={dx:.1f}, dy={dy}"
            # Matched points: exit centroid in img1, entry centroid in img2
            if exit_edge == "bottom":
                s_pts = np.array([[exit_c, h1 - 1]], dtype=np.float32)
                d_pts = np.array([[entry_c, 0]], dtype=np.float32)
            else:
                s_pts = np.array([[exit_c, 0]], dtype=np.float32)
                d_pts = np.array([[entry_c, h2 - 1]], dtype=np.float32)
        
        if score > best_score:
            best_score = score
            best_desc = desc
            best_src_pts = s_pts
            best_dst_pts = d_pts
            # M maps img1's coords to img2's coord space
            best_M = np.array([
                [1.0, 0.0, -dx],
                [0.0, 1.0, -dy],
                [0.0, 0.0, 1.0]
            ], dtype=np.float64)
    
    if best_M is not None:
        print(f"  Tier 3 (Boundary): {best_desc}, score={best_score}")
    
    return best_M, best_score, best_src_pts, best_dst_pts


# ---------------------------------------------------------------------------
# Main Matching Pipeline
# ---------------------------------------------------------------------------
def match_all_pairs(sift_data):
    """
    Matches all image pairs using a 3-tier strategy:
    1. Grid coordinates (for CRACK500 tiles with coordinates in filenames)
    2. SIFT feature matching (for images with actual pixel overlap)
    3. Crack-boundary matching (for sequential photos with no pixel overlap)
    """
    image_names = list(sift_data.keys())
    
    MIN_MATCH_COUNT = 5
    
    adjacency_list = {name: [] for name in image_names}
    
    total_pairs = len(image_names) * (len(image_names) - 1) // 2
    print(f"Comparing {len(image_names)} images pairwise ({total_pairs} total combinations)...\n")
    
    for img1_name, img2_name in itertools.combinations(image_names, 2):
        data1 = sift_data[img1_name]
        data2 = sift_data[img2_name]
        
        print(f"--- {img1_name} & {img2_name} ---")
        
        M, inliers, src_pts, dst_pts = None, 0, None, None
        
        # Tier 1: Grid Coordinates
        M, inliers, src_pts, dst_pts = _try_grid_coordinates(img1_name, img2_name, data1, data2)
        
        # Tier 2: SIFT Feature Matching
        if M is None:
            M, inliers, src_pts, dst_pts = _try_sift_matching(data1, data2, MIN_MATCH_COUNT)
        
        # Tier 3: Crack-Boundary Matching
        if M is None:
            M, inliers, src_pts, dst_pts = _try_crack_boundary_matching(data1, data2)
        
        # No match found
        if M is None:
            print(f"  No match found.\n")
            continue
        
        # Final validation: ensure the match has enough confidence
        if inliers < MIN_MATCH_COUNT:
            print(f"  Rejected: too few inliers ({inliers} < {MIN_MATCH_COUNT}).\n")
            continue
        
        # Validate invertibility
        try:
            M_inv = np.linalg.inv(M)
        except np.linalg.LinAlgError:
            print(f"  Rejected: matrix singular.\n")
            continue
        
        print(f"  -> Match accepted ({inliers} score)\n")
        
        adjacency_list[img1_name].append({
            "adjacent_to": img2_name,
            "inliers": inliers,
            "homography": M,
            "matched_pts_src": src_pts,   # keypoints in img1's local coords
            "matched_pts_dst": dst_pts,   # keypoints in img2's local coords
        })
        adjacency_list[img2_name].append({
            "adjacent_to": img1_name,
            "inliers": inliers,
            "homography": M_inv,
            "matched_pts_src": dst_pts,   # reversed: img2's points are now "src"
            "matched_pts_dst": src_pts,   # reversed: img1's points are now "dst"
        })
        
    return adjacency_list


if __name__ == "__main__":
    # Example usage - in production, use main.py which provides all paths
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    features_path = os.path.join(project_root, "test_program", "sift_features.pkl")
    
    if not os.path.exists(features_path):
        print(f"Error: {features_path} not found. Run detect_keypoint.py first.")
    else:
        # Load serialized data
        sift_data = load_features(features_path)
        
        # Map overlapping images
        adjacency = match_all_pairs(sift_data)
        
        # Display summary of adjacent mappings
        print("\n--- Summary of Adjacency Mapping ---")
        found_any = False
        for img, adjacent in adjacency.items():
            if adjacent:
                found_any = True
                adj_names = [a['adjacent_to'] for a in adjacent]
                print(f"[{img}] is adjacent to -> {', '.join(adj_names)}")
                
        if not found_any:
            print("No overlapping/adjacent regions found among the images.")
            
        # Save the adjacency information for downstream usage
        output_graph_path = os.path.join(project_root, "test_program", "adjacency_graph.pkl")
        with open(output_graph_path, 'wb') as f:
            pickle.dump(adjacency, f)
        print(f"\nSuccessfully saved the adjacency graph to: {output_graph_path}")
