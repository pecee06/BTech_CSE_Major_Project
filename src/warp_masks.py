import os
import cv2
import pickle
import numpy as np
from collections import deque

def _build_cumulative_transforms(adjacency_graph, reference):
    """
    BFS from the reference image to compute cumulative homography transforms.
    Each transform maps an image's local coordinates into the reference image's
    coordinate space.
    
    Returns a dict: {image_name: M_3x3_to_reference}
    """
    transforms = {reference: np.eye(3, dtype=np.float64)}
    visited = {reference}
    queue = deque([reference])
    
    while queue:
        current = queue.popleft()
        
        for neighbor_info in adjacency_graph.get(current, []):
            neighbor = neighbor_info['adjacent_to']
            if neighbor in visited:
                continue
            
            # neighbor_info['homography'] maps `current` coords → `neighbor` coords.
            # We need the inverse: map `neighbor` coords → `current` coords,
            # then chain with current's transform to get → reference coords.
            M_current_to_neighbor = neighbor_info['homography']
            M_neighbor_to_current = np.linalg.inv(M_current_to_neighbor)
            
            # Chain: neighbor → current → reference
            transforms[neighbor] = transforms[current] @ M_neighbor_to_current
            visited.add(neighbor)
            queue.append(neighbor)
    
    return transforms


def warp_and_stitch_masks(mask_dir, adjacency_path, output_dir):
    """
    Reads the adjacency graph and stitches ALL connected masks into a single
    combined output per connected component.
    
    For multi-image stitching:
    1. Finds connected components in the adjacency graph
    2. For each component, picks a reference image (most connections)
    3. Computes cumulative transforms via BFS so every image maps to the
       reference's coordinate space
    4. Warps all masks onto one canvas and blends via logical OR
    """
    if not os.path.exists(adjacency_path):
        print(f"Error: Adjacency graph not found at {adjacency_path}. Please run match_keypoints.py first.")
        return
        
    with open(adjacency_path, 'rb') as f:
        adjacency_graph = pickle.load(f)
        
    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # --- Step 1: Find connected components ---
    all_images = set(adjacency_graph.keys())
    visited = set()
    components = []
    
    for img in all_images:
        if img in visited:
            continue
        # BFS to find this component
        component = set()
        queue = deque([img])
        while queue:
            node = queue.popleft()
            if node in component:
                continue
            component.add(node)
            visited.add(node)
            for neighbor_info in adjacency_graph.get(node, []):
                neighbor = neighbor_info['adjacent_to']
                if neighbor not in component:
                    queue.append(neighbor)
        
        # Only keep components with actual adjacency edges
        has_edges = any(len(adjacency_graph.get(n, [])) > 0 for n in component)
        if has_edges and len(component) > 1:
            components.append(component)
    
    if not components:
        print("No connected components with adjacency edges found. Nothing to stitch.")
        return
    
    print(f"Found {len(components)} connected component(s) to stitch.\n")
    
    stitched_count = 0
    
    for comp_idx, component in enumerate(components):
        # --- Step 2: Pick reference image (most connections) ---
        reference = max(component, key=lambda n: len(adjacency_graph.get(n, [])))
        print(f"Component {comp_idx + 1}: {len(component)} images, reference: {reference}")
        
        # --- Step 3: Compute cumulative transforms ---
        transforms = _build_cumulative_transforms(adjacency_graph, reference)
        
        # Check if all images in the component are reachable
        reachable = set(transforms.keys()) & component
        if len(reachable) < len(component):
            unreachable = component - reachable
            print(f"  Warning: {len(unreachable)} images not reachable from reference: {unreachable}")
        
        # --- Step 4: Load masks and compute canvas bounds ---
        masks = {}
        all_corners = []
        
        for img_name in reachable:
            mask_path = os.path.join(mask_dir, img_name + ".png")
            if not os.path.exists(mask_path):
                print(f"  Warning: Missing mask file for {img_name}")
                continue
            
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                continue
            
            masks[img_name] = mask
            h, w = mask.shape[:2]
            
            # Transform this image's corners into reference space
            corners = np.float32([[0, 0], [0, h], [w, h], [w, 0]]).reshape(-1, 1, 2)
            M = transforms[img_name]
            warped_corners = cv2.perspectiveTransform(corners, M)
            all_corners.append(warped_corners)
        
        if len(masks) < 2:
            print(f"  Skipping: fewer than 2 masks available.")
            continue
        
        # Compute bounding box of all warped corners
        all_corners_arr = np.concatenate(all_corners, axis=0)
        [xmin, ymin] = np.int32(all_corners_arr.min(axis=0).ravel() - 0.5)
        [xmax, ymax] = np.int32(all_corners_arr.max(axis=0).ravel() + 0.5)
        
        canvas_w = xmax - xmin
        canvas_h = ymax - ymin
        
        # Safety check
        if canvas_w > 20000 or canvas_h > 20000 or canvas_w <= 0 or canvas_h <= 0:
            print(f"  Skipping: canvas size anomalous ({canvas_w}x{canvas_h}).")
            continue
        
        print(f"  Canvas size: {canvas_w}x{canvas_h}")
        
        # Translation matrix to shift into positive coordinates
        translation = np.array([
            [1, 0, -xmin],
            [0, 1, -ymin],
            [0, 0, 1]
        ], dtype=np.float64)
        
        # --- Step 5: Warp and blend all masks with feathered blending ---
        # Instead of hard np.maximum (which creates visible seams), we use
        # distance-based weight maps. Each image contributes more where it's
        # further from its own edge, creating a smooth crossfade at boundaries.
        
        # Accumulate weighted sum and total weights
        weighted_sum = np.zeros((canvas_h, canvas_w), dtype=np.float64)
        weight_sum = np.zeros((canvas_h, canvas_w), dtype=np.float64)
        
        for img_name in sorted(masks.keys()):
            mask = masks[img_name]
            h, w = mask.shape[:2]
            M = transforms[img_name]
            
            # Combine: image coords -> reference coords -> canvas coords
            full_transform = translation @ M
            
            # Warp the binary mask
            warped = cv2.warpPerspective(mask, full_transform, (canvas_w, canvas_h))
            
            # Create a weight map for this image based on distance from edges.
            # A solid white rectangle marks where this image's pixels are valid,
            # then distanceTransform gives high weight in the center, low at edges.
            coverage = np.ones((h, w), dtype=np.uint8) * 255
            dist = cv2.distanceTransform(coverage, cv2.DIST_L2, 5)
            # Normalize to [0, 1] and clamp the feather zone
            # The feather width controls how wide the blending zone is
            feather_width = min(h, w) * 0.15  # 15% of the smaller dimension
            dist = np.clip(dist / max(feather_width, 1.0), 0.0, 1.0)
            
            # Warp the weight map using the same transform
            warped_weight = cv2.warpPerspective(dist.astype(np.float32), full_transform, 
                                                 (canvas_w, canvas_h))
            
            # Accumulate
            weighted_sum += warped.astype(np.float64) * warped_weight
            weight_sum += warped_weight
        
        # Compute blended result (avoid division by zero)
        weight_sum_safe = np.maximum(weight_sum, 1e-6)
        blended = (weighted_sum / weight_sum_safe).astype(np.uint8)
        
        # Re-binarize: threshold at 127 to get clean binary output
        _, canvas = cv2.threshold(blended, 127, 255, cv2.THRESH_BINARY)
        
        # Morphological closing to bridge tiny gaps at tile seams.
        # When tiles are adjacent with zero overlap, the crack segmentation from
        # each tile may not perfectly meet at the boundary, leaving a 1-5px gap.
        # Closing (dilate then erode) fills these gaps without altering the
        # overall crack shape.
        close_kernel = np.ones((5, 5), np.uint8)
        canvas = cv2.morphologyEx(canvas, cv2.MORPH_CLOSE, close_kernel)
        
        # --- Step 6: Collect matched keypoints and draw on canvas ---
        # Gather all matched keypoint positions from the adjacency graph,
        # transform each into canvas coordinates, then draw as red dots.
        matched_canvas_pts = []
        
        for img_name in reachable:
            if img_name not in transforms or img_name not in masks:
                continue
            M_img = transforms[img_name]
            full_M = translation @ M_img
            
            for edge_info in adjacency_graph.get(img_name, []):
                src_pts = edge_info.get('matched_pts_src')
                if src_pts is None or len(src_pts) == 0:
                    continue
                # src_pts are in img_name's local coordinate space
                pts = np.float32(src_pts).reshape(-1, 1, 2)
                canvas_pts = cv2.perspectiveTransform(pts, full_M)
                if canvas_pts is not None:
                    matched_canvas_pts.append(canvas_pts.reshape(-1, 2))
        
        # Deduplicate nearby points (within 5px) to avoid redundant markers
        # since each edge stores points on both sides.
        all_pts = np.concatenate(matched_canvas_pts, axis=0) if matched_canvas_pts else np.empty((0, 2))
        unique_pts = []
        for pt in all_pts:
            is_dup = False
            for upt in unique_pts:
                if np.linalg.norm(pt - upt) < 5.0:
                    is_dup = True
                    break
            if not is_dup:
                unique_pts.append(pt)
        
        # Create annotated image: convert binary mask to BGR so red dots are visible
        canvas_bgr = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
        
        dot_radius = max(3, min(canvas_w, canvas_h) // 200)  # Scale dot size with image
        for pt in unique_pts:
            cx, cy = int(round(pt[0])), int(round(pt[1]))
            if 0 <= cx < canvas_w and 0 <= cy < canvas_h:
                cv2.circle(canvas_bgr, (cx, cy), dot_radius, (0, 0, 255), -1)  # Red in BGR
        
        print(f"  Merged keypoints drawn: {len(unique_pts)} unique points (dot_radius={dot_radius})")
        
        # --- Step 7: Save ---
        sorted_names = sorted(reachable)
        out_filename = f"stitched_{'_and_'.join(sorted_names)}.png"
        
        # If filename is too long, use a shorter version
        if len(out_filename) > 200:
            out_filename = f"stitched_component_{comp_idx + 1}_{len(reachable)}images.png"
        
        # Save the plain binary mask
        out_path = os.path.join(output_dir, out_filename)
        cv2.imwrite(out_path, canvas)
        
        # Save the annotated version with red keypoint dots
        annotated_filename = out_filename.replace("stitched_", "stitched_keypoints_")
        annotated_path = os.path.join(output_dir, annotated_filename)
        cv2.imwrite(annotated_path, canvas_bgr)
        
        stitched_count += 1
        print(f"  Saved: {out_filename} ({canvas_w}x{canvas_h})")
        print(f"  Saved: {annotated_filename} (with red keypoint markers)\n")
    
    if stitched_count == 0:
        print("No masks were stitched.")
    else:
        print(f"Completed! Created {stitched_count} stitched mask(s) in {output_dir}")


if __name__ == "__main__":
    # Example usage - in production, use main.py which provides all paths
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    mask_dir = os.path.join(project_root, "test_program", "binary_masks")
    adjacency_path = os.path.join(project_root, "test_program", "adjacency_graph.pkl")
    output_dir = os.path.join(project_root, "test_program", "output")
    
    print("Starting mask warping and stitching process...")
    warp_and_stitch_masks(mask_dir, adjacency_path, output_dir)
