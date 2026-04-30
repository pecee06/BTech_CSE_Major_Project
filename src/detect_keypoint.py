import os
import cv2
import pickle
import numpy as np

def extract_keypoints_and_descriptors(input_dir, mask_dir, output_file):
    """
    Extracts SIFT keypoints/descriptors from raw images and crack boundary
    information from binary masks.
    
    Two types of data are extracted per image:
    1. SIFT keypoints/descriptors on the FULL raw image (no mask constraint)
       to maximize feature count for pixel-overlap matching.
    2. Crack boundary exit/entry points from the binary mask — where the crack
       intersects each image edge. Used for crack-boundary matching when images
       share no pixel overlap (e.g., sequential CFD photos).
    """
    # Initialize the SIFT detector with relaxed thresholds for more features.
    # contrastThreshold=0.04 (default) and edgeThreshold=10 (default) are kept.
    sift = cv2.SIFT_create()
    
    # Dictionary to store all our serialized data
    results = {}
    
    # We iterate over the masks, as we only want to process images that have a valid mask
    for mask_filename in os.listdir(mask_dir):
        if not (mask_filename.endswith(".png") or mask_filename.endswith(".jpg") or mask_filename.endswith(".jpeg")):
            continue
            
        # Get base name without extension (e.g., "CFD_001")
        base_name = os.path.splitext(mask_filename)[0]
        
        # Check common extensions for the input image
        possible_extensions = [".jpg", ".jpeg", ".png"]
        img_path = None
        for ext in possible_extensions:
            temp_path = os.path.join(input_dir, base_name + ext)
            if os.path.exists(temp_path):
                img_path = temp_path
                img_filename = base_name + ext
                break
        
        mask_path = os.path.join(mask_dir, mask_filename)
        
        # Skip if corresponding input image does not exist
        if not img_path:
            print(f"Warning: Corresponding input image not found for mask {mask_filename}")
            continue
            
        # Read the raw image and mask as grayscale
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        if img is None or mask is None:
            print(f"Error: Failed to read {img_filename} or {mask_filename}")
            continue
            
        # Binarize the mask just to be absolutely sure it only contains 0 and 255.
        _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        
        # --- SIFT Feature Detection (full image, no mask constraint) ---
        # Using the full image maximizes keypoint count, giving SIFT the best
        # chance of finding matches in the overlapping regions.
        keypoints, descriptors = sift.detectAndCompute(img, None)
        
        # Serialize the keypoints into a list of dictionaries because 
        # cv2.KeyPoint objects themselves cannot be pickled easily in some OpenCV versions,
        # and are easier to inspect when converted to standard python structures.
        if keypoints is None or len(keypoints) == 0:
            print(f"Info: No keypoints found in {img_filename}.")
            serialized_kps = []
            descriptors = np.array([]) # Empty array if no descriptors found
        else:
            serialized_kps = [
                {
                    "pt": kp.pt,             # (x, y) coordinates of the keypoint
                    "size": kp.size,         # diameter of the meaningful keypoint neighborhood
                    "angle": kp.angle,       # computed orientation of the keypoint (-1 if not applicable)
                    "response": kp.response, # response by which the most strong keypoints have been selected
                    "octave": kp.octave,     # octave (pyramid layer) from which the keypoint has been extracted
                    "class_id": kp.class_id  # object class (if the keypoints need to be clustered by an object they belong to)
                }
                for kp in keypoints
            ]
            
        # --- Crack Boundary Detection ---
        # Find where the crack intersects each image edge (top/bottom/left/right).
        # These boundary points enable crack-boundary matching for sequential photos
        # where the crack exits one image and enters the next at a compatible position.
        h, w = binary_mask.shape[:2]
        crack_boundaries = {
            "top": np.where(binary_mask[0, :] > 0)[0].tolist(),
            "bottom": np.where(binary_mask[-1, :] > 0)[0].tolist(),
            "left": np.where(binary_mask[:, 0] > 0)[0].tolist(),
            "right": np.where(binary_mask[:, -1] > 0)[0].tolist(),
        }
            
        # Store in our results mapping using the base filename as the identifier
        h_img, w_img = img.shape[:2]
        results[base_name] = {
            "image_path": img_path,
            "mask_path": mask_path,
            "image_size": (h_img, w_img),  # (height, width) for downstream scale computation
            "keypoints": serialized_kps,
            "descriptors": descriptors,
            "crack_boundaries": crack_boundaries,
        }
        
        # Print summary with boundary info
        boundary_parts = []
        for edge, pts in crack_boundaries.items():
            if pts:
                boundary_parts.append(f"{edge}({len(pts)}px)")
        boundary_str = ", ".join(boundary_parts) if boundary_parts else "none"
        print(f"Processed {img_filename}: {len(serialized_kps)} keypoints, crack exits: [{boundary_str}]")
        
    # Serialize the results dictionary to a file
    with open(output_file, 'wb') as f:
        pickle.dump(results, f)
        
    print(f"\nSuccessfully saved extracted features to {output_file}")
    
if __name__ == "__main__":
    # Example usage - in production, use main.py which provides all paths
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    input_dir = os.path.join(project_root, "test_program", "input")
    mask_dir = os.path.join(project_root, "test_program", "binary_masks")
    output_file = os.path.join(project_root, "test_program", "sift_features.pkl")
    
    print("Starting SIFT extraction process...")
    extract_keypoints_and_descriptors(input_dir, mask_dir, output_file)
