from ultralytics import YOLO
import cv2
import numpy as np
import os
import glob

def process_images(model_path, input_dir, output_dir):
    """Generate binary masks from input images using YOLO segmentation model.
    
    Args:
        model_path: Path to the YOLO ONNX model
        input_dir: Directory containing input images
        output_dir: Directory where binary masks will be saved
    """
    model_onnx = YOLO(model_path, task='segment')
    os.makedirs(output_dir, exist_ok=True)

    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp')

    for filename in os.listdir(input_dir):
        if not filename.lower().endswith(valid_extensions):
            continue

        input_path = os.path.join(input_dir, filename)
        print(f"Processing: {input_path}")
        
        prediction_results_onnx = model_onnx.predict(input_path)

        for result in prediction_results_onnx:
            if result.masks is not None:
                # Convert masks to numpy array and combine them into a single binary mask
                combined_mask = np.zeros(result.masks.orig_shape, dtype=np.uint8)
                for mask_tensor in result.masks.data:
                    mask_np = mask_tensor.cpu().numpy().astype(np.uint8)
                    mask_resized = cv2.resize(mask_np, (result.orig_img.shape[1], result.orig_img.shape[0]), interpolation=cv2.INTER_NEAREST)
                    combined_mask = cv2.bitwise_or(combined_mask, mask_resized)

                # Create a binary image: white for crack (mask=1), black for background (mask=0)
                binarized_image = (combined_mask * 255).astype(np.uint8)

                # Define the output filename with .png extension
                name_without_ext = os.path.splitext(filename)[0]
                output_filename = os.path.join(output_dir, f"{name_without_ext}.png")

                # Save the binarized image
                cv2.imwrite(output_filename, binarized_image)

                print(f"Binarized image saved to: {output_filename}")
            else:
                print(f"No segmentation masks found for {filename}.")

if __name__ == "__main__":
    # Example usage - in production, use main.py which provides all paths
    import sys
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(project_root, "model", "best.onnx")
    input_dir = os.path.join(project_root, "test_program", "input")
    output_dir = os.path.join(project_root, "test_program", "binary_masks")
    process_images(model_path, input_dir, output_dir)