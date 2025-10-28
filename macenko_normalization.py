import os
import cv2
import numpy as np
from tqdm import tqdm
from sklearn.decomposition import PCA

def standardize_brightness(img):
    """Standardizes the brightness of the image"""
    img = img.astype(np.float32)
    p = np.percentile(img, 95)
    img = np.clip(img * 255.0 / p, 0, 255)
    return img.astype(np.uint8)

def rgb_to_od(rgb):
    """Convert from RGB to optical density (OD) space"""
    mask = rgb == 0
    rgb[mask] = 1  # avoid log(0)
    return -np.log(rgb / 255.0 + 1e-8)

def od_to_rgb(od):
    """Convert from OD to RGB space"""
    return (255.0 * np.exp(-od)).clip(0, 255).astype(np.uint8)

def get_stain_matrix(OD, threshold=0.15):
    """Estimate the stain matrix using PCA as in Macenko method"""
    OD_flat = OD.reshape((-1, 3))
    OD_flat = OD_flat[np.all(OD_flat > threshold, axis=1)]
    
    pca = PCA(n_components=2)
    pca.fit(OD_flat)
    V = pca.components_
    
    # project onto PCA plane and normalize
    if V[0, 0] < 0: V[0] *= -1
    if V[1, 1] < 0: V[1] *= -1
    
    return V

def normalize_stains(source, target, max_conc=1.0):
    """Apply Macenko normalization"""
    source = standardize_brightness(source)
    target = standardize_brightness(target)
    
    OD_source = rgb_to_od(source)
    OD_target = rgb_to_od(target)

    # Get stain matrices
    source_matrix = get_stain_matrix(OD_source)
    target_matrix = get_stain_matrix(OD_target)

    # Project on source stain matrix and transform to target stain space
    source_reshaped = OD_source.reshape((-1, 3)).T
    concentration, _, _, _ = np.linalg.lstsq(source_matrix.T, source_reshaped, rcond=None)
    norm_OD = np.dot(target_matrix.T, concentration)
    
    # Reconstruct image
    norm_OD = norm_OD.T.reshape(source.shape)
    normalized_img = od_to_rgb(norm_OD)
    return normalized_img

def macenko_normalize_folder(source_folder, target_image_path, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    target = cv2.cvtColor(cv2.imread(target_image_path), cv2.COLOR_BGR2RGB)

    for filename in tqdm(os.listdir(source_folder)):
        if filename.lower().endswith('.png'):
            source_path = os.path.join(source_folder, filename)
            source = cv2.cvtColor(cv2.imread(source_path), cv2.COLOR_BGR2RGB)

            try:
                normalized = normalize_stains(source, target)
                save_path = os.path.join(output_folder, filename)
                cv2.imwrite(save_path, cv2.cvtColor(normalized, cv2.COLOR_RGB2BGR))
            except Exception as e:
                print(f"[WARNING] Failed to normalize {filename}: {e}")

    print("Macenko normalization complete.")

def extract_patches_from_png(input_folder, output_folder, patch_size=144):
    """
    Extracts 16 overlapping patches (144x144) from each 512x512 grayscale .png image
    using a fixed grid of positions, and saves them as individual .png files.

    Parameters:
        input_folder (str): Directory with input .png images (expected shape 512x512).
        output_folder (str): Directory to save extracted patches.
        patch_size (int): Size of each patch (default 144).
    """
    os.makedirs(output_folder, exist_ok=True)
    positions = [0, 123, 246, 368]

    for filename in os.listdir(input_folder):
        if filename.endswith(".png"):
            filepath = os.path.join(input_folder, filename)
            image = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)

            if image is None or image.shape[0] != 512 or image.shape[1] != 512:
                print(f"Skipping {filename}: Invalid image shape.")
                continue

            patch_id = 0
            for i in positions:
                for j in positions:
                    patch = image[i:i+patch_size, j:j+patch_size]  # Shape: (144, 144)

                    patch_filename = f"{os.path.splitext(filename)[0]}_patch_{patch_id}.png"
                    patch_filepath = os.path.join(output_folder, patch_filename)

                    cv2.imwrite(patch_filepath, patch)
                    patch_id += 1

    print("Patch extraction complete: 16 patches per image!")


if __name__ == "__main__":

    source_folder = "./data/cells512"
    target_image_path = "./data/cells512/image_10.png"
    output_folder = "./data/cells512Macenko"

    macenko_normalize_folder(source_folder, target_image_path, output_folder)

    input_folder = output_folder
    output_folder = "./data/cells144patchesMacenko"

    extract_patches_from_png(input_folder, output_folder)