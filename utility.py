import os
import re
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.mixture import GaussianMixture
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches


def extract_patch_number(filename):
    match = re.search(r'_patch_(\d+)\.png$', filename)
    return int(match.group(1)) if match else float('inf')

class PngDataset(Dataset):
    def __init__(self, png_dir, mean_val=None, std_val=None):
        """
        Dataset for loading pre-cropped 144x144 .png patches while keeping track of original images.

        Parameters:
            png_dir (str): Path to the directory containing 144x144 .png files.
            mean_val (torch.Tensor, optional): Mean values per layer for Z-score normalization.
            std_val (torch.Tensor, optional): Standard deviation per layer for Z-score normalization.
        """
        self.png_dir = png_dir
        self.png_files = sorted([f for f in os.listdir(png_dir) if f.endswith('.png')])

        self.image_groups = self._group_patches_by_image()

        self.mean_val = mean_val.view(1, 3, 1, 1) if mean_val is not None else None
        self.std_val = std_val.view(1, 3, 1, 1) if std_val is not None else None

    def _group_patches_by_image(self):
        """
        Groups 144x144 patches belonging to the same original image in correct order.

        Returns:
            dict: Mapping {base_image_name: [ordered_patch_files]}
        """
        image_groups = {}
        for file in self.png_files:
            match = re.search(r"(.*)_patch_(\d+)", file)
            if match:
                base_name, patch_idx = match.groups()
                patch_idx = int(patch_idx)
                if base_name not in image_groups:
                    image_groups[base_name] = []
                image_groups[base_name].append((patch_idx, os.path.join(self.png_dir, file)))
        for key in image_groups:
            image_groups[key] = [path for _, path in sorted(image_groups[key], key=lambda x: x[0])]
        return image_groups

    def __len__(self):
        return len(self.image_groups)

    def __getitem__(self, idx):
        """
        Returns all 16 overlapping 144x144 RGB patches belonging to the same original image,
        with optional normalization using mean and std.
        """
        base_name = list(self.image_groups.keys())[idx]
        patch_files = sorted(self.image_groups[base_name], key=extract_patch_number)

        to_tensor = transforms.ToTensor()  # Converts RGB to (3, H, W) with values in [0,1]
        patches = [to_tensor(Image.open(f).convert("RGB")) for f in patch_files]  # Shape (3, 144, 144) each
        patches_tensor = torch.stack(patches)  # Shape (16, 3, 144, 144)

        if self.mean_val is not None and self.std_val is not None:
            mean = self.mean_val.view(1, 3, 1, 1)
            std = self.std_val.view(1, 3, 1, 1)
            patches_tensor = (patches_tensor - mean) / std

        return patches_tensor  # Shape: (16, 3, 144, 144)
    
def reconstruct_from_overlapping_patches_priority(patches):
    """
    Reconstruct a 512x512 RGB image from 16 overlapping 144x144 patches (already loaded),
    by selecting the central 128x128 part from each patch according to a 4x4 grid layout.

    Parameters:
        patches : list of np.ndarray or torch.Tensor
            Each patch of shape (3, 144, 144)

    Returns:
        np.ndarray : Reconstructed image of shape (3, 512, 512), values in [0, 1]
    """
    assert len(patches) == 16, "Expected 16 patches"
    
    # Ensure all are numpy arrays
    patches = [p.numpy() if isinstance(p, torch.Tensor) else p for p in patches]
    
    C = patches[0].shape[0]
    reconstructed = np.zeros((C, 512, 512), dtype=patches[0].dtype)

    true_positions = [0, 123, 246, 368]
    grid_positions = [i * 128 for i in range(4)]

    patch_id = 0
    for row in range(4):
        for col in range(4):
            i_true = true_positions[row]
            j_true = true_positions[col]
            i_grid = grid_positions[row]
            j_grid = grid_positions[col]

            patch = patches[patch_id]
            i_offset = i_grid - i_true
            j_offset = j_grid - j_true
            patch_center = patch[:, i_offset:i_offset+128, j_offset:j_offset+128]

            reconstructed[:, i_grid:i_grid+128, j_grid:j_grid+128] = patch_center
            patch_id += 1

    return reconstructed  # (3, 512, 512)

def reconstruct_and_plot_image(patches_tensor, title="Reconstructed RGB Image"):
    """
    Reconstructs and plots a 512x512 RGB image using 16 overlapping 144x144 patches
    and a 128x128 priority grid for merging.

    Parameters:
        patches_tensor (torch.Tensor): Shape (16, 3, 144, 144), RGB patches of an image.
        title (str): Title of the plot.

    Returns:
        np.ndarray: Reconstructed RGB image of shape (512, 512, 3), values in [0,1]
    """
    if not isinstance(patches_tensor, torch.Tensor):
        raise TypeError("Input patches must be a torch.Tensor")

    if patches_tensor.shape != (16, 3, 144, 144):
        raise ValueError(f"Expected shape (16, 3, 144, 144), got {patches_tensor.shape}")

    # Convert to NumPy and reconstruct
    patches = [patch.numpy() for patch in patches_tensor]  # list of (3, 144, 144)
    reconstructed = reconstruct_from_overlapping_patches_priority(patches)  # shape (3, 512, 512)

    # Rearrange to (H, W, C) for display
    rgb_image = np.transpose(reconstructed, (1, 2, 0))  # (512, 512, 3)

    # Display
    plt.figure(figsize=(6, 6))
    plt.imshow(rgb_image)
    plt.title(title)
    plt.axis("off")
    plt.show()

    return rgb_image  # (512, 512, 3)

def trainGMM(dataloader, autoencoder, device, n_clusters=3):
    """
    Train GMM clustering on the autoencoder's bottleneck features from 144x144 RGB patches.

    Parameters:
        dataloader: DataLoader yielding batches of shape (B, 16, 3, 144, 144)
        autoencoder: Trained autoencoder model.
        device: Device to use ("cuda" or "cpu").
        n_clusters: Number of clusters for the GMM.

    Returns:
        GaussianMixture: Trained GMM model.
    """
    autoencoder.eval()
    all_encoded_features = []

    with torch.no_grad():
        for batch in dataloader:
            batch = batch.to(device)  # Shape: (B, 16, 3, 144, 144)
            batch = batch.view(-1, 3, 144, 144)  # (B*16, 3, 144, 144)

            _, encoded_features = autoencoder(batch)  # (N, C, H, W)
            N, C, H, W = encoded_features.shape

            features = encoded_features.view(N, C, -1).permute(0, 2, 1).reshape(-1, C)  # (N*H*W, C)
            all_encoded_features.append(features.cpu().numpy())

    all_encoded_features = np.concatenate(all_encoded_features, axis=0)

    gmm = GaussianMixture(n_components=n_clusters, covariance_type='full')
    gmm.fit(all_encoded_features)

    return gmm

def applyGMM(gmm, autoencoder, device, image):
    """
    Apply GMM clustering on the autoencoder's bottleneck features for a single RGB image.

    Parameters:
        gmm: Trained GMM model.
        autoencoder: Trained autoencoder.
        device: Device ("cuda" or "cpu").
        image: Tensor of shape (16, 3, 144, 144) representing the image as overlapping RGB patches.

    Returns:
        labels: np.ndarray of shape (16, H, W), cluster labels for each patch's encoded features.
    """
    with torch.no_grad():
        image = image.to(device)  # (16, 3, 144, 144)

        _, encoded = autoencoder(image)  # (16, C, H, W)
        N, C, H, W = encoded.shape

        features = encoded.view(N, C, -1).permute(0, 2, 1).reshape(-1, C)  # (N*H*W, C)
        labels = gmm.predict(features.cpu().numpy())

        return labels.reshape(N, H, W)  # (16, H, W)


def assemble_cluster_map_from_18x18_priority(label_patches):
    """
    Reconstruct a (64, 64) cluster map from 16 patches of shape (18, 18) each,
    using a priority grid strategy to match 128x128 layout.

    Parameters:
        label_patches: list of 16 np.ndarray of shape (18, 18)

    Returns:
        np.ndarray: Combined cluster map of shape (64, 64)
    """
    assert len(label_patches) == 16, "Expected 16 patches"
    out = np.zeros((64, 64), dtype=label_patches[0].dtype)

    true_positions = [0, 123, 246, 368]
    grid_positions = [i * 128 for i in range(4)]

    patch_id = 0
    for row in range(4):
        for col in range(4):
            i_true = true_positions[row]
            j_true = true_positions[col]
            i_grid = grid_positions[row]
            j_grid = grid_positions[col]

            patch = label_patches[patch_id]
            i_offset = np.clip(i_grid - i_true, 0, 2)
            j_offset = np.clip(j_grid - j_true, 0, 2)

            patch_cropped = patch[i_offset:i_offset+16, j_offset:j_offset+16]
            i_out = row * 16
            j_out = col * 16
            out[i_out:i_out+16, j_out:j_out+16] = patch_cropped

            patch_id += 1

    return out

def reconstruct_and_plot_full_image_rgb(original_patches_tensor, reconstructed_patches_tensor, title="Reconstructed Image Comparison"):
    """
    Reconstructs and compares the 512x512 RGB original and reconstructed images using 144x144 patches
    and a 128x128 priority grid.

    Parameters:
        original_patches_tensor (torch.Tensor): Shape (16, 3, 144, 144)
        reconstructed_patches_tensor (torch.Tensor): Shape (16, 3, 144, 144)
        title (str): Plot title

    Returns:
        tuple: (original_image, reconstructed_image) of shape (3, 512, 512)
    """
    if original_patches_tensor.shape != (16, 3, 144, 144) or reconstructed_patches_tensor.shape != (16, 3, 144, 144):
        raise ValueError("Expected input shapes (16, 3, 144, 144)")

    # Convert to list of np.ndarray
    original_np = [patch.numpy() for patch in original_patches_tensor]
    reconstructed_np = [patch.numpy() for patch in reconstructed_patches_tensor]

    # Reconstruct full RGB images (C, H, W)
    original_image = reconstruct_from_overlapping_patches_priority(original_np)
    reconstructed_image = reconstruct_from_overlapping_patches_priority(reconstructed_np)

    # Transpose for imshow: (C, H, W) -> (H, W, C)
    original_image = np.transpose(original_image, (1, 2, 0))
    reconstructed_image = np.transpose(reconstructed_image, (1, 2, 0))

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(np.clip(original_image, 0, 1))
    axes[0].set_title('Original RGB Image')
    axes[0].axis('off')

    axes[1].imshow(np.clip(reconstructed_image, 0, 1))
    axes[1].set_title('Reconstructed RGB Image')
    axes[1].axis('off')

    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()

    return original_image, reconstructed_image

def extract_and_visualize_full_image_rgb(model, dataset, idx=0):
    """
    Extract and visualize original vs reconstructed full RGB image for a given sample in the dataset
    using the 144x144 overlapping patch structure and 128x128 priority-based reconstruction.

    Parameters:
        model (nn.Module): Trained autoencoder.
        dataset (Dataset): Dataset instance returning (16, 3, 144, 144) tensors.
        idx (int): Index of the plant/image.
    """
    model.eval()
    with torch.no_grad():
        original_patches_tensor = dataset[idx].unsqueeze(0).to("cuda")  # Shape (1, 16, 3, 144, 144)
        original_patches_tensor = original_patches_tensor.view(-1, 3, 144, 144)

        reconstructed_patches_tensor, _ = model(original_patches_tensor)
        reconstructed_patches_tensor = reconstructed_patches_tensor.cpu()

    reconstruct_and_plot_full_image_rgb(original_patches_tensor.cpu(), reconstructed_patches_tensor)

def reconstruct_from_overlapping_patches_priority(patches):
    """
    Reconstruct a 512x512 RGB image from 16 overlapping 144x144 patches by selecting
    a 128x128 region from each patch aligned to a 4x4 grid layout.

    Parameters:
        patches : list of np.ndarray
            List of 16 RGB patches of shape (3, 144, 144)

    Returns:
        reconstructed : np.ndarray
            Reconstructed RGB image of shape (3, 512, 512)
    """
    assert len(patches) == 16, "Expected 16 patches"
    C = patches[0].shape[0]
    assert C == 3, "This function is for RGB patches with 3 channels"

    reconstructed = np.zeros((C, 512, 512), dtype=patches[0].dtype)

    # Actual patch positions due to 144x144 patch stride
    true_positions = [0, 123, 246, 368]
    # Ideal grid layout for 128x128 patches
    grid_positions = [i * 128 for i in range(4)]

    patch_id = 0
    for row in range(4):
        for col in range(4):
            i_true = true_positions[row]
            j_true = true_positions[col]
            i_grid = grid_positions[row]
            j_grid = grid_positions[col]

            patch = patches[patch_id]

            # Extract the center 128x128 region aligned to grid
            i_offset = i_grid - i_true
            j_offset = j_grid - j_true
            patch_crop = patch[:, i_offset:i_offset+128, j_offset:j_offset+128]

            reconstructed[:, i_grid:i_grid+128, j_grid:j_grid+128] = patch_crop
            patch_id += 1

    return reconstructed

def compute_global_iou(masks_512_list, clusters_64_list, threshold=128):
    """
    Compute the global IoU per class across all masks and clustered images.

    Parameters:
        masks_512_list (np.ndarray list): List of binary masks (512x512), where black area is region of interest.
        clusters_64_list (np.ndarray list): List of clustered images (64x64), with integer class labels.
        threshold (int): Threshold to binarize masks.

    Returns:
        best_class (int): Class with the highest global IoU over all masks.
        global_ious (dict): Dictionary mapping class_id to global IoU.
    """
    total_intersections = {}
    total_unions = {}

    for mask_512, cluster_64 in zip(masks_512_list, clusters_64_list):
        mask_resized = cv2.resize(mask_512, (64, 64), interpolation=cv2.INTER_NEAREST)
        if len(mask_resized.shape) == 3:
            mask_resized = cv2.cvtColor(mask_resized, cv2.COLOR_RGB2GRAY)
        mask_binary = (mask_resized < threshold).astype(np.uint8)

        # Get unique class ids
        classes = np.unique(cluster_64)
        for class_id in classes:
            class_mask = (cluster_64 == class_id).astype(np.uint8)
            intersection = np.logical_and(mask_binary, class_mask).sum()
            union = np.logical_or(mask_binary, class_mask).sum()

            if class_id not in total_intersections:
                total_intersections[class_id] = 0
                total_unions[class_id] = 0

            total_intersections[class_id] += intersection
            total_unions[class_id] += union

    # Compute global IoUs
    global_ious = {}
    for class_id in total_intersections:
        union = total_unions[class_id]
        if union > 0:
            global_ious[class_id] = total_intersections[class_id] / union
        else:
            global_ious[class_id] = 0.0

    if not global_ious:
        return None, {}

    best_class = max(global_ious, key=global_ious.get)
    return best_class, global_ious

def create_binary_cluster(clustering, target_class):
    """
    Create a binary cluster mask from a clustering result and a target class.

    Parameters:
        clustering (np.ndarray): 2D array of shape (H, W) containing class labels for each pixel.
        target_class (int): The class label to isolate in the binary mask.

    Returns:
        np.ndarray: 2D binary array of the same shape as `clustering` where pixels belonging
            to `target_class` are set to 1 and others to 0.
    """
    if clustering.ndim != 2:
        raise ValueError("Input clustering must be a 2D array.")

    binary_mask = (clustering == target_class).astype(np.uint8)
    return binary_mask

def prepare_masks_and_clusters(mask_dir, dataset, gmm, autoencoder, device):
    """
    Load all masks and compute corresponding clustering maps based on dataset image groups.

    Parameters:
        mask_dir (str): Path to the directory containing binary masks (e.g., 'mask_10.png').
        dataset (PngDataset): Dataset object with an attribute `image_groups` mapping 'image_XX' to list of patches.
        gmm (sklearn.mixture.GaussianMixture): Trained GMM model for clustering.
        autoencoder (torch.nn.Module): Trained autoencoder model used before clustering.
        device (torch.device): Device to run the autoencoder on ('cuda' or 'cpu').

    Returns:
        masks_512_list (np.ndarray list): List of loaded 512x512 binary mask images.
        clusters_64_list (np.ndarray list): List of clustering maps (64x64) corresponding to each mask.
    """
    masks_512_list = []
    clusters_64_list = []

    # Regex pattern to extract image index from mask filename (e.g., mask_10.png -> 10)
    mask_pattern = re.compile(r"mask_(\d+)\.png")

    for fname in sorted(os.listdir(mask_dir)):
        match = mask_pattern.match(fname)
        if not match:
            continue  # Skip non-matching filenames

        image_id = f"image_{match.group(1)}"
        if image_id not in dataset.image_groups:
            continue  # Skip if mask does not correspond to any image in the dataset

        # Load mask
        mask_path = os.path.join(mask_dir, fname)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        masks_512_list.append(mask)

        # Get index of image_id and retrieve patches
        image_index = list(dataset.image_groups.keys()).index(image_id)


        patch_data = dataset[image_index]  # Shape: (16, 3, 144, 144)

        # Apply GMM-based clustering
        labels = applyGMM(gmm, autoencoder, device, patch_data)
        labels_64 = assemble_cluster_map_from_18x18_priority(labels)

        clusters_64_list.append(labels_64)

    return masks_512_list, clusters_64_list

def compute_per_image_binary_ious(mask_dir, dataset, gmm, autoencoder, device, target_class, threshold=128):
    """
    Compute per-image IoU between ground-truth binary masks and binary clustering results.
    (Useful to show results on the test set)

    Parameters:
        mask_dir (str): Directory containing ground-truth binary mask images (512x512).
        dataset (PngDataset): Dataset object with an 'image_groups' attribute mapping 'image_XX' to patches.
        gmm (GaussianMixture): Trained GMM model.
        autoencoder (torch.nn.Module): Trained autoencoder model used before clustering.
        device (torch.device): Device for running autoencoder.
        target_class (int):Class ID to consider as foreground in clustering.
        threshold (int): Threshold to binarize grayscale masks.

    Returns:
        iou_per_image (list of tuples): List of (image_id, iou_value) for each image that matched a mask.
    """
    iou_per_image = []

    mask_pattern = re.compile(r"mask_(\d+)\.png")

    for fname in sorted(os.listdir(mask_dir)):
        match = mask_pattern.match(fname)
        if not match:
            continue  # Skip files not matching mask pattern

        image_id = f"image_{match.group(1)}"
        if image_id not in dataset.image_groups:
            continue

        # Load and binarize the mask
        mask_path = os.path.join(mask_dir, fname)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask_resized = cv2.resize(mask, (64, 64), interpolation=cv2.INTER_NEAREST)
        mask_binary = (mask_resized < threshold).astype(np.uint8)

        # Get the image patches and compute clustering
        image_index = list(dataset.image_groups.keys()).index(image_id)
        patch_data = dataset[image_index]
        labels = applyGMM(gmm, autoencoder, device, patch_data)
        labels_64 = assemble_cluster_map_from_18x18_priority(labels)
        predicted_binary = create_binary_cluster(labels_64, target_class)

        # Compute IoU
        intersection = np.logical_and(mask_binary, predicted_binary).sum()
        union = np.logical_or(mask_binary, predicted_binary).sum()
        iou = intersection / union if union > 0 else 0.0

        iou_per_image.append((image_id, iou))

    return iou_per_image

def overlay_mask_on_grayscale(image_rgb, binary_mask, color, alpha=0.6):
    """
    Overlays a binary mask onto a grayscale version of the original image.

    Parameters:
        image_rgb (np.ndarray): Original RGB image, shape (512, 512, 3)
        binary_mask (np.ndarray): Binary mask to overlay, shape (512, 512)
        color (tuple): Color for the overlay (e.g., (255, 0, 0) for red)
        alpha (float): Transparency of the overlay

    Returns:
        (np.ndarray): Blended overlay image
    """
    # Convert to grayscale
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    gray_3ch = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    # Create a colored mask
    color_mask = np.zeros_like(image_rgb)
    color_mask[binary_mask == 1] = color

    # Blend grayscale image with color mask
    blended = cv2.addWeighted(gray_3ch.astype(np.float32), 1.0,
                              color_mask.astype(np.float32), alpha, 0).astype(np.uint8)
    return blended

def overlay_mask_and_cluster(mask_dir, dataset, gmm, autoencoder, device, target_class, alpha=0.6):
    """
    For each dataset element, plot one figure with two subplots:
    - Left: grayscale image + GT mask overlay (red)
    - Right: grayscale image + predicted cluster overlay (green)

    Parameters:
        mask_dir (str): Directory containing 512x512 grayscale masks named mask_XX.png.
        dataset (PngDataset): Dataset with 'image_groups' attribute.
        gmm (GaussianMixture): Trained GMM model.
        autoencoder (torch.nn.Module): Trained autoencoder.
        device (torch.device): Computation device.
        target_class (int): Cluster class to highlight in the cluster overlay.
        alpha (float): Transparency factor for overlays (between 0 and 1).
    """
    mask_pattern = re.compile(r"mask_(\d+)\.png")

    for fname in sorted(os.listdir(mask_dir)):
        match = mask_pattern.match(fname)
        if not match:
            continue

        image_id = f"image_{match.group(1)}"
        if image_id not in dataset.image_groups:
            continue

        # Load GT mask (grayscale)
        mask_path = os.path.join(mask_dir, fname)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        # Get dataset index and patches
        image_index = list(dataset.image_groups.keys()).index(image_id)
        patches = dataset[image_index]
        patches_np = [p.cpu().numpy() if isinstance(p, torch.Tensor) else p for p in patches]

        # Reconstruct RGB image
        rgb_reconstructed = reconstruct_from_overlapping_patches_priority(patches_np)
        rgb_image = np.transpose(rgb_reconstructed, (1, 2, 0))  # HWC
        rgb_image = (rgb_image * 255).astype(np.uint8)

        # --- GT MASK OVERLAY ---
        mask_binary = (mask < 128).astype(np.uint8)
        blended_mask = overlay_mask_on_grayscale(rgb_image, mask_binary, color=(255, 0, 0), alpha=alpha)

        # --- CLUSTER OVERLAY ---
        labels = applyGMM(gmm, autoencoder, device, patches)
        labels_64 = assemble_cluster_map_from_18x18_priority(labels)
        binary_cluster = create_binary_cluster(labels_64, target_class)
        cluster_upscaled = cv2.resize(binary_cluster, (512, 512), interpolation=cv2.INTER_NEAREST)
        blended_cluster = overlay_mask_on_grayscale(rgb_image, cluster_upscaled.astype(np.uint8), color=(0, 255, 0), alpha=alpha)

        # --- PLOT ---
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        axes[0].imshow(blended_mask)
        axes[0].set_title(f"{image_id} — GT Mask (Red)")
        axes[0].axis("off")

        axes[1].imshow(blended_cluster)
        axes[1].set_title(f"{image_id} — Obtained Cluster")
        axes[1].axis("off")

        red_patch = mpatches.Patch(color='red', label='Ground Truth Mask')
        green_patch = mpatches.Patch(color='green', label=f'Cluster {target_class}')
        fig.legend(handles=[red_patch, green_patch], loc='lower center', ncol=2)
        plt.tight_layout()
        plt.show()