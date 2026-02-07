"""
Universal Adversarial Perturbations (UAP) - Pseudo Code with TODOs
Based on Moosavi-Dezfooli et al. (CVPR 2017)

This file contains the structure and pseudo code for implementing UAP.
Fill in the TODO sections to complete the implementation.
"""

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
import json
import os
import urllib.request
from torch.utils.data import DataLoader, Subset


# ============================================================================
# PART 1: SETUP & DATA PREPARATION
# ============================================================================

def load_cifar100_dataset(data_dir='./data'):
    """
    Load CIFAR-100 dataset
    - Use torchvision.datasets.CIFAR100
    - Apply appropriate transforms (normalization, etc.)
    - Return train_loader and test_loader
    
    Args:
        data_dir: Directory to store/load CIFAR-100 dataset
    
    Returns:
        train_loader, test_loader: DataLoaders for train and test sets
    """
    # Create data directory if it doesn't exist
    os.makedirs(data_dir, exist_ok=True)
    
    # Define transforms with CIFAR-100 normalization
    mean, std = get_cifar100_mean_std()
    transform_train = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    
    # Load CIFAR-100 train dataset
    train_dataset = torchvision.datasets.CIFAR100(
        root=data_dir, train=True, download=True, transform=transform_train
    )
    
    # Load CIFAR-100 test dataset
    test_dataset = torchvision.datasets.CIFAR100(
        root=data_dir, train=False, download=True, transform=transform_test
    )
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=2)
    
    return train_loader, test_loader


def try_load_from_pytorch_cifar_models(model_name='resnet18', num_classes=100):
    """
    Try to load model using pytorch-cifar-models package if installed.
    
    Args:
        model_name: 'resnet18' or 'vgg16'
        num_classes: 100 for CIFAR-100
    
    Returns:
        model or None if package not available
    """
    try:
        import pytorch_cifar_models
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Map model names
        model_map = {
            'resnet18': 'resnet18',
            'vgg16': 'vgg16'
        }
        
        if model_name in model_map:
            # Load pre-trained model from pytorch-cifar-models
            model = pytorch_cifar_models.__dict__[f'cifar100_{model_map[model_name]}'](pretrained=True)
            model = model.to(device)
            model.eval()
            print(f"✓ Loaded pre-trained {model_name} from pytorch-cifar-models package")
            return model
    except ImportError:
        pass
    except Exception as e:
        print(f"Warning: Could not load from pytorch-cifar-models: {e}")
    
    return None


def download_pretrained_cifar_model(model_name='resnet18', num_classes=100, model_dir='./checkpoints'):
    """
    Download pre-trained CIFAR model weights from PyTorch CIFAR Models repository.
    Uses models from kuangliu/pytorch-cifar or similar repositories.
    
    Args:
        model_name: 'resnet18' or 'vgg16'
        num_classes: 100 for CIFAR-100
        model_dir: Directory to store model checkpoints
    
    Returns:
        Path to downloaded checkpoint file
    """
    # Create model directory if it doesn't exist
    os.makedirs(model_dir, exist_ok=True)
    
    # Model URLs from pytorch-cifar repository
    # These are common pre-trained CIFAR-100 models
    model_urls = {
        'resnet18': {
            100: 'https://github.com/weiaicunzai/pytorch-cifar100/releases/download/resnet/resnet-18-epoch-195.pth',
            # Alternative: 'https://github.com/kuangliu/pytorch-cifar/raw/master/checkpoint/resnet18.pth'
        },
        'vgg16': {
            100: 'https://github.com/weiaicunzai/pytorch-cifar100/releases/download/vgg/vgg-16-epoch-195.pth',
        }
    }
    
    checkpoint_path = os.path.join(model_dir, f'{model_name}_cifar{num_classes}.pth')
    
    # Check if already downloaded
    if os.path.exists(checkpoint_path):
        print(f"Found existing checkpoint at {checkpoint_path}")
        return checkpoint_path
    
    # Try to download
    if model_name in model_urls and num_classes in model_urls[model_name]:
        url = model_urls[model_name][num_classes]
        print(f"Downloading pre-trained {model_name} for CIFAR-{num_classes} from {url}")
        try:
            urllib.request.urlretrieve(url, checkpoint_path)
            print(f"Downloaded to {checkpoint_path}")
            return checkpoint_path
        except Exception as e:
            print(f"Failed to download from URL: {e}")
            print("You may need to download the model manually or train it yourself.")
            return None
    else:
        print(f"No pre-configured URL for {model_name} on CIFAR-{num_classes}")
        return None


def load_pretrained_model(model_name='resnet18', num_classes=100, pretrained_path=None, 
                          download_pretrained=True, model_dir='./checkpoints'):
    """
    Load pre-trained ResNet-18 or VGG-16 model from PyTorch CIFAR Models
    - Load model architecture adapted for CIFAR-100
    - Load pre-trained weights (trained on CIFAR-100)
    - Set model to eval mode
    - Move to GPU if available
    
    This function tries multiple methods in order:
    1. pytorch-cifar-models package (if installed)
    2. Local checkpoint file (if provided)
    3. Automatic download from GitHub repositories
    4. Falls back to random initialization
    
    Args:
        model_name: 'resnet18' or 'vgg16'
        num_classes: Number of classes (100 for CIFAR-100)
        pretrained_path: Path to pre-trained weights (if None, will try to download)
        download_pretrained: If True, attempt to download pre-trained weights automatically
        model_dir: Directory to store/load model checkpoints
    
    Returns:
        model: Pre-trained model in eval mode
    """
    # First, try to load from pytorch-cifar-models package
    if download_pretrained:
        model = try_load_from_pytorch_cifar_models(model_name, num_classes)
        if model is not None:
            return model
    
    # Check if GPU is available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model architecture adapted for CIFAR-100 (32x32 images)
    if model_name == 'resnet18':
        # ResNet-18 for CIFAR-100
        model = torchvision.models.resnet18(pretrained=False, num_classes=num_classes)
        # Modify first conv layer for 32x32 input (CIFAR-100) instead of 224x224
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()  # Remove maxpool for CIFAR-100
    elif model_name == 'vgg16':
        # VGG-16 for CIFAR-100
        model = torchvision.models.vgg16(pretrained=False, num_classes=num_classes)
        # Modify features for 32x32 input
        model.features[0] = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1)
    else:
        raise ValueError(f"Unknown model name: {model_name}. Choose 'resnet18' or 'vgg16'")
    
    # Load pre-trained weights
    if pretrained_path is None and download_pretrained:
        # Try to download pre-trained weights
        pretrained_path = download_pretrained_cifar_model(model_name, num_classes, model_dir)
    
    if pretrained_path is not None and os.path.exists(pretrained_path):
        try:
            checkpoint = torch.load(pretrained_path, map_location=device)
            
            # Handle different checkpoint formats
            if isinstance(checkpoint, dict):
                if 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                elif 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                elif 'net' in checkpoint:
                    state_dict = checkpoint['net']
                else:
                    state_dict = checkpoint
            else:
                state_dict = checkpoint
            
            # Remove 'module.' prefix if present (from DataParallel)
            if any(k.startswith('module.') for k in state_dict.keys()):
                state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
            
            # Load state dict
            try:
                model.load_state_dict(state_dict, strict=True)
                print(f"✓ Loaded pre-trained weights from {pretrained_path}")
            except RuntimeError as e:
                print(f"Warning: Could not load all weights strictly: {e}")
                print("Attempting to load with strict=False...")
                model.load_state_dict(state_dict, strict=False)
                print(f"✓ Loaded pre-trained weights (partial) from {pretrained_path}")
        except Exception as e:
            print(f"Warning: Failed to load weights from {pretrained_path}: {e}")
            print("Using randomly initialized weights. Model may need training.")
    else:
        if pretrained_path is None:
            print("Warning: No pre-trained weights path provided.")
        else:
            print(f"Warning: Pre-trained weights not found at {pretrained_path}")
        print("Using randomly initialized weights. Model may need training.")
        print("\nTo get pre-trained models, you can:")
        print("  1. Install pytorch-cifar-models: pip install pytorch-cifar-models")
        print("  2. Download from: https://github.com/kuangliu/pytorch-cifar")
        print("  3. Download from: https://github.com/weiaicunzai/pytorch-cifar100")
        print("  4. Train the model yourself on CIFAR-100")
    
    # Set to eval mode
    model.eval()
    
    # Move to device
    model = model.to(device)
    
    return model


def get_training_subset(train_dataset, subset_size=1000):
    """
    Create a subset of training data for UAP computation
    - Randomly sample subset_size images from training set
    - Return DataLoader for the subset
    
    Args:
        train_dataset: Full training dataset
        subset_size: Number of images to use (500-1000)
    
    Returns:
        subset_loader: DataLoader for the subset
    """
    # Get random indices
    indices = torch.randperm(len(train_dataset))[:subset_size]
    
    # Create subset
    subset = Subset(train_dataset, indices)
    
    # Create DataLoader (batch_size=1 for individual image processing)
    subset_loader = DataLoader(subset, batch_size=1, shuffle=False, num_workers=2)
    
    return subset_loader


# ============================================================================
# PART 2: CORE UAP ALGORITHM COMPONENTS
# ============================================================================

def find_minimal_perturbation(model, image, current_perturbation, max_iter=50):
    """
    Find minimal perturbation Δv_i that misclassifies (image + current_perturbation)
    This is similar to DeepFool algorithm.
    
    Algorithm:
    1. Start with image + current_perturbation
    2. While still correctly classified and iterations < max_iter:
       a. Compute gradients w.r.t. input
       b. Find direction to decision boundary
       c. Add small step in that direction
    3. Return the perturbation needed
    
    Args:
        model: Pre-trained model
        image: Original image (1, C, H, W)
        current_perturbation: Current universal perturbation (1, C, H, W)
        max_iter: Maximum iterations
    
    Returns:
        delta_v: Minimal perturbation to misclassify (image + current_perturbation)
    """
    device = image.device
    
    # Set requires_grad for input
    perturbed_image = (image + current_perturbation).clone().detach()
    perturbed_image.requires_grad = True
    
    # Get original prediction
    with torch.no_grad():
        output = model(perturbed_image)
        original_pred = output.argmax(dim=1)
    
    # Iterative refinement loop
    for iteration in range(max_iter):
        # Forward pass
        output = model(perturbed_image)
        
        # Check if misclassified
        current_pred = output.argmax(dim=1)
        if current_pred != original_pred:
            break
        
        # Compute gradients
        loss = output[0, original_pred]
        model.zero_grad()
        if perturbed_image.grad is not None:
            perturbed_image.grad.zero_()
        loss.backward()
        grad = perturbed_image.grad.data.clone()
        
        # Compute step direction (towards decision boundary)
        step = compute_step_direction(output, original_pred, grad)
        
        # Update perturbed_image
        perturbed_image = perturbed_image + step
        perturbed_image = perturbed_image.detach()
        perturbed_image.requires_grad = True
    
    # Compute delta_v (difference from original)
    delta_v = perturbed_image - image - current_perturbation
    
    return delta_v.detach()


def compute_step_direction(output, original_pred, grad):
    """
    Compute step direction towards decision boundary (DeepFool algorithm)
    - Find the class that would be predicted if we move in gradient direction
    - Compute the minimal step needed to reach decision boundary
    
    Args:
        output: Model output logits
        original_pred: Original predicted class
        grad: Gradient w.r.t. input
    
    Returns:
        step: Step vector to add to input
    """
    # Find the class with highest logit (excluding original)
    num_classes = output.shape[1]
    output_copy = output.clone()
    output_copy[0, original_pred] = -float('inf')  # Exclude original class
    target_class = output_copy.argmax(dim=1)
    
    # Compute distance to decision boundary
    # Distance = (f_target - f_original) / ||grad_target - grad_original||
    f_original = output[0, original_pred]
    f_target = output[0, target_class]
    
    # For simplicity, use gradient of original class
    # In full DeepFool, we'd need gradient of target class too
    # Simplified version: move in direction that decreases original class confidence
    grad_norm = torch.norm(grad.view(-1), p=2)
    if grad_norm < 1e-8:
        return torch.zeros_like(grad)
    
    # Compute step size (simplified DeepFool)
    step_size = (f_original - f_target + 1e-8) / (grad_norm + 1e-8)
    step = -step_size * grad / (grad_norm + 1e-8)  # Negative gradient to decrease original class
    
    return step


def project_to_norm_constraint(perturbation, norm_type='Linf', xi=0.1):
    """
    Project perturbation to satisfy norm constraint ||v||_p ≤ ξ
    
    For L∞ norm: Clip each pixel to [-ξ, ξ]
    For L₂ norm: Normalize if ||v||_2 > ξ
    
    Args:
        perturbation: Universal perturbation tensor
        norm_type: 'Linf' or 'L2'
        xi: Maximum allowed norm value
    
    Returns:
        projected_perturbation: Perturbation satisfying the constraint
    """
    # Implement L∞ constraint
    if norm_type == 'Linf' or norm_type == 'Linfinity':
        # Clip values to [-xi, xi]
        projected = torch.clamp(perturbation, -xi, xi)
    
    # Implement L₂ constraint
    elif norm_type == 'L2':
        # Compute L2 norm
        l2_norm = torch.norm(perturbation.view(-1), p=2)
        if l2_norm > xi:
            # Normalize to have norm = xi
            projected = perturbation * (xi / l2_norm)
        else:
            projected = perturbation
    else:
        raise ValueError(f"Unknown norm type: {norm_type}")
    
    return projected


def compute_uap(model, subset_loader, norm_type='Linf', xi=0.1, max_iterations=10):
    """
    Main UAP Algorithm - Iterative computation of universal perturbation
    
    Algorithm from Moosavi-Dezfooli et al. (2017):
    1. Initialize v = 0
    2. For each image x_i in subset:
       a. If x_i + v is already misclassified, skip
       b. Otherwise, find minimal perturbation Δv_i that misclassifies x_i + v
       c. Update: v = v + Δv_i
       d. Project v to constraint: ||v||_p ≤ ξ
    3. Repeat until convergence or max_iterations
    
    Args:
        model: Pre-trained model
        subset_loader: DataLoader for training subset
        norm_type: 'Linf' or 'L2'
        xi: Maximum perturbation magnitude
        max_iterations: Maximum number of passes through dataset
    
    Returns:
        universal_perturbation: Computed universal perturbation tensor
        fooling_rate_history: List of fooling rates after each iteration
    """
    # Initialize universal perturbation to zero
    # Get shape from first image
    device = next(model.parameters()).device
    for images, _ in subset_loader:
        image_shape = images.shape  # (1, C, H, W)
        break
    universal_perturbation = torch.zeros(image_shape, device=device)
    
    # Track fooling rate history
    fooling_rate_history = []
    
    # Main iteration loop
    for iteration in range(max_iterations):
        print(f"Iteration {iteration + 1}/{max_iterations}")
        
        # Count how many images are already fooled
        already_fooled = 0
        processed = 0
        
        # Iterate through subset
        for batch_idx, (images, labels) in enumerate(subset_loader):
            images = images.to(device)
            
            # Check if already misclassified
            with torch.no_grad():
                perturbed = images + universal_perturbation
                output_perturbed = model(perturbed)
                pred_perturbed = output_perturbed.argmax(dim=1)
                
                output_original = model(images)
                pred_original = output_original.argmax(dim=1)
                
                if pred_perturbed != pred_original:
                    already_fooled += 1
                    processed += 1
                    continue
            
            # Find minimal perturbation for this image
            delta_v = find_minimal_perturbation(
                model, images, universal_perturbation
            )
            
            # Update universal perturbation
            universal_perturbation = universal_perturbation + delta_v
            
            # Project to norm constraint
            universal_perturbation = project_to_norm_constraint(
                universal_perturbation, norm_type, xi
            )
            
            processed += 1
            if (batch_idx + 1) % 100 == 0:
                print(f"  Processed {batch_idx + 1}/{len(subset_loader)} images")
        
        # Compute fooling rate on subset
        current_fooling_rate = compute_fooling_rate(
            model, subset_loader, universal_perturbation
        )
        fooling_rate_history.append(current_fooling_rate)
        print(f"Fooling rate: {current_fooling_rate:.2f}%")
        
        # Check convergence (optional)
        if current_fooling_rate > 0.95:  # 95% fooling rate
            print("Converged!")
            break
    
    return universal_perturbation, fooling_rate_history


# ============================================================================
# PART 3: EVALUATION FUNCTIONS
# ============================================================================

def compute_fooling_rate(model, data_loader, perturbation):
    """
    Compute fooling rate on a dataset
    
    Fooling Rate = (Number of images where prediction changed) / (Total images) × 100%
    
    Args:
        model: Pre-trained model
        data_loader: DataLoader for dataset
        perturbation: Universal perturbation to apply
    
    Returns:
        fooling_rate: Percentage of images where label changed
    """
    # Initialize counters
    total_images = 0
    fooled_images = 0
    
    device = next(model.parameters()).device
    
    # Iterate through dataset
    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            
            # Get original predictions
            output_original = model(images)
            pred_original = output_original.argmax(dim=1)
            
            # Apply perturbation
            perturbed_images = images + perturbation.to(device)
            
            # Get predictions on perturbed images
            output_perturbed = model(perturbed_images)
            pred_perturbed = output_perturbed.argmax(dim=1)
            
            # Count misclassifications
            fooled = (pred_perturbed != pred_original).sum().item()
            fooled_images += fooled
            total_images += images.size(0)
    
    # Calculate fooling rate
    fooling_rate = (fooled_images / total_images) * 100.0 if total_images > 0 else 0.0
    
    return fooling_rate


def evaluate_on_test_set(model, test_loader, perturbation):
    """
    Evaluate UAP on entire CIFAR-100 test set
    
    Args:
        model: Pre-trained model
        test_loader: Test set DataLoader
        perturbation: Universal perturbation
    
    Returns:
        fooling_rate: Fooling rate on test set
        detailed_results: Dictionary with detailed metrics
    """
    # Compute fooling rate
    fooling_rate = compute_fooling_rate(model, test_loader, perturbation)
    
    # Optionally compute additional metrics
    device = next(model.parameters()).device
    total_images = 0
    correct_original = 0
    correct_perturbed = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            # Original accuracy
            output_original = model(images)
            pred_original = output_original.argmax(dim=1)
            correct_original += (pred_original == labels).sum().item()
            
            # Perturbed accuracy
            perturbed_images = images + perturbation.to(device)
            output_perturbed = model(perturbed_images)
            pred_perturbed = output_perturbed.argmax(dim=1)
            correct_perturbed += (pred_perturbed == labels).sum().item()
            
            total_images += images.size(0)
    
    original_accuracy = (correct_original / total_images) * 100.0 if total_images > 0 else 0.0
    perturbed_accuracy = (correct_perturbed / total_images) * 100.0 if total_images > 0 else 0.0
    
    detailed_results = {
        'fooling_rate': fooling_rate,
        'original_accuracy': original_accuracy,
        'perturbed_accuracy': perturbed_accuracy,
    }
    
    return fooling_rate, detailed_results


# ============================================================================
# PART 4: VISUALIZATION FUNCTIONS
# ============================================================================

def visualize_perturbation(perturbation, save_path='uap_visualization.png'):
    """
    Visualize the universal perturbation
    
    - Display perturbation as an image
    - Normalize for visualization (scale to [0, 1] or use colormap)
    - Analyze if it looks like random noise or has structural patterns
    
    Args:
        perturbation: Universal perturbation tensor (C, H, W) or (1, C, H, W)
        save_path: Path to save visualization
    """
    # Convert to numpy and handle dimensions
    if perturbation.dim() == 4:  # (1, C, H, W)
        perturbation = perturbation.squeeze(0)
    
    perturbation_np = perturbation.detach().cpu().numpy()
    
    # For CIFAR-100 (3 channels), show each channel separately and combined RGB
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    
    # Normalize for visualization (symmetric around 0)
    max_val = abs(perturbation_np).max()
    perturbation_normalized = perturbation_np / (2 * max_val + 1e-8) + 0.5
    perturbation_normalized = np.clip(perturbation_normalized, 0, 1)
    
    # Show each channel separately
    for i in range(3):  # For RGB channels
        row = i // 2
        col = i % 2
        if row < 2 and col < 2:
            axes[row, col].imshow(perturbation_normalized[i], cmap='RdBu', vmin=0, vmax=1)
            axes[row, col].set_title(f'Channel {i} (R/G/B)')
            axes[row, col].axis('off')
    
    # Show combined RGB image
    axes[1, 1].imshow(np.transpose(perturbation_normalized, (1, 2, 0)))
    axes[1, 1].set_title('Combined RGB Perturbation')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved perturbation visualization to {save_path}")


def visualize_perturbed_images(original_images, perturbed_images, labels, 
                              model, num_samples=5, save_path='comparison.png'):
    """
    Visualize original vs perturbed images with predictions
    
    Args:
        original_images: Batch of original images
        perturbed_images: Batch of perturbed images
        labels: True labels
        model: Model for predictions
        num_samples: Number of samples to visualize
        save_path: Path to save visualization
    """
    # Get predictions
    with torch.no_grad():
        pred_original = model(original_images).argmax(dim=1)
        pred_perturbed = model(perturbed_images).argmax(dim=1)
    
    # Denormalize for visualization
    mean, std = get_cifar100_mean_std()
    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)
    
    num_samples = min(num_samples, original_images.size(0))
    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4*num_samples))
    
    for i in range(num_samples):
        # Denormalize images
        orig_img = original_images[i] * std.to(original_images.device) + mean.to(original_images.device)
        pert_img = perturbed_images[i] * std.to(perturbed_images.device) + mean.to(perturbed_images.device)
        diff = pert_img - orig_img
        
        # Clamp to [0, 1]
        orig_img = torch.clamp(orig_img, 0, 1)
        pert_img = torch.clamp(pert_img, 0, 1)
        diff = (diff - diff.min()) / (diff.max() - diff.min() + 1e-8)
        
        # Convert to numpy
        orig_np = orig_img.cpu().numpy().transpose(1, 2, 0)
        pert_np = pert_img.cpu().numpy().transpose(1, 2, 0)
        diff_np = diff.cpu().numpy().transpose(1, 2, 0)
        
        # Original image
        axes[i, 0].imshow(orig_np)
        axes[i, 0].set_title(f'Original\nPred: {pred_original[i].item()}, True: {labels[i].item()}')
        axes[i, 0].axis('off')
        
        # Perturbed image
        axes[i, 1].imshow(pert_np)
        axes[i, 1].set_title(f'Perturbed\nPred: {pred_perturbed[i].item()}, True: {labels[i].item()}')
        axes[i, 1].axis('off')
        
        # Difference
        axes[i, 2].imshow(diff_np)
        axes[i, 2].set_title('Perturbation')
        axes[i, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved comparison visualization to {save_path}")


# ============================================================================
# PART 5: MAIN EXECUTION
# ============================================================================

def main(data_dir='./data', model_dir='./checkpoints', results_dir='./results'):
    """
    Main execution function
    Orchestrates the entire UAP computation and evaluation pipeline
    
    Args:
        data_dir: Directory to store/load CIFAR-100 dataset (default: './data')
        model_dir: Directory to store/load model checkpoints (default: './checkpoints')
        results_dir: Directory to save results and visualizations (default: './results')
    """
    print("=" * 60)
    print("Universal Adversarial Perturbations (UAP) Implementation")
    print("=" * 60)
    
    # Create results directory
    os.makedirs(results_dir, exist_ok=True)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Data directory: {data_dir}")
    print(f"Model directory: {model_dir}")
    print(f"Results directory: {results_dir}")
    
    # Step 1: Load dataset
    print("\n[Step 1] Loading CIFAR-100 dataset...")
    train_loader, test_loader = load_cifar100_dataset(data_dir=data_dir)
    print(f"Train set size: {len(train_loader.dataset)}")
    print(f"Test set size: {len(test_loader.dataset)}")
    
    # Step 2: Load pre-trained model
    print("\n[Step 2] Loading pre-trained model...")
    # The function will attempt to download pre-trained weights automatically
    # If download fails, you can manually download from:
    # https://github.com/kuangliu/pytorch-cifar or https://github.com/weiaicunzai/pytorch-cifar100
    model = load_pretrained_model(
        model_name='resnet18', 
        num_classes=100, 
        pretrained_path=None,  # Set to path if you have local weights
        download_pretrained=True,  # Set to True to auto-download
        model_dir=model_dir
    )
    print("Model loaded successfully!")
    
    # Step 3: Create training subset
    print("\n[Step 3] Creating training subset...")
    subset_size = 1000  # Use 500-1000 images as per assignment
    subset_loader = get_training_subset(train_loader.dataset, subset_size=subset_size)
    print(f"Subset size: {subset_size}")
    
    # Step 4: Compute Universal Perturbation
    print("\n[Step 4] Computing Universal Adversarial Perturbation...")
    universal_perturbation, fooling_rate_history = compute_uap(
        model=model,
        subset_loader=subset_loader,
        norm_type='Linf',  # or 'L2'
        xi=0.1,  # Maximum perturbation magnitude (adjust as needed)
        max_iterations=10
    )
    
    # Step 5: Evaluate on test set
    print("\n[Step 5] Evaluating on test set...")
    test_fooling_rate, detailed_results = evaluate_on_test_set(
        model, test_loader, universal_perturbation
    )
    print(f"\nTest Set Results:")
    print(f"  Fooling Rate: {test_fooling_rate:.2f}%")
    print(f"  Original Accuracy: {detailed_results['original_accuracy']:.2f}%")
    print(f"  Perturbed Accuracy: {detailed_results['perturbed_accuracy']:.2f}%")
    
    # Step 6: Visualize perturbation
    print("\n[Step 6] Visualizing perturbation...")
    perturbation_viz_path = os.path.join(results_dir, 'uap_perturbation.png')
    visualize_perturbation(universal_perturbation, perturbation_viz_path)
    
    # Step 7: Save results
    print("\n[Step 7] Saving results...")
    perturbation_path = os.path.join(results_dir, 'universal_perturbation.pt')
    torch.save(universal_perturbation, perturbation_path)
    print(f"Saved universal perturbation to '{perturbation_path}'")
    
    # Save results dictionary
    results = {
        'test_fooling_rate': float(test_fooling_rate),
        'fooling_rate_history': [float(x) for x in fooling_rate_history],
        'detailed_results': {k: float(v) for k, v in detailed_results.items()}
    }
    results_json_path = os.path.join(results_dir, 'uap_results.json')
    with open(results_json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to '{results_json_path}'")
    
    print("\n" + "=" * 60)
    print("Implementation complete!")
    print("=" * 60)


# ============================================================================
# HELPER FUNCTIONS (Optional - implement as needed)
# ============================================================================

def denormalize_image(image, mean, std):
    """
    Denormalize image for visualization
    Reverse the normalization applied during data loading
    """
    # Denormalize
    if isinstance(mean, list):
        mean = torch.tensor(mean).view(-1, 1, 1).to(image.device)
    if isinstance(std, list):
        std = torch.tensor(std).view(-1, 1, 1).to(image.device)
    
    denormalized = image * std + mean
    return denormalized


def get_cifar100_mean_std():
    """
    Return CIFAR-100 mean and std for normalization
    
    Returns:
        mean: List of mean values for RGB channels
        std: List of std values for RGB channels
    """
    # CIFAR-100 normalization values
    mean = [0.5071, 0.4867, 0.4408]
    std = [0.2675, 0.2565, 0.2761]
    return mean, std


if __name__ == "__main__":
    # You can customize these directories here
    DATA_DIR = './data'           # Directory for CIFAR-100 dataset
    MODEL_DIR = './checkpoints'   # Directory for model checkpoints
    RESULTS_DIR = './results'     # Directory for saving results and visualizations
    
    # Example: Use custom directories
    # DATA_DIR = '/path/to/your/data'
    # MODEL_DIR = '/path/to/your/models'
    # RESULTS_DIR = '/path/to/your/results'
    
    main(
        data_dir=DATA_DIR,
        model_dir=MODEL_DIR,
        results_dir=RESULTS_DIR
    )
