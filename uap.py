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
import copy
from torch.utils.data import DataLoader, Subset


# ============================================================================
# PART 1: SETUP & DATA PREPARATION
# ============================================================================

class NormalizedModel(nn.Module):
    """Wrapper that applies normalization inside the model forward pass."""
    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer('mean', torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x - self.mean) / self.std
        return self.model(x)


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
    
    # Only convert to tensor; normalization is handled inside the model
    transform_train = transforms.Compose([
        transforms.ToTensor(),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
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
    Try to load model using torch.hub.load from pytorch-cifar-models repository.

    Args:
        model_name: 'resnet18', 'resnet56', 'vgg16', 'vgg16_bn', etc.
        num_classes: 100 for CIFAR-100

    Returns:
        model or None if loading fails
    """
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Map model names to torch.hub model names
        # Available models: https://github.com/chenyaofo/pytorch-cifar-models
        model_map = {
            'resnet18': 'cifar100_resnet18',
            'resnet20': 'cifar100_resnet20',
            'resnet32': 'cifar100_resnet32',
            'resnet44': 'cifar100_resnet44',
            'resnet56': 'cifar100_resnet56',
            'vgg11_bn': 'cifar100_vgg11_bn',
            'vgg13_bn': 'cifar100_vgg13_bn',
            'vgg16_bn': 'cifar100_vgg16_bn',
            'vgg19_bn': 'cifar100_vgg19_bn',
            'vgg16': 'cifar100_vgg16_bn',  # Map vgg16 to vgg16_bn
            'mobilenetv2_x0_5': 'cifar100_mobilenetv2_x0_5',
            'mobilenetv2_x0_75': 'cifar100_mobilenetv2_x0_75',
            'mobilenetv2_x1_0': 'cifar100_mobilenetv2_x1_0',
            'mobilenetv2_x1_4': 'cifar100_mobilenetv2_x1_4',
            'shufflenetv2_x0_5': 'cifar100_shufflenetv2_x0_5',
            'shufflenetv2_x1_0': 'cifar100_shufflenetv2_x1_0',
            'shufflenetv2_x1_5': 'cifar100_shufflenetv2_x1_5',
            'shufflenetv2_x2_0': 'cifar100_shufflenetv2_x2_0',
            'repvgg_a0': 'cifar100_repvgg_a0',
            'repvgg_a1': 'cifar100_repvgg_a1',
            'repvgg_a2': 'cifar100_repvgg_a2',
        }

        if model_name in model_map:
            # Load pre-trained model from torch.hub
            # Using chenyaofo/pytorch-cifar-models repository
            hub_model_name = model_map[model_name]
            model = torch.hub.load('chenyaofo/pytorch-cifar-models', hub_model_name, pretrained=True)
            model = model.to(device)
            model.eval()
            print(f"  ✓ Loaded pre-trained {model_name} from torch.hub (chenyaofo/pytorch-cifar-models)")
            return model
    except Exception as e:
        print(f"  Warning: Could not load from torch.hub: {e}")

    return None


def download_pretrained_cifar_model(model_name='resnet18', num_classes=100, model_dir='./checkpoints'):
    """
    Download pre-trained CIFAR model weights from PyTorch CIFAR Models repository.
    Uses models from kuangliu/pytorch-cifar or similar repositories.

    Args:
        model_name: 'resnet18', 'resnet56', 'vgg16', 'vgg16_bn', etc.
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
        },
        'resnet56': {
            100: 'https://github.com/weiaicunzai/pytorch-cifar100/releases/download/resnet/resnet-56-epoch-195.pth',
        },
        'vgg16': {
            100: 'https://github.com/weiaicunzai/pytorch-cifar100/releases/download/vgg/vgg-16-epoch-195.pth',
        },
        'vgg16_bn': {
            100: 'https://github.com/weiaicunzai/pytorch-cifar100/releases/download/vgg/vgg-16-epoch-195.pth',
        }
    }

    checkpoint_path = os.path.join(model_dir, f'{model_name}_cifar{num_classes}.pth')

    # Check if already downloaded
    if os.path.exists(checkpoint_path):
        print(f"  Found existing checkpoint at {checkpoint_path}")
        return checkpoint_path

    # Try to download
    if model_name in model_urls and num_classes in model_urls[model_name]:
        url = model_urls[model_name][num_classes]
        print(f"  Downloading pre-trained {model_name} for CIFAR-{num_classes} from {url}")
        try:
            urllib.request.urlretrieve(url, checkpoint_path)
            print(f"  Downloaded to {checkpoint_path}")
            return checkpoint_path
        except Exception as e:
            print(f"  Failed to download from URL: {e}")
            print("  You may need to download the model manually or train it yourself.")
            return None
    else:
        print(f"  No pre-configured URL for {model_name} on CIFAR-{num_classes}")
        return None


def load_pretrained_model(model_name='resnet18', num_classes=100, pretrained_path=None,
                          download_pretrained=True, model_dir='./checkpoints'):
    """
    Load pre-trained model from PyTorch CIFAR Models
    - Load model architecture adapted for CIFAR-100
    - Load pre-trained weights (trained on CIFAR-100)
    - Set model to eval mode
    - Move to GPU if available

    This function tries multiple methods in order:
    1. pytorch-cifar-models package via torch.hub (recommended)
    2. Local checkpoint file (if provided)
    3. Automatic download from GitHub repositories
    4. Falls back to random initialization

    Args:
        model_name: 'resnet18', 'resnet56', 'vgg16', 'vgg16_bn', etc.
        num_classes: Number of classes (100 for CIFAR-100)
        pretrained_path: Path to pre-trained weights (if None, will try to download)
        download_pretrained: If True, attempt to download pre-trained weights automatically
        model_dir: Directory to store/load model checkpoints

    Returns:
        model: Pre-trained model in eval mode
    """
    mean, std = get_cifar100_mean_std()

    # First, try to load from pytorch-cifar-models package via torch.hub
    if download_pretrained:
        model = try_load_from_pytorch_cifar_models(model_name, num_classes)
        if model is not None:
            return NormalizedModel(model, mean, std).to(next(model.parameters()).device)

    # Check if GPU is available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load model architecture adapted for CIFAR-100 (32x32 images)
    if model_name == 'resnet18':
        # ResNet-18 for CIFAR-100
        model = torchvision.models.resnet18(pretrained=False, num_classes=num_classes)
        # Modify first conv layer for 32x32 input (CIFAR-100) instead of 224x224
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()  # Remove maxpool for CIFAR-100
    elif model_name == 'resnet56':
        # ResNet-56 for CIFAR-100 (uses different architecture than ImageNet ResNets)
        # Try to use torchvision or fall back to basic resnet
        model = torchvision.models.resnet18(pretrained=False, num_classes=num_classes)
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
        print("  Note: Using ResNet-18 architecture as fallback for ResNet-56")
    elif model_name in ['vgg16', 'vgg16_bn']:
        # VGG-16 with batch normalization for CIFAR-100
        model = torchvision.models.vgg16_bn(pretrained=False, num_classes=num_classes)
        # Modify classifier for CIFAR-100 (smaller feature maps)
        model.classifier = nn.Sequential(
            nn.Linear(512, 4096),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(4096, num_classes),
        )
    else:
        raise ValueError(f"Unknown model name: {model_name}. Choose 'resnet18', 'resnet56', 'vgg16', or 'vgg16_bn'")
    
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
    
    # Wrap with normalization, set to eval mode, and move to device
    model = NormalizedModel(model, mean, std)
    model.eval()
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

def zero_gradients(x):
    """
    Zero out gradients for a tensor.
    
    Args:
        x: Tensor with potential gradients
    """
    if x.grad is not None:
        x.grad.zero_()


def find_minimal_perturbation(model, image, current_perturbation, max_iter=50, overshoot=0.02, num_classes=100):
    """
    Find minimal perturbation Δv_i that misclassifies (image + current_perturbation)
    Full DeepFool algorithm implementation.
    
    This is the complete DeepFool algorithm that:
    1. Computes gradients for multiple classes (top candidates)
    2. Finds the exact distance to decision boundary
    3. Uses overshoot to push past the boundary
    
    Algorithm:
    1. Start with image + current_perturbation
    2. While still correctly classified and iterations < max_iter:
       a. Compute gradients for original class and top candidate classes
       b. Find class with minimum distance to decision boundary
       c. Compute exact step to reach boundary
       d. Add step with overshoot
    3. Return the perturbation needed
    
    Args:
        model: Pre-trained model
        image: Original image (1, C, H, W)
        current_perturbation: Current universal perturbation (1, C, H, W)
        max_iter: Maximum iterations
        overshoot: Overshoot parameter to push past decision boundary (default: 0.02)
        num_classes: Number of classes (default: 100 for CIFAR-100)
    
    Returns:
        delta_v: Minimal perturbation to misclassify (image + current_perturbation)
    """
    device = image.device
    
    # Start with image + current_perturbation
    perturbed_image = (image + current_perturbation).clone().detach().to(device)
    perturbed_image.requires_grad = True
    
    # Get original prediction and sorted class indices
    with torch.no_grad():
        output = model(perturbed_image)
        output_np = output.data.cpu().numpy().flatten()
        # Get sorted indices of predictions (descending order)
        sorted_indices = output_np.argsort()[::-1]
        original_label = sorted_indices[0]
    
    input_shape = perturbed_image.shape
    pert_image = copy.deepcopy(perturbed_image)
    
    # Initialize perturbation accumulator
    r_tot = np.zeros(input_shape, dtype=np.float32)
    
    loop_i = 0
    x = perturbed_image.clone().detach()
    x.requires_grad = True
    
    # Current prediction
    k_i = original_label
    
    # Main DeepFool loop
    while k_i == original_label and loop_i < max_iter:
        pert = np.inf
        w = np.zeros(input_shape, dtype=np.float32)
        
        # Compute gradient for original class
        output = model(x)
        output[0, original_label].backward(retain_graph=True)
        grad_orig = x.grad.data.cpu().numpy().copy()
        zero_gradients(x)
        
        # Check top candidate classes (optimization: check top 10 instead of all)
        # This speeds up computation while maintaining accuracy
        top_k = min(11, num_classes)  # Check top 10 candidates + original
        candidates = sorted_indices[1:top_k]
        
        for k in candidates:
            zero_gradients(x)
            output[0, k].backward(retain_graph=True)
            cur_grad = x.grad.data.cpu().numpy().copy()
            zero_gradients(x)
            
            # Compute difference in gradients
            w_k = cur_grad - grad_orig
            # Compute difference in logits
            f_k = (output[0, k] - output[0, original_label]).data.cpu().numpy()
            
            # Compute distance to decision boundary
            norm_w_k = np.linalg.norm(w_k.flatten()) + 1e-8
            pert_k = abs(f_k) / norm_w_k
            
            # Keep the class with minimum distance
            if pert_k < pert:
                pert = pert_k
                w = w_k
        
        # Compute step direction
        norm_w = np.linalg.norm(w.flatten()) + 1e-8
        r_i = (pert + 1e-4) * w / norm_w
        
        # Accumulate perturbation
        r_tot = r_tot + r_i
        
        # Update perturbed image with overshoot
        pert_image = image + current_perturbation + (1 + overshoot) * torch.from_numpy(r_tot).to(device)
        pert_image = pert_image.detach()
        pert_image.requires_grad = True
        x = pert_image
        
        # Check new prediction
        with torch.no_grad():
            output = model(x)
            output_np = output.data.cpu().numpy().flatten()
            k_i = np.argmax(output_np)
        
        loop_i += 1
    
    # Final perturbation with overshoot
    r_tot = (1 + overshoot) * r_tot
    delta_v = torch.from_numpy(r_tot).to(device)
    
    return delta_v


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


def compute_uap(model, subset_loader, norm_type='Linf', xi=0.1, max_iterations=10,
                print_every=10, compute_rate_every=50, deepfool_overshoot=0.02, deepfool_max_iter=50):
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
        print_every: Print progress every N images
        compute_rate_every: Compute and print fooling rate every N images
        deepfool_overshoot: Overshoot parameter for DeepFool (default: 0.02)
        deepfool_max_iter: Maximum iterations for DeepFool (default: 50)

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
    # Track step-wise fooling rates (more granular)
    step_fooling_rates = []

    total_subset_size = len(subset_loader)

    # Main iteration loop
    for iteration in range(max_iterations):
        print(f"\n{'='*60}")
        print(f"Iteration {iteration + 1}/{max_iterations}")
        print(f"{'='*60}")

        # Count how many images are already fooled
        already_fooled = 0
        updated_count = 0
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

                    # Print progress
                    if (batch_idx + 1) % print_every == 0:
                        print(f"  [{batch_idx + 1:4d}/{total_subset_size}] "
                              f"Already fooled: {already_fooled}, Updated: {updated_count}")
                    continue

            # Find minimal perturbation for this image using full DeepFool
            delta_v = find_minimal_perturbation(
                model, images, universal_perturbation,
                max_iter=deepfool_max_iter,
                overshoot=deepfool_overshoot,
                num_classes=100
            )

            # Update universal perturbation
            universal_perturbation = universal_perturbation + delta_v

            # Project to norm constraint
            universal_perturbation = project_to_norm_constraint(
                universal_perturbation, norm_type, xi
            )

            processed += 1
            updated_count += 1

            # Print progress every N images
            if (batch_idx + 1) % print_every == 0:
                print(f"  [{batch_idx + 1:4d}/{total_subset_size}] "
                      f"Already fooled: {already_fooled}, Updated: {updated_count}")

            # Compute and print fooling rate every N images
            if (batch_idx + 1) % compute_rate_every == 0:
                current_fr = compute_fooling_rate(model, subset_loader, universal_perturbation)
                step_fooling_rates.append({
                    'iteration': iteration + 1,
                    'step': batch_idx + 1,
                    'fooling_rate': current_fr
                })
                print(f"  >>> Fooling Rate @ step {batch_idx + 1}: {current_fr:.2f}%")

        # End of iteration summary
        print(f"\n  Iteration {iteration + 1} Summary:")
        print(f"    - Images already fooled: {already_fooled}/{total_subset_size}")
        print(f"    - Perturbation updates: {updated_count}")

        # Compute fooling rate on subset at end of iteration
        current_fooling_rate = compute_fooling_rate(
            model, subset_loader, universal_perturbation
        )
        fooling_rate_history.append(current_fooling_rate)
        print(f"    - Fooling Rate (end of iteration): {current_fooling_rate:.2f}%")

        # Compute perturbation statistics
        with torch.no_grad():
            pert_linf = universal_perturbation.abs().max().item()
            pert_l2 = torch.norm(universal_perturbation.view(-1), p=2).item()
        print(f"    - Perturbation L∞ norm: {pert_linf:.6f}")
        print(f"    - Perturbation L2 norm: {pert_l2:.4f}")

        # Check convergence
        if current_fooling_rate >= 95.0:
            print(f"\n  Converged! Fooling rate >= 95%")
            break

        # Early stopping if fooling rate not improving
        if len(fooling_rate_history) >= 3:
            recent_rates = fooling_rate_history[-3:]
            if max(recent_rates) - min(recent_rates) < 1.0:
                print(f"\n  Early stopping: Fooling rate plateaued at ~{current_fooling_rate:.2f}%")
                break

    return universal_perturbation, fooling_rate_history


# ============================================================================
# PART 2B: FGSM AND PGD ATTACKS (For Comparison)
# ============================================================================

def fgsm_attack(model, images, labels, epsilon=0.1):
    """
    Fast Gradient Sign Method (FGSM) - Per-image adversarial attack

    FGSM computes adversarial perturbation as:
        δ = ε * sign(∇_x L(θ, x, y))

    Args:
        model: Pre-trained model
        images: Input images (B, C, H, W)
        labels: True labels
        epsilon: Maximum perturbation magnitude (L∞ bound)

    Returns:
        perturbed_images: Adversarially perturbed images
        perturbations: The perturbations applied (per-image, not universal)
    """
    device = images.device
    images = images.clone().detach().requires_grad_(True)

    # Forward pass
    outputs = model(images)
    loss = nn.CrossEntropyLoss()(outputs, labels)

    # Backward pass
    model.zero_grad()
    loss.backward()

    # Get gradient sign
    grad_sign = images.grad.data.sign()

    # Create perturbation
    perturbations = epsilon * grad_sign

    # Create perturbed images
    perturbed_images = images + perturbations

    return perturbed_images.detach(), perturbations.detach()


def pgd_attack(model, images, labels, epsilon=0.1, alpha=0.01, num_steps=40, random_start=True):
    """
    Projected Gradient Descent (PGD) - Iterative per-image adversarial attack

    PGD is an iterative version of FGSM:
        x_{t+1} = Π_{ε}(x_t + α * sign(∇_x L(θ, x_t, y)))

    Where Π_{ε} projects back to the ε-ball around original image.

    Args:
        model: Pre-trained model
        images: Input images (B, C, H, W)
        labels: True labels
        epsilon: Maximum perturbation magnitude (L∞ bound)
        alpha: Step size for each iteration
        num_steps: Number of PGD iterations
        random_start: If True, start from random point in ε-ball

    Returns:
        perturbed_images: Adversarially perturbed images
        perturbations: The perturbations applied (per-image, not universal)
    """
    device = images.device
    original_images = images.clone().detach()

    # Random start within epsilon ball
    if random_start:
        perturbed_images = original_images + torch.empty_like(original_images).uniform_(-epsilon, epsilon)
        perturbed_images = perturbed_images.detach()
    else:
        perturbed_images = original_images.clone().detach()

    for step in range(num_steps):
        perturbed_images.requires_grad_(True)

        # Forward pass
        outputs = model(perturbed_images)
        loss = nn.CrossEntropyLoss()(outputs, labels)

        # Backward pass
        model.zero_grad()
        loss.backward()

        # PGD step
        grad_sign = perturbed_images.grad.data.sign()
        perturbed_images = perturbed_images.detach() + alpha * grad_sign

        # Project back to epsilon ball around original image
        perturbations = torch.clamp(perturbed_images - original_images, -epsilon, epsilon)
        perturbed_images = original_images + perturbations
        perturbed_images = perturbed_images.detach()

    perturbations = perturbed_images - original_images
    return perturbed_images, perturbations


def evaluate_fgsm_attack(model, data_loader, epsilon=0.1):
    """
    Evaluate FGSM attack on a dataset

    Args:
        model: Pre-trained model
        data_loader: DataLoader for dataset
        epsilon: Perturbation magnitude

    Returns:
        fooling_rate: Percentage of images where prediction changed
        success_rate: Percentage of images misclassified (w.r.t. true label)
    """
    device = next(model.parameters()).device
    total_images = 0
    fooled_images = 0
    misclassified = 0

    model.eval()

    for images, labels in data_loader:
        images = images.to(device)
        labels = labels.to(device)

        # Get original predictions
        with torch.no_grad():
            output_original = model(images)
            pred_original = output_original.argmax(dim=1)

        # Apply FGSM attack
        perturbed_images, _ = fgsm_attack(model, images, labels, epsilon)

        # Get perturbed predictions
        with torch.no_grad():
            output_perturbed = model(perturbed_images)
            pred_perturbed = output_perturbed.argmax(dim=1)

        # Count fooled (prediction changed)
        fooled_images += (pred_perturbed != pred_original).sum().item()
        # Count misclassified (wrong w.r.t. true label)
        misclassified += (pred_perturbed != labels).sum().item()
        total_images += images.size(0)

    fooling_rate = (fooled_images / total_images) * 100.0 if total_images > 0 else 0.0
    success_rate = (misclassified / total_images) * 100.0 if total_images > 0 else 0.0

    return fooling_rate, success_rate


def evaluate_pgd_attack(model, data_loader, epsilon=0.1, alpha=0.01, num_steps=40):
    """
    Evaluate PGD attack on a dataset

    Args:
        model: Pre-trained model
        data_loader: DataLoader for dataset
        epsilon: Perturbation magnitude
        alpha: Step size
        num_steps: Number of iterations

    Returns:
        fooling_rate: Percentage of images where prediction changed
        success_rate: Percentage of images misclassified (w.r.t. true label)
    """
    device = next(model.parameters()).device
    total_images = 0
    fooled_images = 0
    misclassified = 0

    model.eval()

    for images, labels in data_loader:
        images = images.to(device)
        labels = labels.to(device)

        # Get original predictions
        with torch.no_grad():
            output_original = model(images)
            pred_original = output_original.argmax(dim=1)

        # Apply PGD attack
        perturbed_images, _ = pgd_attack(model, images, labels, epsilon, alpha, num_steps)

        # Get perturbed predictions
        with torch.no_grad():
            output_perturbed = model(perturbed_images)
            pred_perturbed = output_perturbed.argmax(dim=1)

        # Count fooled (prediction changed)
        fooled_images += (pred_perturbed != pred_original).sum().item()
        # Count misclassified (wrong w.r.t. true label)
        misclassified += (pred_perturbed != labels).sum().item()
        total_images += images.size(0)

    fooling_rate = (fooled_images / total_images) * 100.0 if total_images > 0 else 0.0
    success_rate = (misclassified / total_images) * 100.0 if total_images > 0 else 0.0

    return fooling_rate, success_rate


def compute_clean_accuracy(model, data_loader):
    """
    Compute clean accuracy of a model on a dataset.

    Args:
        model: Pre-trained model
        data_loader: DataLoader for dataset

    Returns:
        accuracy: Classification accuracy percentage
    """
    device = next(model.parameters()).device
    correct = 0
    total = 0

    model.eval()
    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    accuracy = (correct / total) * 100.0 if total > 0 else 0.0
    return accuracy


def evaluate_transferability(primary_model, transfer_model, test_loader,
                             universal_perturbation, epsilon=10/255):
    """
    Evaluate transferability of attacks from primary model to transfer model.

    Args:
        primary_model: Model used to generate perturbations
        transfer_model: Model to test transferability on
        test_loader: Test set DataLoader
        universal_perturbation: UAP computed on primary model
        epsilon: Perturbation magnitude

    Returns:
        results: Dictionary with transferability metrics
    """
    device = next(primary_model.parameters()).device

    # Results storage
    results = {
        'uap': {'primary': 0, 'transfer': 0},
        'fgsm': {'primary': 0, 'transfer': 0},
        'pgd': {'primary': 0, 'transfer': 0}
    }

    total_images = 0
    uap_fooled_primary = 0
    uap_fooled_transfer = 0
    fgsm_fooled_primary = 0
    fgsm_fooled_transfer = 0
    pgd_fooled_primary = 0
    pgd_fooled_transfer = 0

    primary_model.eval()
    transfer_model.eval()

    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)
        batch_size = images.size(0)

        # Get original predictions from both models
        with torch.no_grad():
            primary_pred_orig = primary_model(images).argmax(dim=1)
            transfer_pred_orig = transfer_model(images).argmax(dim=1)

        # === UAP Evaluation ===
        with torch.no_grad():
            uap_images = images + universal_perturbation.to(device)
            primary_pred_uap = primary_model(uap_images).argmax(dim=1)
            transfer_pred_uap = transfer_model(uap_images).argmax(dim=1)

            uap_fooled_primary += (primary_pred_uap != primary_pred_orig).sum().item()
            uap_fooled_transfer += (transfer_pred_uap != transfer_pred_orig).sum().item()

        # === FGSM Evaluation ===
        # Generate FGSM perturbation on PRIMARY model
        fgsm_images, _ = fgsm_attack(primary_model, images, labels, epsilon)

        with torch.no_grad():
            primary_pred_fgsm = primary_model(fgsm_images).argmax(dim=1)
            transfer_pred_fgsm = transfer_model(fgsm_images).argmax(dim=1)

            fgsm_fooled_primary += (primary_pred_fgsm != primary_pred_orig).sum().item()
            fgsm_fooled_transfer += (transfer_pred_fgsm != transfer_pred_orig).sum().item()

        # === PGD Evaluation ===
        # Generate PGD perturbation on PRIMARY model
        pgd_images, _ = pgd_attack(primary_model, images, labels, epsilon, alpha=epsilon/4, num_steps=40)

        with torch.no_grad():
            primary_pred_pgd = primary_model(pgd_images).argmax(dim=1)
            transfer_pred_pgd = transfer_model(pgd_images).argmax(dim=1)

            pgd_fooled_primary += (primary_pred_pgd != primary_pred_orig).sum().item()
            pgd_fooled_transfer += (transfer_pred_pgd != transfer_pred_orig).sum().item()

        total_images += batch_size

    # Compute fooling rates
    results['uap']['primary'] = (uap_fooled_primary / total_images) * 100.0
    results['uap']['transfer'] = (uap_fooled_transfer / total_images) * 100.0
    results['fgsm']['primary'] = (fgsm_fooled_primary / total_images) * 100.0
    results['fgsm']['transfer'] = (fgsm_fooled_transfer / total_images) * 100.0
    results['pgd']['primary'] = (pgd_fooled_primary / total_images) * 100.0
    results['pgd']['transfer'] = (pgd_fooled_transfer / total_images) * 100.0

    # Compute transfer percentages
    for attack in ['uap', 'fgsm', 'pgd']:
        if results[attack]['primary'] > 0:
            results[attack]['transfer_pct'] = (results[attack]['transfer'] / results[attack]['primary']) * 100.0
        else:
            results[attack]['transfer_pct'] = 0.0

    return results


def compare_attacks(model, test_loader, universal_perturbation, epsilon=10/255):
    """
    Compare UAP, FGSM, and PGD attacks

    Args:
        model: Pre-trained model
        test_loader: Test set DataLoader
        universal_perturbation: Computed UAP
        epsilon: Perturbation magnitude for FGSM/PGD

    Returns:
        results: Dictionary with comparison metrics
    """
    print("\n" + "=" * 60)
    print("ATTACK COMPARISON: UAP vs FGSM vs PGD")
    print("=" * 60)

    # Evaluate UAP
    print("\nEvaluating UAP...")
    uap_fooling_rate = compute_fooling_rate(model, test_loader, universal_perturbation)

    # Evaluate FGSM
    print("Evaluating FGSM...")
    fgsm_fooling_rate, fgsm_success_rate = evaluate_fgsm_attack(model, test_loader, epsilon)

    # Evaluate PGD
    print("Evaluating PGD (40 iter)...")
    pgd_fooling_rate, pgd_success_rate = evaluate_pgd_attack(model, test_loader, epsilon, alpha=epsilon/4, num_steps=40)

    # Print comparison table
    print("\n" + "-" * 60)
    print(f"{'Attack':<15} {'Type':<15} {'Fooling Rate'}")
    print("-" * 60)
    print(f"{'UAP':<15} {'Universal':<15} {uap_fooling_rate:>6.2f}%")
    print(f"{'FGSM':<15} {'Per-image':<15} {fgsm_fooling_rate:>6.2f}%")
    print(f"{'PGD (40 iter)':<15} {'Per-image':<15} {pgd_fooling_rate:>6.2f}%")
    print("-" * 60)

    results = {
        'uap_fooling_rate': uap_fooling_rate,
        'fgsm_fooling_rate': fgsm_fooling_rate,
        'fgsm_success_rate': fgsm_success_rate,
        'pgd_fooling_rate': pgd_fooling_rate,
        'pgd_success_rate': pgd_success_rate,
        'epsilon': epsilon
    }

    return results


def print_final_results(primary_accuracy, transfer_accuracy, primary_results, transfer_results, epsilon):
    """
    Print final results in a formatted table matching the expected output format.

    Args:
        primary_accuracy: Clean accuracy of primary model
        transfer_accuracy: Clean accuracy of transfer model
        primary_results: Fooling rates on primary model
        transfer_results: Transferability results
        epsilon: Perturbation magnitude used
    """
    print("\n")
    print("=" * 70)
    print("                         FINAL RESULTS")
    print("=" * 70)

    # Model Accuracies
    print("\n" + "-" * 70)
    print("Model Accuracies")
    print("-" * 70)
    print(f"{'Model':<35} {'Clean Accuracy'}")
    print("-" * 70)
    print(f"{'VGG-16-BN (Primary)':<35} {primary_accuracy:.2f}%")
    print(f"{'ResNet-56 (Transfer)':<35} {transfer_accuracy:.2f}%")

    # Fooling Rates on Primary Model
    print("\n" + "-" * 70)
    eps_display = f"ε = {int(epsilon*255)}/255, L∞"
    print(f"Fooling Rates on VGG-16-BN ({eps_display})")
    print("-" * 70)
    print(f"{'Attack':<15} {'Type':<15} {'Fooling Rate'}")
    print("-" * 70)
    print(f"{'UAP':<15} {'Universal':<15} {transfer_results['uap']['primary']:.2f}%")
    print(f"{'FGSM':<15} {'Per-image':<15} {transfer_results['fgsm']['primary']:.2f}%")
    print(f"{'PGD (40 iter)':<15} {'Per-image':<15} {transfer_results['pgd']['primary']:.2f}%")

    # Transferability
    print("\n" + "-" * 70)
    print("Transferability (VGG-16-BN → ResNet-56)")
    print("-" * 70)
    print(f"{'Attack':<12} {'VGG-16-BN':<15} {'ResNet-56':<15} {'Transfer %'}")
    print("-" * 70)
    print(f"{'UAP':<12} {transfer_results['uap']['primary']:<15.2f}% {transfer_results['uap']['transfer']:<15.2f}% {transfer_results['uap']['transfer_pct']:.1f}%")
    print(f"{'FGSM':<12} {transfer_results['fgsm']['primary']:<15.2f}% {transfer_results['fgsm']['transfer']:<15.2f}% {transfer_results['fgsm']['transfer_pct']:.1f}%")
    print(f"{'PGD':<12} {transfer_results['pgd']['primary']:<15.2f}% {transfer_results['pgd']['transfer']:<15.2f}% {transfer_results['pgd']['transfer_pct']:.1f}%")
    print("-" * 70)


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
    
    num_samples = min(num_samples, original_images.size(0))
    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4*num_samples))

    for i in range(num_samples):
        # Images are already in [0, 1] range (no normalization in transforms)
        orig_img = torch.clamp(original_images[i], 0, 1)
        pert_img = torch.clamp(perturbed_images[i], 0, 1)
        diff = pert_img - orig_img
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
    print("=" * 70)
    print("Universal Adversarial Perturbations (UAP) Implementation")
    print("=" * 70)

    # Configuration
    EPSILON = 10 / 255  # ε = 10/255 as shown in output
    SUBSET_SIZE = 1000  # Use 500-1000 images as per assignment
    MAX_ITERATIONS = 10

    # Create results directory
    os.makedirs(results_dir, exist_ok=True)

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Data directory: {data_dir}")
    print(f"Model directory: {model_dir}")
    print(f"Results directory: {results_dir}")
    print(f"Epsilon: {EPSILON:.6f} ({int(EPSILON*255)}/255)")

    # Step 1: Load dataset
    print("\n[Step 1] Loading CIFAR-100 dataset...")
    train_loader, test_loader = load_cifar100_dataset(data_dir=data_dir)
    print(f"Train set size: {len(train_loader.dataset)}")
    print(f"Test set size: {len(test_loader.dataset)}")

    # Step 2: Load pre-trained models (Primary: VGG-16-BN, Transfer: ResNet-56)
    print("\n[Step 2] Loading pre-trained models...")

    # Load VGG-16-BN as primary model
    print("  Loading VGG-16-BN (Primary model)...")
    primary_model = load_pretrained_model(
        model_name='vgg16_bn',
        num_classes=100,
        pretrained_path=None,
        download_pretrained=True,
        model_dir=model_dir
    )
    print("  VGG-16-BN loaded successfully!")

    # Load ResNet-56 as transfer model
    print("  Loading ResNet-56 (Transfer model)...")
    transfer_model = load_pretrained_model(
        model_name='resnet56',
        num_classes=100,
        pretrained_path=None,
        download_pretrained=True,
        model_dir=model_dir
    )
    print("  ResNet-56 loaded successfully!")

    # Step 3: Compute clean accuracies
    print("\n[Step 3] Computing clean accuracies...")
    primary_accuracy = compute_clean_accuracy(primary_model, test_loader)
    transfer_accuracy = compute_clean_accuracy(transfer_model, test_loader)
    print(f"  VGG-16-BN (Primary) accuracy: {primary_accuracy:.2f}%")
    print(f"  ResNet-56 (Transfer) accuracy: {transfer_accuracy:.2f}%")

    # Step 4: Create training subset
    print("\n[Step 4] Creating training subset...")
    subset_loader = get_training_subset(train_loader.dataset, subset_size=SUBSET_SIZE)
    print(f"Subset size: {SUBSET_SIZE}")

    # Step 5: Compute Universal Perturbation on Primary Model (VGG-16-BN)
    print("\n[Step 5] Computing Universal Adversarial Perturbation on VGG-16-BN...")
    universal_perturbation, fooling_rate_history = compute_uap(
        model=primary_model,
        subset_loader=subset_loader,
        norm_type='Linf',
        xi=EPSILON,
        max_iterations=MAX_ITERATIONS
    )

    # Step 6: Evaluate on test set
    print("\n[Step 6] Evaluating UAP on test set...")
    test_fooling_rate, detailed_results = evaluate_on_test_set(
        primary_model, test_loader, universal_perturbation
    )
    print(f"\nTest Set Results (VGG-16-BN):")
    print(f"  Fooling Rate: {test_fooling_rate:.2f}%")
    print(f"  Original Accuracy: {detailed_results['original_accuracy']:.2f}%")
    print(f"  Perturbed Accuracy: {detailed_results['perturbed_accuracy']:.2f}%")

    # Step 7: Compare UAP with FGSM and PGD attacks
    print("\n[Step 7] Comparing UAP with FGSM and PGD attacks...")
    comparison_results = compare_attacks(
        primary_model, test_loader, universal_perturbation, epsilon=EPSILON
    )

    # Step 8: Evaluate Transferability (VGG-16-BN → ResNet-56)
    print("\n[Step 8] Evaluating Transferability (VGG-16-BN → ResNet-56)...")
    transfer_results = evaluate_transferability(
        primary_model, transfer_model, test_loader,
        universal_perturbation, epsilon=EPSILON
    )

    # Step 9: Print Final Results in Required Format
    print_final_results(
        primary_accuracy, transfer_accuracy,
        comparison_results, transfer_results, EPSILON
    )

    # Step 10: Visualize perturbation
    print("\n[Step 10] Visualizing perturbation...")
    perturbation_viz_path = os.path.join(results_dir, 'uap_perturbation.png')
    visualize_perturbation(universal_perturbation, perturbation_viz_path)

    # Step 11: Save results
    print("\n[Step 11] Saving results...")
    perturbation_path = os.path.join(results_dir, 'universal_perturbation.pt')
    torch.save(universal_perturbation, perturbation_path)
    print(f"Saved universal perturbation to '{perturbation_path}'")

    # Save results dictionary
    results = {
        'config': {
            'epsilon': EPSILON,
            'epsilon_display': f'{int(EPSILON*255)}/255',
            'subset_size': SUBSET_SIZE,
            'max_iterations': MAX_ITERATIONS,
            'primary_model': 'VGG-16-BN',
            'transfer_model': 'ResNet-56'
        },
        'model_accuracies': {
            'vgg16_bn_primary': float(primary_accuracy),
            'resnet56_transfer': float(transfer_accuracy)
        },
        'fooling_rates': {
            'uap': float(transfer_results['uap']['primary']),
            'fgsm': float(transfer_results['fgsm']['primary']),
            'pgd': float(transfer_results['pgd']['primary'])
        },
        'transferability': {
            'uap': {
                'vgg16_bn': float(transfer_results['uap']['primary']),
                'resnet56': float(transfer_results['uap']['transfer']),
                'transfer_pct': float(transfer_results['uap']['transfer_pct'])
            },
            'fgsm': {
                'vgg16_bn': float(transfer_results['fgsm']['primary']),
                'resnet56': float(transfer_results['fgsm']['transfer']),
                'transfer_pct': float(transfer_results['fgsm']['transfer_pct'])
            },
            'pgd': {
                'vgg16_bn': float(transfer_results['pgd']['primary']),
                'resnet56': float(transfer_results['pgd']['transfer']),
                'transfer_pct': float(transfer_results['pgd']['transfer_pct'])
            }
        },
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
    DATA_DIR = '/scratch/akr/data'           # Directory for CIFAR-100 dataset
    MODEL_DIR = '/scratch/akr/checkpoints'   # Directory for model checkpoints
    RESULTS_DIR = '/scratch/akr/results'     # Directory for saving results and visualizations
    
    # Example: Use custom directories
    # DATA_DIR = '/path/to/your/data'
    # MODEL_DIR = '/path/to/your/models'
    # RESULTS_DIR = '/path/to/your/results'
    
    main(
        data_dir=DATA_DIR,
        model_dir=MODEL_DIR,
        results_dir=RESULTS_DIR
    )
