"""
Data Preprocessing Script for PlantVillage Dataset
Handles data loading, augmentation, and preparation for training
"""

import os
import shutil
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
import pandas as pd
from tqdm import tqdm

class PlantDiseaseDataset(Dataset):
    """Custom Dataset for Plant Disease Images"""
    
    def __init__(self, image_paths, labels, class_to_idx, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.class_to_idx = class_to_idx
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

def get_data_transforms(image_size=224):
    """Get data augmentation transforms"""
    
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomRotation(15),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform

def load_plantvillage_data(data_dir):
    """
    Load PlantVillage dataset from directory structure
    Expected structure: data_dir/class_name/image.jpg
    """
    image_paths = []
    labels = []
    class_names = []
    
    # Get all class directories
    for class_name in sorted(os.listdir(data_dir)):
        class_path = os.path.join(data_dir, class_name)
        if os.path.isdir(class_path):
            class_names.append(class_name)
            
            # Get all images in this class
            for img_name in os.listdir(class_path):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(class_path, img_name)
                    image_paths.append(img_path)
                    labels.append(class_name)
    
    # Create class to index mapping
    unique_classes = sorted(list(set(labels)))
    class_to_idx = {cls: idx for idx, cls in enumerate(unique_classes)}
    idx_to_class = {idx: cls for cls, idx in class_to_idx.items()}
    
    # Convert labels to indices
    label_indices = [class_to_idx[label] for label in labels]
    
    print(f"Found {len(unique_classes)} classes")
    print(f"Total images: {len(image_paths)}")
    
    return image_paths, label_indices, class_to_idx, idx_to_class, unique_classes

def create_data_loaders(data_dir, batch_size=32, image_size=224, val_split=0.2, test_split=0.1):
    """
    Create train, validation, and test data loaders
    """
    # Load data
    image_paths, labels, class_to_idx, idx_to_class, class_names = load_plantvillage_data(data_dir)
    
    # Split data: train -> val+test, then val -> test
    X_temp, X_test, y_temp, y_test = train_test_split(
        image_paths, labels, test_size=test_split, random_state=42, stratify=labels
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_split/(1-test_split), random_state=42, stratify=y_temp
    )
    
    # Get transforms
    train_transform, val_transform = get_data_transforms(image_size)
    
    # Create datasets
    train_dataset = PlantDiseaseDataset(X_train, y_train, class_to_idx, train_transform)
    val_dataset = PlantDiseaseDataset(X_val, y_val, class_to_idx, val_transform)
    test_dataset = PlantDiseaseDataset(X_test, y_test, class_to_idx, val_transform)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    
    print(f"\nData splits:")
    print(f"Train: {len(X_train)} images")
    print(f"Validation: {len(X_val)} images")
    print(f"Test: {len(X_test)} images")
    
    return train_loader, val_loader, test_loader, class_to_idx, idx_to_class, class_names

if __name__ == "__main__":
    # Example usage
    data_dir = "data/plantvillage"
    train_loader, val_loader, test_loader, class_to_idx, idx_to_class, class_names = create_data_loaders(
        data_dir, batch_size=32, image_size=224
    )
    
    print(f"\nClass names: {class_names[:10]}...")  # Print first 10 classes

