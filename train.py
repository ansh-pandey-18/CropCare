"""
Training Script for Crop Disease Detection Model
Supports both ResNet and EfficientNet architectures
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
import torchvision.models as models
from efficientnet_pytorch import EfficientNet
import os
import json
from tqdm import tqdm
import matplotlib.pyplot as plt
from data_preprocessing import create_data_loaders
import argparse

class CropDiseaseModel(nn.Module):
    """Model wrapper for crop disease detection"""
    
    def __init__(self, model_name='efficientnet', num_classes=38, pretrained=True):
        super(CropDiseaseModel, self).__init__()
        self.model_name = model_name
        
        if model_name.startswith('efficientnet'):
            # EfficientNet model
            if model_name == 'efficientnet':
                model_name = 'efficientnet-b3'  # Default to B3
            
            self.model = EfficientNet.from_pretrained(model_name) if pretrained else EfficientNet.from_name(model_name)
            num_features = self.model._fc.in_features
            self.model._fc = nn.Linear(num_features, num_classes)
        elif model_name.startswith('resnet'):
            # ResNet model
            if model_name == 'resnet':
                model_name = 'resnet50'  # Default to ResNet50
            
            if pretrained:
                self.model = models.__dict__[model_name](pretrained=True)
            else:
                self.model = models.__dict__[model_name](pretrained=False)
            
            num_features = self.model.fc.in_features
            self.model.fc = nn.Linear(num_features, num_classes)
        else:
            raise ValueError(f"Unsupported model: {model_name}")
    
    def forward(self, x):
        return self.model(x)

def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc='Training')
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100*correct/total:.2f}%'})
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    return epoch_loss, epoch_acc

def validate(model, val_loader, criterion, device):
    """Validate the model"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc='Validating')
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100*correct/total:.2f}%'})
    
    epoch_loss = running_loss / len(val_loader)
    epoch_acc = 100 * correct / total
    return epoch_loss, epoch_acc

def train_model(data_dir, model_name='efficientnet-b3', num_epochs=50, batch_size=32, 
                learning_rate=0.001, image_size=224, save_dir='checkpoints'):
    """Main training function"""
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create data loaders
    print("Loading data...")
    train_loader, val_loader, test_loader, class_to_idx, idx_to_class, class_names = create_data_loaders(
        data_dir, batch_size=batch_size, image_size=image_size
    )
    
    num_classes = len(class_names)
    print(f"Number of classes: {num_classes}")
    
    # Save class mappings
    with open(os.path.join(save_dir, 'class_mappings.json'), 'w') as f:
        json.dump({
            'class_to_idx': class_to_idx,
            'idx_to_class': {str(k): v for k, v in idx_to_class.items()},
            'class_names': class_names
        }, f, indent=2)
    
    # Create model
    print(f"Creating {model_name} model...")
    model = CropDiseaseModel(model_name=model_name, num_classes=num_classes, pretrained=True)
    model = model.to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)
    
    # Training history
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }
    
    best_val_acc = 0.0
    patience_counter = 0
    max_patience = 10
    
    print("\nStarting training...")
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-" * 50)
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # Update learning rate
        scheduler.step(val_loss)
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'model_name': model_name,
                'num_classes': num_classes
            }, os.path.join(save_dir, 'best_model.pth'))
            print(f"Saved best model with validation accuracy: {best_val_acc:.2f}%")
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= max_patience:
            print(f"Early stopping at epoch {epoch+1}")
            break
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
    
    # Save final model
    torch.save({
        'epoch': num_epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_acc': val_acc,
        'model_name': model_name,
        'num_classes': num_classes
    }, os.path.join(save_dir, 'final_model.pth'))
    
    # Plot training history
    plot_training_history(history, save_dir)
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_loss, test_acc = validate(model, test_loader, criterion, device)
    print(f"Test Accuracy: {test_acc:.2f}%")
    
    return model, history

def plot_training_history(history, save_dir):
    """Plot training history"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss plot
    ax1.plot(history['train_loss'], label='Train Loss')
    ax1.plot(history['val_loss'], label='Val Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Accuracy plot
    ax2.plot(history['train_acc'], label='Train Acc')
    ax2.plot(history['val_acc'], label='Val Acc')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_history.png'))
    print(f"Training history saved to {save_dir}/training_history.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Crop Disease Detection Model')
    parser.add_argument('--data_dir', type=str, default='data/plantvillage', 
                       help='Path to PlantVillage dataset')
    parser.add_argument('--model', type=str, default='efficientnet-b3',
                       choices=['efficientnet-b0', 'efficientnet-b1', 'efficientnet-b2', 
                               'efficientnet-b3', 'efficientnet-b4', 'resnet18', 
                               'resnet34', 'resnet50', 'resnet101'],
                       help='Model architecture')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--image_size', type=int, default=224, help='Image size')
    parser.add_argument('--save_dir', type=str, default='checkpoints', 
                       help='Directory to save checkpoints')
    
    args = parser.parse_args()
    
    train_model(
        data_dir=args.data_dir,
        model_name=args.model,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        image_size=args.image_size,
        save_dir=args.save_dir
    )

