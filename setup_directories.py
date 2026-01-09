"""
Setup script to create necessary directories for the project
"""

import os

def setup_directories():
    """Create necessary directories"""
    directories = [
        "data/plantvillage",
        "checkpoints",
        "results",
        "outputs"
    ]
    
    print("Setting up project directories...")
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✓ Created: {directory}")
    
    print("\n✅ Directory setup complete!")
    print("\nNext steps:")
    print("1. Download PlantVillage dataset from Kaggle")
    print("2. Extract it to data/plantvillage/")
    print("3. Run: python train.py --data_dir data/plantvillage")

if __name__ == "__main__":
    setup_directories()

