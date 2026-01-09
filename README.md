# Crop Disease Detection and Solution System

A comprehensive AI/ML project for detecting crop diseases from plant images and providing treatment recommendations. This project uses deep learning models (ResNet or EfficientNet) trained on the PlantVillage dataset to identify various crop diseases and suggest appropriate solutions.

## 🌾 Features

- **Disease Detection**: Automatically identify crop diseases from plant leaf images
- **Multiple Model Support**: Choose between ResNet (18, 34, 50, 101) or EfficientNet (B0-B4) architectures
- **Solution Recommendations**: Get detailed treatment and prevention strategies for detected diseases
- **High Accuracy**: State-of-the-art deep learning models with transfer learning
- **Easy to Use**: Simple command-line interface for predictions
- **Comprehensive Dataset**: Trained on PlantVillage dataset with 38+ disease classes

## 📋 Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA-capable GPU (recommended for training)

## 🚀 Installation

1. Clone or download this repository

2. Install required packages:
```bash
pip install -r requirements.txt
```

## 📁 Project Structure

```
.
├── data_preprocessing.py    # Data loading and preprocessing
├── train.py                 # Model training script
├── predict.py               # Disease prediction script
├── disease_solutions.py      # Solution recommendations system
├── inference_app.py         # Complete inference application
├── requirements.txt         # Python dependencies
├── README.md               # This file
├── checkpoints/            # Saved models (created after training)
├── data/                   # Dataset directory (you need to add PlantVillage dataset here)
└── disease_solutions.json  # Solutions database (auto-generated)
```

## 📊 Dataset Setup

### Download PlantVillage Dataset

The PlantVillage dataset is available on Kaggle. You have two options:

#### Option 1: Download from Kaggle (Recommended)
1. Go to [Kaggle PlantVillage Dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)
2. Download the dataset
3. Extract it to `data/plantvillage/` directory

#### Option 2: Using Kaggle API
```bash
# Install Kaggle API
pip install kaggle

# Download dataset (you'll need to set up Kaggle API credentials)
kaggle datasets download -d abdallahalidev/plantvillage-dataset
unzip plantvillage-dataset.zip -d data/plantvillage/
```

### Dataset Structure

The dataset should be organized as:
```
data/plantvillage/
├── Apple___Apple_scab/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── Apple___Black_rot/
│   ├── image1.jpg
│   └── ...
└── ...
```

## 🎯 Usage

### 1. Training the Model

Train a model on the PlantVillage dataset:

```bash
# Using EfficientNet-B3 (default)
python train.py --data_dir data/plantvillage --model efficientnet-b3 --epochs 50 --batch_size 32

# Using ResNet50
python train.py --data_dir data/plantvillage --model resnet50 --epochs 50 --batch_size 32

# Custom parameters
python train.py \
    --data_dir data/plantvillage \
    --model efficientnet-b4 \
    --epochs 100 \
    --batch_size 16 \
    --lr 0.0001 \
    --image_size 256 \
    --save_dir checkpoints
```

**Available Models:**
- EfficientNet: `efficientnet-b0`, `efficientnet-b1`, `efficientnet-b2`, `efficientnet-b3`, `efficientnet-b4`
- ResNet: `resnet18`, `resnet34`, `resnet50`, `resnet101`

### 2. Making Predictions

#### Simple Prediction
```bash
python predict.py --image path/to/plant_image.jpg
```

#### Complete Inference (with solutions)
```bash
python inference_app.py --image path/to/plant_image.jpg
```

#### Custom checkpoint and mappings
```bash
python inference_app.py \
    --image path/to/plant_image.jpg \
    --checkpoint checkpoints/best_model.pth \
    --mappings checkpoints/class_mappings.json \
    --top_k 5
```

### 3. Using the Solution Provider

Get disease solutions programmatically:

```python
from disease_solutions import DiseaseSolutionProvider

provider = DiseaseSolutionProvider()
solution = provider.get_solution("Tomato___Late_blight")
provider.print_solution("Tomato___Late_blight")
```

## 📈 Model Performance

The models achieve high accuracy on the PlantVillage dataset:
- **EfficientNet-B3**: Typically achieves 95%+ validation accuracy
- **ResNet50**: Typically achieves 90%+ validation accuracy

Training includes:
- Data augmentation (rotation, flipping, color jittering)
- Learning rate scheduling
- Early stopping
- Model checkpointing

## 🔧 Configuration

### Training Parameters

- `--data_dir`: Path to PlantVillage dataset
- `--model`: Model architecture (efficientnet-b3, resnet50, etc.)
- `--epochs`: Number of training epochs (default: 50)
- `--batch_size`: Batch size (default: 32)
- `--lr`: Learning rate (default: 0.001)
- `--image_size`: Input image size (default: 224)
- `--save_dir`: Directory to save checkpoints (default: checkpoints)

### Inference Parameters

- `--image`: Path to input image
- `--checkpoint`: Path to model checkpoint
- `--mappings`: Path to class mappings JSON
- `--solutions`: Path to solutions database
- `--top_k`: Number of top predictions to show

## 🛠️ Customization

### Adding New Disease Solutions

Edit `disease_solutions.json` or use the `DiseaseSolutionProvider` class to add solutions for new diseases:

```python
from disease_solutions import DiseaseSolutionProvider

provider = DiseaseSolutionProvider()
# Solutions are automatically saved to disease_solutions.json
```

### Modifying Data Preprocessing

Edit `data_preprocessing.py` to customize:
- Image augmentation strategies
- Image size
- Data splitting ratios
- Normalization parameters

## 📝 Supported Diseases

The system supports detection and solutions for diseases in:
- **Apple**: Scab, Black rot, Cedar apple rust, and more
- **Corn (Maize)**: Common rust, Northern leaf blight, and more
- **Grape**: Black rot, Esca, Leaf blight, and more
- **Potato**: Early blight, Late blight, and more
- **Tomato**: Bacterial spot, Early blight, Late blight, Leaf mold, Septoria leaf spot, Spider mites, Target spot, Yellow leaf curl virus, and healthy
- And many more crops and diseases from the PlantVillage dataset

## 🐛 Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce batch size: `--batch_size 16` or `--batch_size 8`
   - Use a smaller model: `efficientnet-b0` or `resnet18`

2. **Dataset Not Found**
   - Ensure PlantVillage dataset is downloaded and extracted to `data/plantvillage/`
   - Check directory structure matches expected format

3. **Model Checkpoint Not Found**
   - Train the model first using `train.py`
   - Check the `--save_dir` parameter matches your checkpoint location

## 📚 References

- **PlantVillage Dataset**: [Kaggle Dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)
- **EfficientNet**: [Paper](https://arxiv.org/abs/1905.11946)
- **ResNet**: [Paper](https://arxiv.org/abs/1512.03385)

## 🤝 Contributing

Feel free to contribute by:
- Adding more disease solutions
- Improving model architectures
- Enhancing data augmentation
- Adding new features

## 📄 License

This project is open source and available for educational and research purposes.

## 🙏 Acknowledgments

- PlantVillage team for the comprehensive dataset
- PyTorch community for excellent deep learning tools
- EfficientNet and ResNet authors for the model architectures

## 📧 Contact

For questions or issues, please open an issue on the repository.

---

**Note**: This is a research/educational project. For actual agricultural decisions, always consult with agricultural experts and extension services.

