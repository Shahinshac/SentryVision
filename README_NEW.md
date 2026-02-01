# SentryVision - Real-Time Weapon Detection System

Advanced AI-powered weapon detection system using YOLOv8 and Flask for real-time security monitoring.

## 🎯 Features

- **Multi-Weapon Detection**: Detects guns, pistols, rifles, handguns, knives, swords, grenades
- **Real-time Processing**: Live camera feed analysis with GPU acceleration
- **YOLOv8 Models**: Trained on 10,000+ annotated weapon images
- **Web Dashboard**: Modern Flask-based interface for monitoring
- **Email Alerts**: Automatic notifications for detected threats
- **MQTT Integration**: IoT device communication
- **Multi-Camera Support**: Monitor multiple camera streams simultaneously
- **Snapshot Capture**: Automatic saving of threat detections

## 📊 Dataset Information

- **Images**: 10,000+ professionally annotated images
- **Classes**: 8 weapon categories
  - Firearms: gun, pistol, rifle, handgun
  - Bladed: knife, sword
  - Explosives: grenade
  - Generic: weapon
- **Split**: Train (70%) / Valid (20%) / Test (10%)
- **Augmentation**: Rotation, brightness, contrast, flip, crop, blur

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended) or CPU
- Webcam or IP camera

### Automated Setup (Recommended)

```powershell
# 1. Clone or navigate to the project directory
cd SentryVision

# 2. Run automated setup and training
python setup_and_train.py
```

This will:
1. Install all dependencies
2. Download the weapon detection dataset
3. Train YOLOv8m model (50 epochs with GPU)
4. Evaluate model performance
5. Configure the system

### Manual Setup

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download dataset
python download_dataset.py

# 3. Train model (YOLOv8m recommended)
python train_weapon_detector.py --model yolov8m --epochs 50

# 4. Evaluate model
python evaluate_model.py --compare

# 5. Update config.py with best model path
# Edit config.py -> MODEL_PATH = "./models/trained/yolov8m_best.pt"

# 6. Run application
python main.py
```

## 🔧 Training Options

### Train Specific Model

```powershell
# YOLOv8 Nano (fastest, edge devices)
python train_weapon_detector.py --model yolov8n --epochs 50

# YOLOv8 Small (balanced)
python train_weapon_detector.py --model yolov8s --epochs 50

# YOLOv8 Medium (best accuracy - recommended)
python train_weapon_detector.py --model yolov8m --epochs 50
```

### Train All Models

```powershell
python train_weapon_detector.py --model all --epochs 50
```

### Custom Epochs

```powershell
# Train for 80 epochs
python train_weapon_detector.py --model yolov8m --epochs 80

# Train for 100 epochs
python train_weapon_detector.py --model yolov8m --epochs 100
```

## 📈 Model Comparison

| Model | Parameters | Speed | mAP@0.5 | Use Case |
|-------|-----------|-------|---------|----------|
| YOLOv8n | 3.2M | ~45 FPS | ~0.85 | Edge devices, mobile |
| YOLOv8s | 11.2M | ~30 FPS | ~0.90 | Balanced performance |
| YOLOv8m | 25.9M | ~20 FPS | ~0.93 | Production, best accuracy |

## 🧪 Model Evaluation

```powershell
# Compare all trained models
python evaluate_model.py --compare

# Evaluate specific model
python evaluate_model.py --model ./models/trained/yolov8m_best.pt

# Test on image
python evaluate_model.py --image path/to/test/image.jpg

# Check inference speed
python evaluate_model.py --speed
```

## ⚙️ Configuration

Edit `config.py` to customize:

```python
# Model Configuration
MODEL_PATH = "./models/trained/yolov8m_best.pt"
CONFIDENCE_THRESHOLD = 0.5  # Adjust 0.4-0.6 based on your needs

# Weapon Classes
PRIMARY_THREAT_CLASSES = [
    "gun", "pistol", "rifle", "handgun",
    "knife", "sword", "grenade", "weapon"
]

# Camera Sources
CAMERA_SOURCES = [0]  # 0 for webcam, or RTSP URL

# Email Alerts
MAIL_ENABLED = True
MAIL_SERVER = 'smtp.gmail.com'
MAIL_PORT = 587
MAIL_USERNAME = 'your-email@gmail.com'
MAIL_PASSWORD = 'your-app-password'
```

## 🎥 Running the Application

```powershell
# Start the Flask application
python main.py
```

Access the dashboard at: `http://localhost:5000`

Default credentials (register first):
- Create account at `/register`
- Login at `/login`

## 📁 Project Structure

```
SentryVision/
├── main.py                      # Flask application
├── camera_processor.py          # Video processing & detection
├── config.py                    # Configuration settings
├── models.py                    # Database models
├── forms.py                     # Web forms
├── download_dataset.py          # Dataset downloader
├── train_weapon_detector.py     # Training script
├── evaluate_model.py            # Evaluation script
├── setup_and_train.py          # Automated setup
├── requirements.txt            # Python dependencies
├── datasets/
│   └── weapons/                # Training dataset
│       ├── train/
│       ├── valid/
│       ├── test/
│       └── data.yaml
├── models/
│   └── trained/                # Trained model weights
├── runs/                       # Training logs & results
├── static/
│   └── snapshots/             # Captured threat images
└── templates/                 # HTML templates
    ├── index.html
    ├── login.html
    └── register.html
```

## 🔬 Hyperparameter Tuning

The training script includes optimized hyperparameters:

- **Learning Rate**: Cosine annealing with warmup
- **Optimizer**: AdamW with weight decay
- **Augmentation**: Mosaic, flip, HSV, translation
- **Loss Functions**: Box, class, and DFL losses optimized
- **Early Stopping**: Patience of 50 epochs

Modify in `train_weapon_detector.py` -> `create_optimized_hyperparameters()`

## 🐛 Troubleshooting

### GPU Not Detected

```powershell
# Check CUDA installation
python -c "import torch; print(torch.cuda.is_available())"

# Install CUDA-enabled PyTorch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Dataset Download Issues

1. Get free Roboflow API key: https://app.roboflow.com/
2. Edit `download_dataset.py` and add your API key
3. Or manually download from Roboflow Universe

### Low Detection Accuracy

- Increase training epochs (80-100)
- Adjust `CONFIDENCE_THRESHOLD` in config.py
- Use YOLOv8m or YOLOv8l for better accuracy
- Ensure dataset quality and diversity

### Memory Issues During Training

- Reduce batch size in `train_weapon_detector.py`
- Use smaller model (YOLOv8n or YOLOv8s)
- Enable image caching: `cache=True`

## 📊 Performance Metrics

After training, view metrics:
- **Training plots**: `./runs/detect/train*/`
- **Confusion matrix**: `./runs/detect/train*/confusion_matrix.png`
- **Evaluation results**: `./evaluation_results/model_comparison.json`
- **TensorBoard**: `tensorboard --logdir runs`

## 🔐 Security Best Practices

1. Change `SECRET_KEY` in config.py
2. Use environment variables for sensitive data
3. Enable HTTPS for production
4. Use strong passwords for user accounts
5. Regularly update dependencies

## 📝 License

This project is for educational and security purposes only.

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📧 Support

For issues or questions, please create an issue in the repository.

---

**Built with ❤️ using YOLOv8, Flask, and OpenCV**
