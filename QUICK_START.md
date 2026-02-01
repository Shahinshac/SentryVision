# SentryVision - Quick Reference Guide

## 🚀 Complete Setup & Training Commands

### Step 1: Install Dependencies
```powershell
pip install -r requirements.txt
```

### Step 2: Download Dataset
```powershell
python download_dataset.py
```

**Note**: For full dataset access, get a free API key at https://app.roboflow.com/

### Step 3: Train Models

**Train YOLOv8m (Recommended for best accuracy)**
```powershell
python train_weapon_detector.py --model yolov8m --epochs 50 --device 0
```

**Train with 80 epochs for better performance**
```powershell
python train_weapon_detector.py --model yolov8m --epochs 80 --device 0
```

**Train all models (YOLOv8n, YOLOv8s, YOLOv8m)**
```powershell
python train_weapon_detector.py --model all --epochs 50 --device 0
```

**CPU Training (if no GPU)**
```powershell
python train_weapon_detector.py --model yolov8m --epochs 50 --device cpu
```

### Step 4: Evaluate Models

**Compare all trained models**
```powershell
python evaluate_model.py --compare
```

**Test specific model**
```powershell
python evaluate_model.py --model ./models/trained/yolov8m_best.pt
```

**Test on image**
```powershell
python evaluate_model.py --image path/to/test.jpg --conf 0.5
```

**Check inference speed**
```powershell
python evaluate_model.py --speed
```

### Step 5: Update Configuration

Edit `config.py`:
```python
MODEL_PATH = "./models/trained/yolov8m_best.pt"
CONFIDENCE_THRESHOLD = 0.5
```

### Step 6: Run Application
```powershell
python main.py
```

Access: http://localhost:5000

---

## 📊 Dataset Classes

The weapon detection dataset includes 8 classes:
1. **gun** - General firearms
2. **pistol** - Handguns/pistols
3. **rifle** - Long guns/rifles
4. **handgun** - Another term for pistols
5. **knife** - Bladed weapons
6. **sword** - Long bladed weapons
7. **grenade** - Explosive devices
8. **weapon** - Generic weapon class

---

## 🎯 Model Selection Guide

| Use Case | Recommended Model | Epochs | Expected mAP |
|----------|------------------|--------|--------------|
| Production (best accuracy) | YOLOv8m | 50-80 | ~0.90-0.93 |
| Balanced performance | YOLOv8s | 50 | ~0.85-0.90 |
| Edge devices/mobile | YOLOv8n | 50 | ~0.80-0.85 |
| High accuracy (long training) | YOLOv8m | 100 | ~0.93-0.95 |

---

## ⚙️ Hyperparameter Tuning Tips

### Confidence Threshold
- **0.3-0.4**: More detections, more false positives
- **0.5**: Balanced (default)
- **0.6-0.7**: Fewer detections, higher precision

### Training Epochs
- **50**: Good baseline
- **80**: Better convergence
- **100+**: Maximum accuracy (diminishing returns)

### Batch Size (adjust if memory issues)
```python
# In train_weapon_detector.py
'yolov8m': {
    'batch_size': 8,  # Reduce to 4 if GPU memory errors
}
```

---

## 🐛 Common Issues & Solutions

### Issue: GPU not detected
```powershell
# Check PyTorch CUDA
python -c "import torch; print(torch.cuda.is_available())"

# Reinstall PyTorch with CUDA
pip uninstall torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Issue: Out of memory during training
**Solution 1**: Reduce batch size
```python
# Edit train_weapon_detector.py line ~30
'batch_size': 4,  # Reduce from 8
```

**Solution 2**: Use smaller model
```powershell
python train_weapon_detector.py --model yolov8s --epochs 50
```

### Issue: Dataset not downloading
**Solution**: Manual download
1. Visit: https://universe.roboflow.com/
2. Search: "weapon detection"
3. Download as YOLOv8 format
4. Extract to `./datasets/weapons/`

### Issue: Low detection accuracy
**Solution 1**: Train longer
```powershell
python train_weapon_detector.py --model yolov8m --epochs 80
```

**Solution 2**: Lower confidence threshold
```python
# In config.py
CONFIDENCE_THRESHOLD = 0.4
```

---

## 📈 Training Progress Monitoring

### View training in real-time with TensorBoard
```powershell
tensorboard --logdir runs
```
Then open: http://localhost:6006

### Check training results
- **Plots**: `./runs/detect/train*/`
- **Best weights**: `./runs/detect/train*/weights/best.pt`
- **Metrics**: `./runs/detect/train*/results.csv`

---

## 🔍 Testing Your Trained Model

### Test on webcam
```python
from ultralytics import YOLO
model = YOLO('./models/trained/yolov8m_best.pt')
model.predict(source=0, show=True)
```

### Test on video file
```python
model.predict(source='path/to/video.mp4', save=True)
```

### Test on images
```powershell
python evaluate_model.py --image test_image.jpg
```

---

## 🎥 Camera Configuration

### Using webcam
```python
# In config.py
CAMERA_SOURCES = [0]  # Default webcam
```

### Using IP camera (RTSP)
```python
CAMERA_SOURCES = ['rtsp://username:password@ip:port/stream']
```

### Multiple cameras
```python
CAMERA_SOURCES = [
    0,  # Webcam
    'rtsp://camera1-ip/stream',
    'rtsp://camera2-ip/stream'
]
```

---

## 📧 Email Alert Setup

### Gmail Configuration
1. Enable 2-factor authentication
2. Generate App Password: https://myaccount.google.com/apppasswords
3. Update config.py:

```python
MAIL_ENABLED = True
MAIL_SERVER = 'smtp.gmail.com'
MAIL_PORT = 587
MAIL_USE_TLS = True
MAIL_USERNAME = 'your-email@gmail.com'
MAIL_PASSWORD = 'your-app-password'  # NOT your regular password
```

### Using environment variables (recommended)
```powershell
# Create .env file
MAIL_ENABLED=True
MAIL_USERNAME=your-email@gmail.com
MAIL_PASSWORD=your-app-password
```

---

## 🔧 Performance Optimization

### For faster inference
1. Use GPU (CUDA)
2. Reduce input size (640 → 480)
3. Use YOLOv8n for speed
4. Enable half-precision: `model.predict(half=True)`

### For better accuracy
1. Train for more epochs (80-100)
2. Use YOLOv8m or YOLOv8l
3. Increase input size (640 → 800)
4. Add more training data

---

## 📦 File Locations

| Item | Location |
|------|----------|
| Trained models | `./models/trained/` |
| Training results | `./runs/detect/` |
| Evaluation results | `./evaluation_results/` |
| Dataset | `./datasets/weapons/` |
| Snapshots | `./static/snapshots/` |
| Database | `./instance/site.db` |

---

## 🎓 Next Steps After Training

1. ✅ Review evaluation results
2. ✅ Test model on sample images
3. ✅ Update config.py with best model
4. ✅ Configure email alerts
5. ✅ Set up cameras
6. ✅ Run the application
7. ✅ Monitor and fine-tune

---

## 💡 Pro Tips

1. **Always use GPU** for training if available
2. **Start with 50 epochs** - can always train more
3. **YOLOv8m offers best accuracy/speed trade-off**
4. **Monitor training with TensorBoard**
5. **Test on real-world images** before deployment
6. **Adjust confidence threshold** based on your use case
7. **Backup trained models** regularly
8. **Use environment variables** for sensitive data

---

## 📞 Getting Help

If you encounter issues:
1. Check this guide first
2. Review error messages carefully
3. Check `./runs/` for training logs
4. Verify dataset is downloaded correctly
5. Ensure GPU drivers are up to date

---

**Happy Training! 🚀**
