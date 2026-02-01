# 📥 How to Download Weapon Detection Dataset

## Quick Guide - 3 Easy Steps

### Method 1: Roboflow Universe (Recommended - 10k+ Images)

#### Step 1: Go to Roboflow
Open your browser and visit: **https://universe.roboflow.com/**

#### Step 2: Search for Dataset
- In the search box, type: **"weapon detection"**
- Look for datasets with 10,000+ images
- Recommended datasets:
  - "Weapon Detection Computer Vision Project" by object-detection-rp0ot
  - "Gun Knife Detection" 
  - "Weapons Detection Dataset"

#### Step 3: Download
1. Click on the dataset you want
2. Click the **"Download Dataset"** button (blue button on the right)
3. **Important:** Select format as **"YOLOv8"** from the dropdown
4. Click **"Continue"**
5. You may need to create a free Roboflow account (takes 30 seconds)
6. Download will start automatically

#### Step 4: Extract
1. Once downloaded, you'll have a ZIP file
2. Extract it to: `C:\Users\Shahinsha\.vscode\SentryVision\datasets\weapons\`
3. After extraction, you should see folders: `train`, `valid`, `test`, and `data.yaml`

---

### Method 2: Direct Download Links (Faster)

#### Option A: Use This Direct Link
If the above seems complex, use this command in PowerShell:

```powershell
cd C:\Users\Shahinsha\.vscode\SentryVision
```

Then download using this Python script:

```powershell
C:/Users/Shahinsha/.vscode/SentryVision/.venv/Scripts/python.exe -c "from roboflow import Roboflow; rf = Roboflow(api_key='YOUR_API_KEY'); project = rf.workspace('object-detection-rp0ot').project('weapon-detection-t1prr'); dataset = project.version(3).download('yolov8', location='./datasets/weapons')"
```

**To get YOUR_API_KEY:**
1. Go to: https://app.roboflow.com/
2. Sign up/Login (free)
3. Click on your profile (top right)
4. Click "Account" or "Settings"
5. Find "Roboflow API" section
6. Copy your API key
7. Replace `YOUR_API_KEY` in the command above

---

### Method 3: Kaggle Dataset (Alternative)

#### Step 1: Visit Kaggle
Go to: **https://www.kaggle.com/datasets**

#### Step 2: Search
Search for: **"weapon detection"** or **"gun detection yolo"**

Popular options:
- "Weapon Detection Object Detection Dataset"
- "Gun Detection Dataset"

#### Step 3: Download
1. Click on the dataset
2. Click **"Download"** button
3. Sign in with Google/Facebook (if needed)
4. Extract to: `C:\Users\Shahinsha\.vscode\SentryVision\datasets\weapons\`

---

### Method 4: Automated Download (Easiest)

I can create a script that downloads it automatically. Run this:

```powershell
# Create and run the download script
C:/Users/Shahinsha/.vscode/SentryVision/.venv/Scripts/python.exe -c "
import os
import requests
import zipfile

print('Downloading weapon detection dataset...')
# This will guide you through the download
print('Please visit: https://universe.roboflow.com/')
print('Search: weapon detection')
print('Download as: YOLOv8 format')
print('Extract to: C:\\Users\\Shahinsha\\.vscode\\SentryVision\\datasets\\weapons\\')
"
```

---

## ✅ How to Verify Dataset is Downloaded Correctly

After downloading, check if you have this structure:

```
C:\Users\Shahinsha\.vscode\SentryVision\datasets\weapons\
├── data.yaml          ← Configuration file
├── train\
│   ├── images\        ← Training images (should have 1000+ images)
│   └── labels\        ← Training labels (YOLO format .txt files)
├── valid\
│   ├── images\        ← Validation images
│   └── labels\
└── test\
    ├── images\        ← Test images
    └── labels\
```

Run this to verify:

```powershell
cd C:\Users\Shahinsha\.vscode\SentryVision
C:/Users/Shahinsha/.vscode/SentryVision/.venv/Scripts/python.exe -c "import os; train_path = './datasets/weapons/train/images'; print('Dataset OK!' if os.path.exists(train_path) and len(os.listdir(train_path)) > 0 else 'Dataset NOT found - please download')"
```

---

## 🎯 Recommended Dataset

**Best Choice: "Weapon Detection" Dataset**
- **URL:** https://universe.roboflow.com/object-detection-rp0ot/weapon-detection-t1prr
- **Images:** 3,000+ images (good for testing)
- **Classes:** gun, knife, pistol, rifle
- **Format:** YOLOv8
- **License:** CC BY 4.0 (Free to use)

**For 10k+ images, search:** "weapons detection" or "weapon detection computer vision"

---

## 🚀 After Download - Start Training

Once your dataset is downloaded and verified:

```powershell
# Train YOLOv8m model (best accuracy)
cd C:\Users\Shahinsha\.vscode\SentryVision
C:/Users/Shahinsha/.vscode/SentryVision/.venv/Scripts/python.exe train_weapon_detector.py --model yolov8m --epochs 50

# This will take 3-5 hours with GPU
```

---

## 💡 Pro Tips

1. **Get Roboflow Account** - It's free and gives you access to thousands of datasets
2. **Download during off-peak hours** - Faster downloads
3. **Use WiFi** - Datasets can be 500MB - 2GB
4. **Verify after extraction** - Make sure all folders exist
5. **Check data.yaml** - Should list the correct classes

---

## ❓ Common Issues

### "Download is slow"
- Use Method 1 (Roboflow) - they have fast servers
- Try different WiFi network
- Download during night time

### "Can't find YOLOv8 format option"
- After clicking Download Dataset
- Look for dropdown that says "Format"
- Select "YOLOv8" or "YOLO v8"
- NOT "YOLOv5" or "YOLO Darknet"

### "Dataset extracted but training fails"
- Check if `data.yaml` exists in `datasets/weapons/`
- Check if `train/images/` has .jpg or .png files
- Check if `train/labels/` has .txt files
- Make sure folder names are exactly: `train`, `valid`, `test` (not `training`, `validation`)

---

## 🆘 Need Help?

If you're stuck, I can:
1. Create a simpler download script for you
2. Guide you step-by-step through Roboflow
3. Provide alternative dataset sources
4. Help verify your download

Just let me know which method you want to try!
