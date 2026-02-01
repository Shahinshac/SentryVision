"""
Model Evaluation and Testing Script

This script evaluates trained weapon detection models and provides detailed performance metrics.

Features:
- Load and test trained models
- Generate confusion matrix
- Calculate per-class metrics
- Test on sample images
- Compare model performance
- Generate evaluation report

Usage:
    # Evaluate best model
    python evaluate_model.py
    
    # Evaluate specific model
    python evaluate_model.py --model ./models/trained/yolov8m_best.pt
    
    # Test on custom image
    python evaluate_model.py --image path/to/test/image.jpg
"""

import os
import argparse
import cv2
import numpy as np
from ultralytics import YOLO
import json
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

# Configuration
DATASET_PATH = "./datasets/weapons"
DATA_YAML = os.path.join(DATASET_PATH, "data.yaml")
MODELS_DIR = "./models/trained"
OUTPUT_DIR = "./evaluation_results"

def evaluate_model(model_path, data_yaml=DATA_YAML):
    """
    Evaluate a trained model on the test/validation dataset.
    
    Args:
        model_path (str): Path to the trained model
        data_yaml (str): Path to data.yaml configuration
    
    Returns:
        dict: Evaluation metrics
    """
    print("\n" + "=" * 70)
    print(f"EVALUATING MODEL: {model_path}")
    print("=" * 70)
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        return None
    
    # Load model
    print("\n📦 Loading model...")
    model = YOLO(model_path)
    
    # Validate on test set
    print("\n🔍 Running validation...")
    results = model.val(data=data_yaml, split='test', plots=True)
    
    # Extract metrics
    metrics = {
        'model_path': model_path,
        'mAP50': float(results.box.map50),
        'mAP50-95': float(results.box.map),
        'precision': float(results.box.mp),
        'recall': float(results.box.mr),
        'f1_score': 2 * (float(results.box.mp) * float(results.box.mr)) / 
                    (float(results.box.mp) + float(results.box.mr) + 1e-6),
    }
    
    # Per-class metrics
    if hasattr(results.box, 'maps'):
        class_names = model.names
        per_class_ap = results.box.maps  # mAP per class
        
        metrics['per_class'] = {}
        for idx, ap in enumerate(per_class_ap):
            if idx in class_names:
                metrics['per_class'][class_names[idx]] = float(ap)
    
    # Display results
    print("\n📊 EVALUATION RESULTS")
    print("=" * 70)
    print(f"mAP@0.5:      {metrics['mAP50']:.4f}")
    print(f"mAP@0.5:0.95: {metrics['mAP50-95']:.4f}")
    print(f"Precision:    {metrics['precision']:.4f}")
    print(f"Recall:       {metrics['recall']:.4f}")
    print(f"F1 Score:     {metrics['f1_score']:.4f}")
    
    if 'per_class' in metrics:
        print("\nPer-Class Performance:")
        print("-" * 70)
        for class_name, ap in metrics['per_class'].items():
            print(f"  {class_name:<15} mAP: {ap:.4f}")
    
    print("=" * 70)
    
    return metrics

def test_on_image(model_path, image_path, conf_threshold=0.5):
    """
    Test the model on a single image and visualize results.
    
    Args:
        model_path (str): Path to the trained model
        image_path (str): Path to test image
        conf_threshold (float): Confidence threshold for detections
    """
    print(f"\n🖼️  Testing on image: {image_path}")
    
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        return
    
    # Load model
    model = YOLO(model_path)
    
    # Run inference
    results = model(image_path, conf=conf_threshold)
    
    # Get annotated image
    annotated_img = results[0].plot()
    
    # Display detections
    print("\n🎯 Detections:")
    if len(results[0].boxes) == 0:
        print("   No objects detected")
    else:
        for box in results[0].boxes:
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            confidence = float(box.conf[0])
            print(f"   - {class_name}: {confidence:.2f}")
    
    # Save result
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, f"prediction_{Path(image_path).name}")
    cv2.imwrite(output_path, annotated_img)
    print(f"\n💾 Result saved to: {output_path}")
    
    # Display image
    try:
        cv2.imshow('Weapon Detection', annotated_img)
        print("\n👁️  Press any key to close the window...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except:
        print("   (Display not available in this environment)")

def compare_models():
    """Compare all trained models and generate a comparison report."""
    print("\n" + "=" * 70)
    print("COMPARING ALL TRAINED MODELS")
    print("=" * 70)
    
    # Find all trained models
    model_files = []
    if os.path.exists(MODELS_DIR):
        model_files = [f for f in os.listdir(MODELS_DIR) if f.endswith('.pt')]
    
    if not model_files:
        print(f"❌ No trained models found in {MODELS_DIR}")
        print("   Please train models first: python train_weapon_detector.py")
        return
    
    print(f"\n📋 Found {len(model_files)} trained models")
    
    # Evaluate each model
    results = []
    for model_file in model_files:
        model_path = os.path.join(MODELS_DIR, model_file)
        metrics = evaluate_model(model_path)
        if metrics:
            metrics['model_name'] = model_file
            results.append(metrics)
    
    if not results:
        print("❌ No models could be evaluated")
        return
    
    # Sort by mAP50-95
    results.sort(key=lambda x: x['mAP50-95'], reverse=True)
    
    # Display comparison table
    print("\n" + "=" * 70)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 70)
    print(f"{'Model':<25} {'mAP50':<10} {'mAP50-95':<10} {'Precision':<10} {'Recall':<10} {'F1':<10}")
    print("-" * 90)
    
    for result in results:
        print(f"{result['model_name']:<25} "
              f"{result['mAP50']:<10.4f} "
              f"{result['mAP50-95']:<10.4f} "
              f"{result['precision']:<10.4f} "
              f"{result['recall']:<10.4f} "
              f"{result['f1_score']:<10.4f}")
    
    # Save comparison
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    comparison_file = os.path.join(OUTPUT_DIR, 'model_comparison.json')
    with open(comparison_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n" + "=" * 70)
    print("🏆 BEST MODEL")
    print("=" * 70)
    best = results[0]
    print(f"Model:        {best['model_name']}")
    print(f"mAP@0.5:0.95: {best['mAP50-95']:.4f}")
    print(f"F1 Score:     {best['f1_score']:.4f}")
    print(f"\n💡 To use this model in production:")
    print(f"   Update config.py -> MODEL_PATH = '{best['model_path']}'")
    print("=" * 70)
    
    print(f"\n📄 Detailed comparison saved to: {comparison_file}")
    
    # Generate visualization
    generate_comparison_chart(results)

def generate_comparison_chart(results):
    """Generate a visual comparison chart of model performance."""
    try:
        import matplotlib.pyplot as plt
        
        models = [r['model_name'] for r in results]
        map50 = [r['mAP50'] for r in results]
        map50_95 = [r['mAP50-95'] for r in results]
        precision = [r['precision'] for r in results]
        recall = [r['recall'] for r in results]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('YOLOv8 Weapon Detection Model Comparison', fontsize=16, fontweight='bold')
        
        # mAP@0.5
        axes[0, 0].barh(models, map50, color='steelblue')
        axes[0, 0].set_xlabel('mAP@0.5')
        axes[0, 0].set_title('Mean Average Precision @ IoU 0.5')
        axes[0, 0].grid(axis='x', alpha=0.3)
        
        # mAP@0.5:0.95
        axes[0, 1].barh(models, map50_95, color='coral')
        axes[0, 1].set_xlabel('mAP@0.5:0.95')
        axes[0, 1].set_title('Mean Average Precision @ IoU 0.5:0.95')
        axes[0, 1].grid(axis='x', alpha=0.3)
        
        # Precision
        axes[1, 0].barh(models, precision, color='seagreen')
        axes[1, 0].set_xlabel('Precision')
        axes[1, 0].set_title('Precision')
        axes[1, 0].grid(axis='x', alpha=0.3)
        
        # Recall
        axes[1, 1].barh(models, recall, color='orchid')
        axes[1, 1].set_xlabel('Recall')
        axes[1, 1].set_title('Recall')
        axes[1, 1].grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        
        chart_path = os.path.join(OUTPUT_DIR, 'model_comparison.png')
        plt.savefig(chart_path, dpi=300, bbox_inches='tight')
        print(f"📊 Comparison chart saved to: {chart_path}")
        
    except ImportError:
        print("   (matplotlib not available for chart generation)")
    except Exception as e:
        print(f"   Error generating chart: {e}")

def test_inference_speed(model_path, num_iterations=100):
    """
    Test inference speed of the model.
    
    Args:
        model_path (str): Path to the model
        num_iterations (int): Number of iterations for testing
    """
    print(f"\n⏱️  Testing inference speed ({num_iterations} iterations)...")
    
    model = YOLO(model_path)
    
    # Create a dummy image
    dummy_img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    
    # Warm up
    for _ in range(10):
        model(dummy_img, verbose=False)
    
    # Measure speed
    import time
    start_time = time.time()
    for _ in range(num_iterations):
        model(dummy_img, verbose=False)
    elapsed_time = time.time() - start_time
    
    avg_time = elapsed_time / num_iterations
    fps = 1.0 / avg_time
    
    print(f"   Average inference time: {avg_time*1000:.2f} ms")
    print(f"   Estimated FPS: {fps:.2f}")

def main():
    parser = argparse.ArgumentParser(description='Evaluate weapon detection models')
    parser.add_argument('--model', type=str, help='Path to model to evaluate')
    parser.add_argument('--image', type=str, help='Path to test image')
    parser.add_argument('--compare', action='store_true', help='Compare all trained models')
    parser.add_argument('--conf', type=float, default=0.5, help='Confidence threshold')
    parser.add_argument('--speed', action='store_true', help='Test inference speed')
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("WEAPON DETECTION MODEL EVALUATION")
    print("=" * 70)
    
    # Compare all models
    if args.compare:
        compare_models()
        return
    
    # Determine model to use
    model_path = args.model
    if not model_path:
        # Try to find best model
        if os.path.exists(MODELS_DIR):
            models = [f for f in os.listdir(MODELS_DIR) if 'yolov8m_best.pt' in f]
            if models:
                model_path = os.path.join(MODELS_DIR, models[0])
            else:
                # Use any available model
                models = [f for f in os.listdir(MODELS_DIR) if f.endswith('.pt')]
                if models:
                    model_path = os.path.join(MODELS_DIR, models[0])
    
    if not model_path or not os.path.exists(model_path):
        print("❌ No model specified or found")
        print("   Usage: python evaluate_model.py --model path/to/model.pt")
        print("   Or run: python evaluate_model.py --compare")
        return
    
    # Test on image
    if args.image:
        test_on_image(model_path, args.image, args.conf)
    else:
        # Full evaluation
        evaluate_model(model_path)
    
    # Speed test
    if args.speed:
        test_inference_speed(model_path)

if __name__ == "__main__":
    main()
