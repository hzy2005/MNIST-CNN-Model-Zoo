"""
Custom handwritten digit test script.
Visualizes prediction results for user-provided images.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

from utils import load_custom_images, predict_custom_images


def _prepare_display_image(img: np.ndarray) -> np.ndarray:
    if img.ndim == 1:
        return img.reshape(28, 28)
    if img.ndim == 3 and img.shape[-1] == 1:
        return img.squeeze(-1)
    return img


def visualize_predictions(images, labels, predictions, save_path='results/custom_test',
                          model_name='custom'):
    """
    Visualize prediction results and save to disk.
    """
    os.makedirs(save_path, exist_ok=True)

    if len(images) == 0:
        print("No images to visualize.")
        return

    n_images = len(images)
    n_cols = min(5, n_images)
    n_rows = (n_images + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2 * n_cols, 2 * n_rows))
    if n_images == 1:
        axes = [axes]
    else:
        axes = axes.flatten() if n_rows > 1 else axes

    predicted_labels = np.argmax(predictions, axis=1)

    for i in range(n_images):
        ax = axes[i] if n_images > 1 else axes[0]

        img = _prepare_display_image(images[i])
        ax.imshow(img, cmap='gray')

        true_label = int(labels[i])
        pred_label = int(predicted_labels[i])
        confidence = float(predictions[i][pred_label])

        if true_label == pred_label:
            color = 'green'
            prefix = 'OK'
        else:
            color = 'red'
            prefix = 'X'

        title = f'{prefix} T:{true_label} P:{pred_label}\nConf {confidence:.2%}'
        ax.set_title(title, color=color, fontsize=9)
        ax.axis('off')

    for i in range(n_images, len(axes)):
        axes[i].axis('off')

    plt.tight_layout()
    out_file = os.path.join(save_path, f'{model_name}_custom_predictions.png')
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Prediction visualization saved to: {out_file}")


def test_model_on_custom_images(model_path, image_folder='custom_images'):
    """
    Test a single model on custom images.
    """
    print(f"\n{'=' * 80}")
    print(f"Testing model: {model_path}")
    print(f"Image folder: {image_folder}")
    print(f"{'=' * 80}")

    if not os.path.exists(model_path):
        print(f"Error: model file not found: {model_path}")
        return None

    print("Loading model...")
    model = load_model(model_path)
    print("Model loaded.")

    print(f"\nLoading custom images from {image_folder}...")
    images, labels = load_custom_images(image_folder)

    if len(images) == 0:
        print(f"Warning: no valid images found in {image_folder}")
        print("Ensure:")
        print("1) Folder exists")
        print("2) Naming format: digit_index.png (e.g., 0_1.png)")
        print("3) Images are 28x28 with white digits on black background")
        return None

    print(f"Loaded {len(images)} images.")

    images_for_model = images
    if hasattr(model, 'input_shape') and model.input_shape:
        if len(model.input_shape) == 2 and model.input_shape[1] == 784:
            images_for_model = images.reshape(len(images), -1)

    print("\nStarting prediction...")
    predictions = model.predict(images_for_model, verbose=0)

    accuracy = predict_custom_images(model, images_for_model, labels)

    model_name = os.path.basename(model_path).replace('_final.h5', '')
    visualize_predictions(images, labels, predictions, model_name=model_name)

    return accuracy


def test_all_models_on_custom_images(image_folder='custom_images'):
    """
    Test all saved models on custom images.
    """
    models_dir = 'saved_models'

    if not os.path.exists(models_dir):
        print(f"Error: model directory not found: {models_dir}")
        print("Run train_model.py first.")
        return []

    model_files = [f for f in os.listdir(models_dir) if f.endswith('_final.h5')]

    if len(model_files) == 0:
        print(f"Error: no model files found in {models_dir}")
        print("Run train_model.py first.")
        return []

    print(f"\nFound {len(model_files)} model files")

    results = []

    for model_file in sorted(model_files):
        model_path = os.path.join(models_dir, model_file)
        model_name = model_file.replace('_final.h5', '')

        accuracy = test_model_on_custom_images(model_path, image_folder)

        if accuracy is not None:
            results.append({
                'name': model_name,
                'accuracy': accuracy
            })

    if len(results) > 0:
        print("\n" + "=" * 80)
        print("Custom image results")
        print("=" * 80)
        print(f"{'Model':<20} {'Accuracy':<15}")
        print("-" * 80)
        for r in results:
            print(f"{r['name']:<20} {r['accuracy']:.2f}%")
        print("=" * 80)

    return results


def create_sample_images_guide():
    """
    Create a guide for preparing custom images.
    """
    guide_text = """
# Custom Handwritten Digit Image Guide

## Requirements

1. Format: PNG/JPG/JPEG
2. Size: 28x28 pixels (script will resize if needed)
3. Content: white digits on black background (0-9)
4. Filename format: digit_index.png
   Example: 0_1.png, 1_2.png

## Example folder structure

custom_images/
  0_1.png
  0_2.png
  1_1.png
  ...
  9_2.png

## Tips

- Center the digit and keep it large enough
- Avoid strong rotation or distortion
- Ensure contrast between digit and background

## Commands

# Test a single model
python test_custom_images.py --model saved_models/LeNet-5_final.h5

# Test all models
python test_custom_images.py --all
"""

    with open('CUSTOM_IMAGES_GUIDE.md', 'w', encoding='utf-8') as f:
        f.write(guide_text)

    print("Custom image guide created: CUSTOM_IMAGES_GUIDE.md")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Test custom handwritten digit images')
    parser.add_argument('--model', type=str, help='Model file path')
    parser.add_argument('--folder', type=str, default='custom_images',
                        help='Custom image folder path')
    parser.add_argument('--all', action='store_true',
                        help='Test all saved models')
    parser.add_argument('--create-guide', action='store_true',
                        help='Create custom image guide')

    args = parser.parse_args()

    if args.create_guide:
        create_sample_images_guide()
    elif args.all:
        test_all_models_on_custom_images(args.folder)
    elif args.model:
        test_model_on_custom_images(args.model, args.folder)
    else:
        print("Use --model to specify a model file, or --all to test all models.")
        print("Use --create-guide to generate the custom image guide.")
        print("\nExamples:")
        print("  python test_custom_images.py --all")
        print("  python test_custom_images.py --model saved_models/LeNet-5_final.h5")
        print("  python test_custom_images.py --create-guide")

        create_sample_images_guide()

        if os.path.exists(args.folder):
            print(f"\nDetected folder {args.folder}, testing all models...")
            test_all_models_on_custom_images(args.folder)
        else:
            print(f"\nFolder {args.folder} does not exist.")
            print("Please create it and add custom digit images.")
            print("See CUSTOM_IMAGES_GUIDE.md for instructions.")
