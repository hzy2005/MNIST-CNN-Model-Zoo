"""
自定义手写数字测试脚本
用于测试用户自己绘制的手写数字图片
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from PIL import Image

from utils import load_custom_images, predict_custom_images

def visualize_predictions(images, labels, predictions, save_path='results/custom_test'):
    """
    可视化预测结果
    
    参数:
        images: 图像数组
        labels: 真实标签
        predictions: 预测结果
        save_path: 保存路径
    """
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    if len(images) == 0:
        print("没有图像可以可视化")
        return
    
    # 计算需要的行数和列数
    n_images = len(images)
    n_cols = min(5, n_images)
    n_rows = (n_images + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2*n_cols, 2*n_rows))
    if n_images == 1:
        axes = [axes]
    else:
        axes = axes.flatten() if n_rows > 1 else axes
    
    predicted_labels = np.argmax(predictions, axis=1)
    
    for i in range(n_images):
        ax = axes[i] if n_images > 1 else axes[0]
        
        # 显示图像
        img = images[i].reshape(28, 28)
        ax.imshow(img, cmap='gray')
        
        # 设置标题（真实标签 vs 预测标签）
        true_label = labels[i]
        pred_label = predicted_labels[i]
        confidence = predictions[i][pred_label]
        
        if true_label == pred_label:
            color = 'green'
            title = f'✓ 真实:{true_label} 预测:{pred_label}\n置信度:{confidence:.2%}'
        else:
            color = 'red'
            title = f'✗ 真实:{true_label} 预测:{pred_label}\n置信度:{confidence:.2%}'
        
        ax.set_title(title, color=color, fontsize=9)
        ax.axis('off')
    
    # 隐藏多余的子图
    for i in range(n_images, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig(f'{save_path}/custom_predictions.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"预测结果可视化已保存到: {save_path}/custom_predictions.png")

def test_model_on_custom_images(model_path, image_folder='custom_images'):
    """
    在自定义图片上测试模型
    
    参数:
        model_path: 模型文件路径
        image_folder: 自定义图片文件夹
    
    返回:
        accuracy: 准确率
    """
    print(f"\n{'='*80}")
    print(f"测试模型: {model_path}")
    print(f"图片文件夹: {image_folder}")
    print(f"{'='*80}")
    
    # 加载模型
    if not os.path.exists(model_path):
        print(f"错误: 模型文件不存在: {model_path}")
        return None
    
    print(f"加载模型...")
    model = load_model(model_path)
    print(f"模型加载成功!")
    
    # 加载自定义图片
    print(f"\n从 {image_folder} 加载自定义图片...")
    images, labels = load_custom_images(image_folder)
    
    if len(images) == 0:
        print(f"警告: 在 {image_folder} 中没有找到有效的图片")
        print(f"\n请确保:")
        print(f"1. 图片文件夹存在")
        print(f"2. 图片命名格式为: 数字_序号.png (例如: 0_1.png, 1_1.png)")
        print(f"3. 图片是黑底白字的28x28像素图像")
        return None
    
    print(f"成功加载 {len(images)} 张图片")
    
    images_for_model = images
    if hasattr(model, 'input_shape') and model.input_shape:
        if len(model.input_shape) == 2 and model.input_shape[1] == 784:
            images_for_model = images.reshape(len(images), -1)

    # Predict
    print("\nStarting prediction...")
    predictions = model.predict(images_for_model, verbose=0)

    # Show prediction results
    accuracy = predict_custom_images(model, images_for_model, labels)

    # Visualize predictions
    visualize_predictions(images, labels, predictions)
    
    return accuracy

def test_all_models_on_custom_images(image_folder='custom_images'):
    """
    在自定义图片上测试所有已保存的模型
    
    参数:
        image_folder: 自定义图片文件夹
    
    返回:
        results: 所有模型的测试结果
    """
    models_dir = 'saved_models'
    
    if not os.path.exists(models_dir):
        print(f"错误: 模型目录不存在: {models_dir}")
        print("请先运行 train_model.py 训练模型")
        return []
    
    # 查找所有模型文件
    model_files = [f for f in os.listdir(models_dir) if f.endswith('_final.h5')]
    
    if len(model_files) == 0:
        print(f"错误: 在 {models_dir} 中没有找到模型文件")
        print("请先运行 train_model.py 训练模型")
        return []
    
    print(f"\n找到 {len(model_files)} 个模型文件")
    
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
    
    # 打印对比结果
    if len(results) > 0:
        print("\n" + "="*80)
        print("自定义图片测试结果对比")
        print("="*80)
        print(f"{'模型名称':<20} {'准确率':<15}")
        print("-"*80)
        for r in results:
            print(f"{r['name']:<20} {r['accuracy']:.2f}%")
        print("="*80)
    
    return results

def create_sample_images_guide():
    """
    创建示例图片指南
    """
    guide_text = """
# 自定义手写数字图片准备指南

## 图片要求

1. **图片格式**: PNG、JPG或JPEG
2. **图片尺寸**: 建议28x28像素（程序会自动调整）
3. **图片内容**: 黑底白字的手写数字（0-9）
4. **命名格式**: 数字_序号.png
   - 例如: 0_1.png, 1_1.png, 2_1.png, ..., 9_1.png
   - 数字部分表示真实标签（0-9）
   - 序号部分用于区分同一数字的不同样本

## 文件夹结构

```
custom_images/
├── 0_1.png  (数字0的第1个样本)
├── 0_2.png  (数字0的第2个样本)
├── 1_1.png  (数字1的第1个样本)
├── 1_2.png  (数字1的第2个样本)
├── ...
└── 9_2.png  (数字9的第2个样本)
```

## 如何创建手写数字图片

### 方法1: 使用Windows画图工具
1. 打开画图工具
2. 设置画布大小为28x28像素
3. 使用黑色背景，白色画笔
4. 绘制数字
5. 保存为PNG格式

### 方法2: 使用在线工具
1. 访问在线手写板网站
2. 绘制数字
3. 下载图片
4. 使用图片编辑工具调整为黑底白字

### 方法3: 使用Python脚本创建
运行 create_sample_images.py 脚本可以创建示例图片

## 注意事项

- 确保图片是黑底白字（如果是白底黑字，程序会自动反转）
- 数字应该居中且大小适中
- 避免数字过于倾斜或变形
- 每个数字至少准备2个样本以获得更准确的测试结果

## 测试命令

```bash
# 测试单个模型
python test_custom_images.py --model saved_models/LeNet-5_final.h5

# 测试所有模型
python test_custom_images.py --all
```
"""
    
    with open('CUSTOM_IMAGES_GUIDE.md', 'w', encoding='utf-8') as f:
        f.write(guide_text)
    
    print("自定义图片准备指南已创建: CUSTOM_IMAGES_GUIDE.md")

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='测试自定义手写数字图片')
    parser.add_argument('--model', type=str, help='模型文件路径')
    parser.add_argument('--folder', type=str, default='custom_images', 
                       help='自定义图片文件夹路径')
    parser.add_argument('--all', action='store_true', 
                       help='测试所有已保存的模型')
    parser.add_argument('--create-guide', action='store_true',
                       help='创建自定义图片准备指南')
    
    args = parser.parse_args()
    
    if args.create_guide:
        create_sample_images_guide()
    elif args.all:
        # 测试所有模型
        results = test_all_models_on_custom_images(args.folder)
    elif args.model:
        # 测试指定模型
        test_model_on_custom_images(args.model, args.folder)
    else:
        # 默认测试所有模型
        print("使用 --model 指定模型文件，或使用 --all 测试所有模型")
        print("使用 --create-guide 创建自定义图片准备指南")
        print("\n示例:")
        print("  python test_custom_images.py --all")
        print("  python test_custom_images.py --model saved_models/LeNet-5_final.h5")
        print("  python test_custom_images.py --create-guide")
        
        # 创建指南
        create_sample_images_guide()
        
        # 如果custom_images文件夹存在，则测试所有模型
        if os.path.exists(args.folder):
            print(f"\n检测到 {args.folder} 文件夹，开始测试所有模型...")
            test_all_models_on_custom_images(args.folder)
        else:
            print(f"\n{args.folder} 文件夹不存在")
            print(f"请创建该文件夹并添加手写数字图片")
            print(f"参考 CUSTOM_IMAGES_GUIDE.md 了解如何准备图片")