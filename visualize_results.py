"""
可视化和性能比较脚本
用于生成各种可视化图表和性能对比分析
"""
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import plot_model

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

from utils import load_mnist_data, preprocess_data_for_cnn

def plot_model_architectures(save_path='results/architectures'):
    """
    绘制所有模型的架构图
    
    参数:
        save_path: 保存路径
    """
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    from models.lenet import create_lenet
    from models.alexnet import create_alexnet
    from models.vgg16 import create_vgg16_simplified
    from models.googlenet import create_googlenet
    
    models = {
        'LeNet-5': create_lenet(),
        'AlexNet': create_alexnet(),
        'VGG16': create_vgg16_simplified(),
        'GoogLeNet': create_googlenet()
    }
    
    print("生成模型架构图...")
    for name, model in models.items():
        try:
            plot_model(
                model,
                to_file=f'{save_path}/{name}_architecture.png',
                show_shapes=True,
                show_layer_names=True,
                rankdir='TB',
                expand_nested=True,
                dpi=150
            )
            print(f"  {name} 架构图已保存")
        except Exception as e:
            print(f"  {name} 架构图生成失败: {e}")
    
    print(f"模型架构图已保存到: {save_path}/")

def plot_confusion_matrix(model_path, model_name, save_path='results/confusion_matrices'):
    """
    绘制混淆矩阵
    
    参数:
        model_path: 模型文件路径
        model_name: 模型名称
        save_path: 保存路径
    """
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    if not os.path.exists(model_path):
        print(f"模型文件不存在: {model_path}")
        return
    
    print(f"为 {model_name} 生成混淆矩阵...")
    
    # 加载模型
    model = load_model(model_path)
    
    # 加载测试数据
    (_, _), (X_test, Y_test) = load_mnist_data()
    X_test, _, _, _ = preprocess_data_for_cnn(X_test, Y_test, X_test, Y_test)
    
    # 预测
    predictions = model.predict(X_test, verbose=0)
    predicted_labels = np.argmax(predictions, axis=1)
    
    # 计算混淆矩阵
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(Y_test, predicted_labels)
    
    # 绘制混淆矩阵
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    
    # 设置标签
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=range(10), yticklabels=range(10),
           title=f'{model_name} - 混淆矩阵',
           ylabel='真实标签',
           xlabel='预测标签')
    
    # 旋转x轴标签
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    # 在每个格子中显示数值
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                   ha="center", va="center",
                   color="white" if cm[i, j] > thresh else "black")
    
    fig.tight_layout()
    plt.savefig(f'{save_path}/{model_name}_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  混淆矩阵已保存到: {save_path}/{model_name}_confusion_matrix.png")

def plot_sample_predictions(model_path, model_name, num_samples=20, save_path='results/predictions'):
    """
    可视化模型预测样本
    
    参数:
        model_path: 模型文件路径
        model_name: 模型名称
        num_samples: 样本数量
        save_path: 保存路径
    """
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    if not os.path.exists(model_path):
        print(f"模型文件不存在: {model_path}")
        return
    
    print(f"为 {model_name} 生成预测样本可视化...")
    
    # 加载模型
    model = load_model(model_path)
    
    # 加载测试数据
    (_, _), (X_test, Y_test) = load_mnist_data()
    X_test_cnn, _, _, _ = preprocess_data_for_cnn(X_test, Y_test, X_test, Y_test)
    
    # 随机选择样本
    indices = np.random.choice(len(X_test), num_samples, replace=False)
    
    # 预测
    predictions = model.predict(X_test_cnn[indices], verbose=0)
    predicted_labels = np.argmax(predictions, axis=1)
    
    # 绘制样本
    n_cols = 5
    n_rows = (num_samples + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2*n_cols, 2*n_rows))
    axes = axes.flatten()
    
    for i, idx in enumerate(indices):
        ax = axes[i]
        
        # 显示图像
        img = X_test[idx]
        ax.imshow(img, cmap='gray')
        
        # 设置标题
        true_label = Y_test[idx]
        pred_label = predicted_labels[i]
        confidence = predictions[i][pred_label]
        
        if true_label == pred_label:
            color = 'green'
            title = f'✓ {pred_label} ({confidence:.2%})'
        else:
            color = 'red'
            title = f'✗ 真:{true_label} 预:{pred_label}\n({confidence:.2%})'
        
        ax.set_title(title, color=color, fontsize=8)
        ax.axis('off')
    
    # 隐藏多余的子图
    for i in range(num_samples, len(axes)):
        axes[i].axis('off')
    
    plt.suptitle(f'{model_name} - 预测样本', fontsize=14, y=1.00)
    plt.tight_layout()
    plt.savefig(f'{save_path}/{model_name}_predictions.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  预测样本已保存到: {save_path}/{model_name}_predictions.png")

def compare_optimizer_performance(save_path='results/optimizer_comparison'):
    """
    比较不同优化器的性能
    
    参数:
        save_path: 保存路径
    """
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    print("\n比较不同优化器的性能...")
    
    from models.lenet import create_lenet
    from train_model import train_model
    from utils import preprocess_data_for_cnn, load_mnist_data
    
    # 加载数据
    (X_train, Y_train), (X_test, Y_test) = load_mnist_data()
    X_train, Y_train, X_test, Y_test = preprocess_data_for_cnn(
        X_train, Y_train, X_test, Y_test)
    
    optimizers = ['sgd', 'adam', 'rmsprop']
    results = []
    
    for opt in optimizers:
        print(f"\n使用 {opt.upper()} 优化器训练...")
        model = create_lenet(use_dropout=True)
        result = train_model(
            model, f'LeNet_{opt}',
            X_train, Y_train, X_test, Y_test,
            epochs=15, batch_size=128, optimizer=opt,
            use_callbacks=False, save_model=False
        )
        results.append(result)
    
    # 绘制对比图
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    names = [r['name'].split('_')[1].upper() for r in results]
    accuracies = [r['accuracy'] for r in results]
    train_times = [r['train_time'] for r in results]
    
    # 准确率对比
    bars1 = axes[0].bar(names, accuracies, color=['skyblue', 'lightcoral', 'lightgreen'])
    axes[0].set_ylabel('准确率 (%)')
    axes[0].set_title('不同优化器的准确率对比')
    axes[0].set_ylim([min(accuracies) - 2, 100])
    
    for bar in bars1:
        height = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}%',
                    ha='center', va='bottom')
    
    # 训练时间对比
    bars2 = axes[1].bar(names, train_times, color=['skyblue', 'lightcoral', 'lightgreen'])
    axes[1].set_ylabel('训练时间 (秒)')
    axes[1].set_title('不同优化器的训练时间对比')
    
    for bar in bars2:
        height = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}s',
                    ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(f'{save_path}/optimizer_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n优化器对比图已保存到: {save_path}/optimizer_comparison.png")
    
    return results

def generate_comprehensive_report(save_path='results'):
    """
    生成综合实验报告
    
    参数:
        save_path: 保存路径
    """
    print("\n生成综合实验报告...")
    
    report = """
# 深度学习模型实验报告

## 实验概述

本实验实现并比较了多个经典的卷积神经网络模型在MNIST手写数字识别任务上的性能。

## 实验模型

1. **LeNet-5**: 最早的卷积神经网络之一，由Yann LeCun提出
2. **AlexNet**: 2012年ImageNet竞赛冠军，深度学习的里程碑
3. **VGG16**: 使用小卷积核堆叠的深度网络
4. **GoogLeNet**: 引入Inception模块的创新架构
5. **全连接网络**: 作为基准对比

## 实验内容

### 1. 模型训练与评估
- 在MNIST数据集上训练所有模型
- 评估测试集准确率、训练时间、推理时间
- 比较模型参数量和计算复杂度

### 2. 数据增强实验
- 对比使用和不使用数据增强的性能差异
- 数据增强技术：旋转、平移、缩放、错切

### 3. 优化器对比
- 比较SGD、Adam、RMSprop三种优化器
- 分析不同优化器对收敛速度和最终性能的影响

### 4. 自定义图片测试
- 使用自己绘制的手写数字进行测试
- 评估模型的泛化能力

## 实验结果

### 模型性能对比

详见 `results/model_comparison.png`

### 训练过程可视化

每个模型的训练历史曲线保存在 `results/` 目录下

### 混淆矩阵

详见 `results/confusion_matrices/` 目录

## 实验结论

1. **准确率**: CNN模型普遍优于全连接网络
2. **训练时间**: 模型复杂度与训练时间成正比
3. **数据增强**: 能有效提升模型泛化能力
4. **优化器**: Adam通常收敛最快，效果最好

## 可视化结果

- 模型架构图: `results/architectures/`
- 训练历史: `results/*_training_history.png`
- 混淆矩阵: `results/confusion_matrices/`
- 预测样本: `results/predictions/`

## TensorBoard可视化

运行以下命令查看详细的训练过程：

```bash
tensorboard --logdir=./logs
```

## 文件说明

- `models/`: 模型定义文件
- `train_model.py`: 模型训练脚本
- `data_augmentation_comparison.py`: 数据增强对比实验
- `test_custom_images.py`: 自定义图片测试
- `visualize_results.py`: 结果可视化
- `utils.py`: 工具函数

## 实验环境

- Python 3.x
- TensorFlow + Keras
- NumPy, Matplotlib, Pillow

## 参考文献

1. LeCun et al. (1998). Gradient-based learning applied to document recognition.
2. Krizhevsky et al. (2012). ImageNet Classification with Deep Convolutional Neural Networks.
3. Simonyan & Zisserman (2014). Very Deep Convolutional Networks for Large-Scale Image Recognition.
4. Szegedy et al. (2015). Going Deeper with Convolutions.
"""
    
    with open(f'{save_path}/EXPERIMENT_REPORT.md', 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"实验报告已保存到: {save_path}/EXPERIMENT_REPORT.md")

def visualize_all_results():
    """
    生成所有可视化结果
    """
    print("\n" + "="*80)
    print("生成所有可视化结果")
    print("="*80)
    
    # 1. 绘制模型架构图
    try:
        plot_model_architectures()
    except Exception as e:
        print(f"模型架构图生成失败: {e}")
    
    # 2. 为所有已保存的模型生成混淆矩阵和预测样本
    models_dir = 'saved_models'
    if os.path.exists(models_dir):
        model_files = [f for f in os.listdir(models_dir) if f.endswith('_final.h5')]
        
        for model_file in model_files:
            model_path = os.path.join(models_dir, model_file)
            model_name = model_file.replace('_final.h5', '')
            
            try:
                plot_confusion_matrix(model_path, model_name)
            except Exception as e:
                print(f"{model_name} 混淆矩阵生成失败: {e}")
            
            try:
                plot_sample_predictions(model_path, model_name)
            except Exception as e:
                print(f"{model_name} 预测样本生成失败: {e}")
    
    # 3. 生成综合报告
    generate_comprehensive_report()
    
    print("\n所有可视化结果生成完成!")

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='可视化实验结果')
    parser.add_argument('--all', action='store_true', help='生成所有可视化结果')
    parser.add_argument('--architectures', action='store_true', help='仅生成模型架构图')
    parser.add_argument('--confusion', action='store_true', help='仅生成混淆矩阵')
    parser.add_argument('--predictions', action='store_true', help='仅生成预测样本')
    parser.add_argument('--optimizer', action='store_true', help='比较优化器性能')
    parser.add_argument('--report', action='store_true', help='生成实验报告')
    
    args = parser.parse_args()
    
    if args.all or (not any([args.architectures, args.confusion, args.predictions, 
                             args.optimizer, args.report])):
        visualize_all_results()
    else:
        if args.architectures:
            plot_model_architectures()
        
        if args.confusion or args.predictions:
            models_dir = 'saved_models'
            if os.path.exists(models_dir):
                model_files = [f for f in os.listdir(models_dir) if f.endswith('_final.h5')]
                for model_file in model_files:
                    model_path = os.path.join(models_dir, model_file)
                    model_name = model_file.replace('_final.h5', '')
                    
                    if args.confusion:
                        plot_confusion_matrix(model_path, model_name)
                    if args.predictions:
                        plot_sample_predictions(model_path, model_name)
        
        if args.optimizer:
            compare_optimizer_performance()
        
        if args.report:
            generate_comprehensive_report()