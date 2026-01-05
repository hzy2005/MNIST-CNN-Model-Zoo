"""
工具函数模块
包含数据加载、预处理、可视化等通用功能
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import time
import os
from PIL import Image

def _setup_matplotlib_chinese():
    # Prefer common Windows Chinese fonts; fallback to DejaVu Sans.
    matplotlib.rcParams['font.sans-serif'] = [
        'Microsoft YaHei', 'SimHei', 'SimSun', 'DejaVu Sans'
    ]
    matplotlib.rcParams['axes.unicode_minus'] = False

_setup_matplotlib_chinese()

def load_mnist_data():
    """
    加载MNIST数据集
    返回: (X_train, Y_train), (X_test, Y_test)
    """
    (X_train, Y_train), (X_test, Y_test) = mnist.load_data()
    return (X_train, Y_train), (X_test, Y_test)

def preprocess_data_for_fc(X_train, Y_train, X_test, Y_test):
    """
    为全连接网络预处理数据
    """
    X_train = X_train.reshape(60000, 784).astype('float32') / 255.0
    X_test = X_test.reshape(10000, 784).astype('float32') / 255.0
    Y_train = to_categorical(Y_train, 10)
    Y_test = to_categorical(Y_test, 10)
    return X_train, Y_train, X_test, Y_test

def preprocess_data_for_cnn(X_train, Y_train, X_test, Y_test):
    """
    为CNN网络预处理数据
    """
    X_train = X_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    X_test = X_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    Y_train = to_categorical(Y_train, 10)
    Y_test = to_categorical(Y_test, 10)
    return X_train, Y_train, X_test, Y_test

def create_data_augmentation():
    """
    创建数据增强生成器
    注意：手写数字不应该水平翻转
    """
    datagen = ImageDataGenerator(
        rotation_range=7,          # 温和旋转
        width_shift_range=0.08,    # 温和水平平移
        height_shift_range=0.08,   # 温和垂直平移
        zoom_range=[0.9, 1.1],     # 温和缩放
        shear_range=0.0,           # 不使用错切
        fill_mode='nearest'        # 避免黑色边框
    )
    return datagen

def plot_training_history(history, model_name, save_path='results'):
    """
    绘制训练历史曲线
    """
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # 绘制损失曲线
    ax1.plot(history.history['loss'], label='训练损失')
    if 'val_loss' in history.history:
        ax1.plot(history.history['val_loss'], label='验证损失')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title(f'{model_name} - 损失曲线')
    ax1.legend()
    ax1.grid(True)
    
    # 绘制准确率曲线
    ax2.plot(history.history['accuracy'], label='训练准确率')
    if 'val_accuracy' in history.history:
        ax2.plot(history.history['val_accuracy'], label='验证准确率')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title(f'{model_name} - 准确率曲线')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(f'{save_path}/{model_name}_training_history.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"训练历史图已保存到: {save_path}/{model_name}_training_history.png")

def plot_model_comparison(results, save_path='results'):
    """
    绘制多个模型的性能对比图
    results: list of dict, 每个dict包含 'name', 'accuracy', 'train_time', 'test_time'
    """
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    names = [r['name'] for r in results]
    accuracies = [r['accuracy'] for r in results]
    train_times = [r['train_time'] for r in results]
    test_times = [r['test_time'] for r in results]
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # 准确率对比
    axes[0].bar(names, accuracies, color='skyblue')
    axes[0].set_ylabel('准确率 (%)')
    axes[0].set_title('模型准确率对比')
    axes[0].set_ylim([min(accuracies) - 5, 100])
    for i, v in enumerate(accuracies):
        axes[0].text(i, v + 0.5, f'{v:.2f}%', ha='center', va='bottom')
    plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # 训练时间对比
    axes[1].bar(names, train_times, color='lightcoral')
    axes[1].set_ylabel('时间 (秒)')
    axes[1].set_title('训练时间对比')
    for i, v in enumerate(train_times):
        axes[1].text(i, v + max(train_times)*0.02, f'{v:.1f}s', ha='center', va='bottom')
    plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # 测试时间对比
    axes[2].bar(names, test_times, color='lightgreen')
    axes[2].set_ylabel('时间 (秒)')
    axes[2].set_title('测试时间对比')
    for i, v in enumerate(test_times):
        axes[2].text(i, v + max(test_times)*0.02, f'{v:.3f}s', ha='center', va='bottom')
    plt.setp(axes[2].xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    plt.savefig(f'{save_path}/model_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"模型对比图已保存到: {save_path}/model_comparison.png")

def load_custom_images(image_folder='custom_images'):
    """
    加载自定义手写数字图片
    图片应该是黑底白字，28x28像素
    """
    images = []
    labels = []
    
    if not os.path.exists(image_folder):
        print(f"警告: 文件夹 {image_folder} 不存在")
        return np.array([]), np.array([])
    
    for filename in sorted(os.listdir(image_folder)):
        if filename.endswith(('.png', '.jpg', '.jpeg')):
            # 从文件名中提取标签（假设文件名格式为 digit_X.png，其中X是数字）
            try:
                label = int(filename.split('_')[0])
                if 0 <= label <= 9:
                    img_path = os.path.join(image_folder, filename)
                    img = Image.open(img_path).convert('L')  # 转换为灰度图
                    img = img.resize((28, 28))  # 调整大小
                    img_array = np.array(img)
                    
                    # 如果是白底黑字，需要反转
                    if np.mean(img_array) > 127:
                        img_array = 255 - img_array
                    
                    images.append(img_array)
                    labels.append(label)
            except:
                print(f"跳过文件: {filename}")
    
    if len(images) > 0:
        images = np.array(images).reshape(-1, 28, 28, 1).astype('float32') / 255.0
        labels = np.array(labels)
        return images, labels
    else:
        return np.array([]), np.array([])

def predict_custom_images(model, images, labels):
    """
    对自定义图片进行预测并显示结果
    """
    if len(images) == 0:
        print("没有可预测的图片")
        return
    
    predictions = model.predict(images)
    predicted_labels = np.argmax(predictions, axis=1)
    
    print("\n自定义图片预测结果:")
    print("-" * 50)
    correct = 0
    for i, (true_label, pred_label, prob) in enumerate(zip(labels, predicted_labels, predictions)):
        is_correct = "✓" if true_label == pred_label else "✗"
        if true_label == pred_label:
            correct += 1
        print(f"图片 {i+1}: 真实={true_label}, 预测={pred_label}, 置信度={prob[pred_label]:.4f} {is_correct}")
    
    accuracy = correct / len(labels) * 100
    print("-" * 50)
    print(f"自定义图片准确率: {accuracy:.2f}% ({correct}/{len(labels)})")
    
    return accuracy

def save_model_summary(model, model_name, save_path='results'):
    """
    保存模型结构摘要到文件
    """
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    with open(f'{save_path}/{model_name}_summary.txt', 'w', encoding='utf-8') as f:
        model.summary(print_fn=lambda x: f.write(x + '\n'))
    print(f"模型结构已保存到: {save_path}/{model_name}_summary.txt")

def print_results_table(results):
    """
    打印结果对比表格
    """
    print("\n" + "="*80)
    print("模型性能对比表")
    print("="*80)
    print(f"{'模型名称':<15} {'准确率(%)':<12} {'训练时间(s)':<15} {'测试时间(s)':<15} {'参数量':<12}")
    print("-"*80)
    for r in results:
        print(f"{r['name']:<15} {r['accuracy']:<12.2f} {r['train_time']:<15.2f} {r['test_time']:<15.3f} {r.get('params', 'N/A'):<12}")
    print("="*80)