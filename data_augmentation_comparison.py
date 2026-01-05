"""
数据增强对比实验脚本
比较使用数据增强前后的模型性能
"""
import os
import time
import math
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.optimizers import Adam, SGD, RMSprop
from tensorflow.keras.callbacks import TensorBoard, EarlyStopping, ReduceLROnPlateau

# Avoid TensorBoard path issues on Windows with non-ASCII directories.
def _get_log_root():
    temp_root = os.environ.get('TEMP') or os.environ.get('TMP') or r'C:\temp'
    return os.path.join(os.path.abspath(temp_root), 'deeplearning_logs', 'augmentation')

# 导入模型
from models.lenet import create_lenet
from models.alexnet import create_alexnet
from models.vgg16 import create_vgg16_simplified
from models.googlenet import create_googlenet

# 导入工具函数
from utils import (load_mnist_data, preprocess_data_for_cnn, 
                   create_data_augmentation, plot_training_history)

def train_with_augmentation(model, model_name, X_train, Y_train, X_test, Y_test,
                           epochs=30, batch_size=128, use_augmentation=True, split_indices=None):
    """
    使用或不使用数据增强训练模型
    
    参数:
        model: Keras模型
        model_name: 模型名称
        X_train, Y_train: 训练数据
        X_test, Y_test: 测试数据
        epochs: 训练轮数
        batch_size: 批大小
        use_augmentation: 是否使用数据增强
    
    返回:
        results: 训练结果字典
    """
    aug_str = "with_augmentation" if use_augmentation else "without_augmentation"
    full_name = f"{model_name}_{aug_str}"
    
    print(f"\n{'='*80}")
    print(f"训练模型: {full_name}")
    print(f"{'='*80}")
    
    # Split train/val; do not augment validation
    if split_indices is None:
        split_indices = np.random.permutation(len(X_train))
    val_size = int(len(X_train) * 0.1)
    val_idx = split_indices[:val_size]
    train_idx = split_indices[val_size:]
    X_val, Y_val = X_train[val_idx], Y_train[val_idx]
    X_train_use, Y_train_use = X_train[train_idx], Y_train[train_idx]


    # 创建目录
    os.makedirs('results/augmentation', exist_ok=True)
    os.makedirs('saved_models', exist_ok=True)
    os.makedirs('logs/augmentation', exist_ok=True)
    
    # 编译模型
    model.compile(
        optimizer=Adam(learning_rate=0.0005),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # 配置回调函数
    log_root = _get_log_root()
    os.makedirs(log_root, exist_ok=True)
    if os.path.exists(log_root) and not os.path.isdir(log_root):
        raise RuntimeError(f"{log_root} exists but is not a directory")

    callbacks = [
        TensorBoard(
            log_dir=os.path.join(log_root, full_name),
            histogram_freq=0,
            write_graph=True
        ),
        EarlyStopping(
            monitor='val_accuracy',
            patience=6,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=2,
            min_lr=1e-5,
            verbose=1
        )
    ]
    
    # 训练模型
    start_time = time.time()
    
    if use_augmentation:
        # 使用数据增强
        print("使用数据增强训练...")
        datagen = create_data_augmentation()
        # datagen.fit(X_train_use)  # Not needed without featurewise statistics
        
        # 计算每个epoch的步数
        steps_per_epoch = math.ceil(len(X_train_use) / batch_size)
        print(f"steps_per_epoch={steps_per_epoch}, train_size={len(X_train_use)}, batch_size={batch_size}")
        
        history = model.fit(
            datagen.flow(X_train_use, Y_train_use, batch_size=batch_size),
            steps_per_epoch=steps_per_epoch,
            epochs=epochs,
            verbose=1,
            validation_data=(X_val, Y_val),
            callbacks=callbacks
        )
    else:
        # 不使用数据增强
        print("不使用数据增强训练...")
        history = model.fit(
            X_train_use, Y_train_use,
            batch_size=batch_size,
            epochs=epochs,
            verbose=1,
            validation_data=(X_val, Y_val),
            callbacks=callbacks
        )
    
    train_time = time.time() - start_time
    
    # 评估模型
    print(f"\n在测试集上评估...")
    start_time = time.time()
    test_loss, test_accuracy = model.evaluate(X_test, Y_test, batch_size=batch_size, verbose=0)
    test_time = time.time() - start_time
    
    print(f"测试损失: {test_loss:.4f}")
    print(f"测试准确率: {test_accuracy*100:.2f}%")
    print(f"训练用时: {train_time:.2f}秒")
    
    # 绘制训练历史
    plot_training_history(history, full_name, save_path='results/augmentation')
    # Save augmented model only
    if use_augmentation:
        model.save(f'./saved_models/{full_name}_final.h5')
        print(f"Model saved to: ./saved_models/{full_name}_final.h5")

    
    # 返回结果
    results = {
        'name': full_name,
        'model_type': model_name,
        'use_augmentation': use_augmentation,
        'accuracy': test_accuracy * 100,
        'loss': test_loss,
        'train_time': train_time,
        'test_time': test_time,
        'history': history.history,
        'best_val_accuracy': max(history.history.get('val_accuracy', [0])) * 100,
        'stopped_epoch': len(history.history.get('loss', []))
    }
    
    return results

def compare_augmentation_effects(model_creator, model_name, epochs=30, batch_size=128):
    """
    比较数据增强的效果
    
    参数:
        model_creator: 模型创建函数
        model_name: 模型名称
        epochs: 训练轮数
        batch_size: 批大小
    
    返回:
        results_without, results_with: 不使用和使用数据增强的结果
    """
    # 加载数据
    print("加载MNIST数据集...")
    (X_train, Y_train), (X_test, Y_test) = load_mnist_data()
    X_train, Y_train, X_test, Y_test = preprocess_data_for_cnn(
        X_train, Y_train, X_test, Y_test)
    split_indices = np.random.permutation(len(X_train))
    
    # 1. 不使用数据增强训练
    model_without = model_creator()
    results_without = train_with_augmentation(
        model_without, model_name, X_train, Y_train, X_test, Y_test,
        epochs=epochs, batch_size=batch_size, use_augmentation=False, split_indices=split_indices
    )
    
    # 2. 使用数据增强训练
    model_with = model_creator()
    results_with = train_with_augmentation(
        model_with, model_name, X_train, Y_train, X_test, Y_test,
        epochs=epochs, batch_size=batch_size, use_augmentation=True, split_indices=split_indices
    )
    
    return results_without, results_with

def plot_augmentation_comparison(results_list, save_path='results/augmentation'):
    """
    绘制数据增强效果对比图
    
    参数:
        results_list: 结果列表，每个元素是(results_without, results_with)元组
        save_path: 保存路径
    """
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    # 提取数据
    model_names = []
    acc_without = []
    acc_with = []
    time_without = []
    time_with = []
    
    for results_without, results_with in results_list:
        model_names.append(results_without['model_type'])
        acc_without.append(results_without['accuracy'])
        acc_with.append(results_with['accuracy'])
        time_without.append(results_without['train_time'])
        time_with.append(results_with['train_time'])
    
    # 创建对比图
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    x = np.arange(len(model_names))
    width = 0.35
    
    # 准确率对比
    bars1 = axes[0].bar(x - width/2, acc_without, width, label='无数据增强', color='skyblue')
    bars2 = axes[0].bar(x + width/2, acc_with, width, label='有数据增强', color='lightcoral')
    
    axes[0].set_xlabel('模型')
    axes[0].set_ylabel('准确率 (%)')
    axes[0].set_title('数据增强对模型准确率的影响')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(model_names)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 在柱状图上添加数值标签
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.2f}%',
                        ha='center', va='bottom', fontsize=9)
    
    # 训练时间对比
    bars3 = axes[1].bar(x - width/2, time_without, width, label='无数据增强', color='skyblue')
    bars4 = axes[1].bar(x + width/2, time_with, width, label='有数据增强', color='lightcoral')
    
    axes[1].set_xlabel('模型')
    axes[1].set_ylabel('训练时间 (秒)')
    axes[1].set_title('数据增强对模型训练时间的影响')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(model_names)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # 在柱状图上添加数值标签
    for bars in [bars3, bars4]:
        for bar in bars:
            height = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.1f}s',
                        ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(f'{save_path}/augmentation_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n数据增强对比图已保存到: {save_path}/augmentation_comparison.png")
    
    # 打印详细对比
    print("\n" + "="*80)
    print("数据增强效果对比")
    print("="*80)
    print(f"{'模型':<15} {'无增强准确率':<15} {'有增强准确率':<15} {'准确率提升':<15}")
    print("-"*80)
    for i, model_name in enumerate(model_names):
        improvement = acc_with[i] - acc_without[i]
        print(f"{model_name:<15} {acc_without[i]:<15.2f} {acc_with[i]:<15.2f} {improvement:+.2f}%")
    print("="*80)

def run_augmentation_experiments(epochs=30, batch_size=128, quick_test=False):
    """
    运行数据增强对比实验
    
    参数:
        epochs: 训练轮数
        batch_size: 批大小
        quick_test: 是否快速测试
    """
    if quick_test:
        epochs = 10
        print("\n*** 快速测试模式: 仅训练10个epoch ***\n")
    
    results_list = []
    
    # 1. LeNet数据增强对比
    print("\n" + "="*80)
    print("实验1: LeNet数据增强对比")
    print("="*80)
    lenet_results = compare_augmentation_effects(
        lambda: create_lenet(use_dropout=True),
        'LeNet',
        epochs=epochs,
        batch_size=batch_size
    )
    results_list.append(lenet_results)
    
    # 2. AlexNet数据增强对比
    print("\n" + "="*80)
    print("实验2: AlexNet数据增强对比")
    print("="*80)
    alexnet_results = compare_augmentation_effects(
        lambda: create_alexnet(use_dropout=True),
        'AlexNet',
        epochs=epochs,
        batch_size=batch_size
    )
    results_list.append(alexnet_results)

    # 3. VGG16 augmentation comparison
    print("\n" + "="*80)
    print("Experiment 3: VGG16 augmentation comparison")
    print("="*80)
    vgg_results = compare_augmentation_effects(
        lambda: create_vgg16_simplified(use_dropout=True),
        'VGG16',
        epochs=epochs,
        batch_size=batch_size
    )
    results_list.append(vgg_results)

    # 4. GoogLeNet augmentation comparison
    print("\n" + "="*80)
    print("Experiment 4: GoogLeNet augmentation comparison")
    print("="*80)
    googlenet_results = compare_augmentation_effects(
        lambda: create_googlenet(use_dropout=True),
        'GoogLeNet',
        epochs=epochs,
        batch_size=batch_size
    )
    results_list.append(googlenet_results)
    
    # 绘制对比图
    plot_augmentation_comparison(results_list)
    
    return results_list



def _train_with_settings(model_creator, model_name, loss, optimizer, epochs=20, batch_size=128, use_dropout=False):
    """
    Train with specified loss/optimizer/dropout for fair comparison (no augmentation).
    """
    print("\n" + "="*80)
    print(f"Settings experiment: {model_name} | loss={loss}, opt={optimizer}, dropout={use_dropout}")
    print("="*80)

    # Load data
    (X_train, Y_train), (X_test, Y_test) = load_mnist_data()
    X_train = X_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    X_test = X_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    if loss == 'categorical_crossentropy':
        from tensorflow.keras.utils import to_categorical
        Y_train = to_categorical(Y_train, 10)
        Y_test = to_categorical(Y_test, 10)
    # Split train/val
    val_size = int(len(X_train) * 0.1)
    indices = np.random.permutation(len(X_train))
    val_idx = indices[:val_size]
    train_idx = indices[val_size:]
    X_val, Y_val = X_train[val_idx], Y_train[val_idx]
    X_train_use, Y_train_use = X_train[train_idx], Y_train[train_idx]

    model = model_creator(use_dropout=use_dropout)
    model.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])

    callbacks = [
        EarlyStopping(
            monitor='val_accuracy',
            patience=6,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=2,
            min_lr=1e-5,
            verbose=1
        )
    ]

    start_time = time.time()
    history = model.fit(
        X_train_use, Y_train_use,
        batch_size=batch_size,
        epochs=epochs,
        verbose=1,
        validation_data=(X_val, Y_val),
        callbacks=callbacks
    )
    train_time = time.time() - start_time

    test_loss, test_accuracy = model.evaluate(X_test, Y_test, batch_size=batch_size, verbose=0)

    return {
        'name': model_name,
        'loss': loss,
        'optimizer': str(optimizer),
        'use_dropout': use_dropout,
        'accuracy': test_accuracy * 100,
        'train_time': train_time,
        'history': history.history,
        'best_val_accuracy': max(history.history.get('val_accuracy', [0])) * 100,
        'stopped_epoch': len(history.history.get('loss', []))
    }


def _plot_setting_comparison(title, labels, accuracies, train_times, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].bar(labels, accuracies, color='skyblue')
    axes[0].set_ylabel('准确率 (%)')
    axes[0].set_title(f'{title} - 准确率对比')
    axes[0].set_ylim([min(accuracies) - 5, 100])
    for i, v in enumerate(accuracies):
        axes[0].text(i, v + 0.5, f'{v:.2f}%', ha='center', va='bottom')
    plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=30, ha='right')

    axes[1].bar(labels, train_times, color='lightcoral')
    axes[1].set_ylabel('训练时间 (秒)')
    axes[1].set_title(f'{title} - 训练时间对比')
    for i, v in enumerate(train_times):
        axes[1].text(i, v + max(train_times)*0.02, f'{v:.1f}s', ha='center', va='bottom')
    plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=30, ha='right')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n{title} 对比图已保存到: {save_path}")


def run_loss_function_experiments(epochs=20, batch_size=128):
    results = []
    losses = ['categorical_crossentropy', 'sparse_categorical_crossentropy']
    for loss in losses:
        results.append(_train_with_settings(
            model_creator=create_lenet,
            model_name=f'LeNet_loss_{loss}',
            loss=loss,
            optimizer=Adam(learning_rate=0.0005),
            epochs=epochs,
            batch_size=batch_size,
            use_dropout=True
        ))

    labels = [r['loss'] for r in results]
    accuracies = [r['accuracy'] for r in results]
    train_times = [r['train_time'] for r in results]
    _plot_setting_comparison('\u4e0d\u540c\u635f\u5931\u51fd\u6570', labels, accuracies, train_times,
                             'results/augmentation/loss_comparison.png')

    return results


def run_optimizer_experiments(epochs=20, batch_size=128):
    results = []
    optimizers = [
        Adam(learning_rate=0.0005),
        SGD(learning_rate=0.01, momentum=0.9, nesterov=True),
        RMSprop(learning_rate=0.001)
    ]
    for opt in optimizers:
        results.append(_train_with_settings(
            model_creator=create_lenet,
            model_name=f'LeNet_opt_{opt.__class__.__name__}',
            loss='categorical_crossentropy',
            optimizer=opt,
            epochs=epochs,
            batch_size=batch_size,
            use_dropout=True
        ))

    labels = [r['optimizer'] for r in results]
    accuracies = [r['accuracy'] for r in results]
    train_times = [r['train_time'] for r in results]
    _plot_setting_comparison('\u4e0d\u540c\u4f18\u5316\u5668', labels, accuracies, train_times,
                             'results/augmentation/optimizer_comparison.png')

    return results


def run_dropout_experiments(epochs=20, batch_size=128):
    results = []
    for use_dropout in [False, True]:
        results.append(_train_with_settings(
            model_creator=create_lenet,
            model_name=f'LeNet_dropout_{use_dropout}',
            loss='categorical_crossentropy',
            optimizer=Adam(learning_rate=0.0005),
            epochs=epochs,
            batch_size=batch_size,
            use_dropout=use_dropout
        ))

    labels = ['no_dropout', 'dropout']
    accuracies = [r['accuracy'] for r in results]
    train_times = [r['train_time'] for r in results]
    _plot_setting_comparison('\u662f\u5426\u4f7f\u7528Dropout', labels, accuracies, train_times,
                             'results/augmentation/dropout_comparison.png')

    return results

if __name__ == '__main__':
    import random
    import tensorflow as tf
    random.seed(42)
    np.random.seed(42)
    tf.random.set_seed(42)
    # 设置随机种子
    
    # 运行数据增强对比实验
    results = run_augmentation_experiments(epochs=30, batch_size=128, quick_test=False)
    
    print("\n数据增强对比实验完成!")
    print("结果已保存到 results/augmentation/ 目录")
    print("TensorBoard日志已保存到 logs/augmentation/ 目录")
    # print("\n查看TensorBoard: tensorboard --logdir=./logs/augmentation")
    print(f"\n查看TensorBoard: tensorboard --logdir=\"{_get_log_root()}\"")

    # 运行损失函数/优化器/Dropout对比实验
    run_loss_function_experiments(epochs=20, batch_size=128)
    run_optimizer_experiments(epochs=20, batch_size=128)
    run_dropout_experiments(epochs=20, batch_size=128)
