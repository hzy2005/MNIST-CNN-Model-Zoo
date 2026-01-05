"""
模型训练和评估脚本
支持训练不同的CNN模型并评估性能
"""
import os
import time
import numpy as np
from tensorflow.keras.optimizers import SGD, Adam, RMSprop
from tensorflow.keras.callbacks import TensorBoard, ModelCheckpoint, EarlyStopping
import tensorflow.keras as keras

# Avoid TensorBoard path issues on Windows with non-ASCII directories.
def _get_log_root():
    temp_root = os.environ.get('TEMP') or os.environ.get('TMP') or r'C:\temp'
    return os.path.join(os.path.abspath(temp_root), 'deeplearning_logs')

# 导入模型
from models.lenet import create_lenet, create_lenet_modern
from models.alexnet import create_alexnet, create_alexnet_original_style
from models.vgg16 import create_vgg16, create_vgg16_simplified
from models.googlenet import create_googlenet, create_googlenet_simplified

# 导入工具函数
from utils import (load_mnist_data, preprocess_data_for_cnn, 
                   plot_training_history, save_model_summary,
                   preprocess_data_for_fc)

def train_model(model, model_name, X_train, Y_train, X_test, Y_test,
                epochs=20, batch_size=128, optimizer='adam', 
                loss='categorical_crossentropy', use_callbacks=True,
                validation_split=0.1, save_model=True):
    """
    训练模型
    
    参数:
        model: Keras模型
        model_name: 模型名称
        X_train, Y_train: 训练数据
        X_test, Y_test: 测试数据
        epochs: 训练轮数
        batch_size: 批大小
        optimizer: 优化器 ('sgd', 'adam', 'rmsprop')
        loss: 损失函数
        use_callbacks: 是否使用回调函数
        validation_split: 验证集比例
        save_model: 是否保存模型
    
    返回:
        results: 包含训练结果的字典
    """
    print(f"\n{'='*80}")
    print(f"开始训练模型: {model_name}")
    print(f"{'='*80}")
    
    # 创建结果目录
    os.makedirs('results', exist_ok=True)
    os.makedirs('saved_models', exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    
    # 配置优化器
    if optimizer == 'sgd':
        opt = SGD(learning_rate=0.01, momentum=0.9, nesterov=True)
    elif optimizer == 'adam':
        opt = Adam(learning_rate=0.001)
    elif optimizer == 'rmsprop':
        opt = RMSprop(learning_rate=0.001)
    else:
        opt = optimizer
    
    # 编译模型
    model.compile(optimizer=opt, loss=loss, metrics=['accuracy'])
    
    # 打印模型结构
    print("\n模型结构:")
    model.summary()
    save_model_summary(model, model_name)
    
    # 配置回调函数
    callbacks = []
    if use_callbacks:
        log_root = _get_log_root()
        os.makedirs(log_root, exist_ok=True)
        if os.path.exists(log_root) and not os.path.isdir(log_root):
            raise RuntimeError(f"{log_root} exists but is not a directory")
        log_dir = os.path.join(log_root, model_name)

        # TensorBoard回调
        tb_callback = TensorBoard(
            log_dir=log_dir,
            histogram_freq=0,
            write_graph=True,
            write_images=False,
            update_freq='epoch'
        )
        callbacks.append(tb_callback)
        
        # ModelCheckpoint回调
        checkpoint_callback = ModelCheckpoint(
            filepath=f'./saved_models/{model_name}_best.h5',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        )
        callbacks.append(checkpoint_callback)
        
        # EarlyStopping回调
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        )
        callbacks.append(early_stopping)
    
    # 训练模型
    print(f"\n开始训练...")
    print(f"训练参数: epochs={epochs}, batch_size={batch_size}, optimizer={optimizer}")
    print(f"训练样本数: {len(X_train)}, 验证样本数: {int(len(X_train)*validation_split)}")
    
    start_time = time.time()
    
    history = model.fit(
        X_train, Y_train,
        batch_size=batch_size,
        epochs=epochs,
        verbose=1,
        validation_split=validation_split,
        callbacks=callbacks if use_callbacks else None
    )
    
    train_time = time.time() - start_time
    
    print(f"\n训练完成! 用时: {train_time:.2f}秒")
    
    # 评估模型
    print(f"\n在测试集上评估模型...")
    start_time = time.time()
    test_loss, test_accuracy = model.evaluate(X_test, Y_test, batch_size=batch_size, verbose=0)
    test_time = time.time() - start_time
    
    print(f"测试损失: {test_loss:.4f}")
    print(f"测试准确率: {test_accuracy*100:.2f}%")
    print(f"测试用时: {test_time:.3f}秒")
    
    # 绘制训练历史
    plot_training_history(history, model_name)
    
    # 保存模型
    if save_model:
        model.save(f'./saved_models/{model_name}_final.h5')
        print(f"模型已保存到: ./saved_models/{model_name}_final.h5")
    
    # 返回结果
    results = {
        'name': model_name,
        'accuracy': test_accuracy * 100,
        'loss': test_loss,
        'train_time': train_time,
        'test_time': test_time,
        'params': model.count_params(),
        'history': history.history
    }
    
    return results

def create_fc_model(input_shape=(784,), num_classes=10, use_dropout=False):
    """
    创建全连接网络模型（用于对比）
    """
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Dropout
    
    model = Sequential(name='FullyConnected')
    model.add(Dense(units=512, input_dim=input_shape[0], activation='relu'))
    if use_dropout:
        model.add(Dropout(0.5))
    model.add(Dense(units=256, activation='relu'))
    if use_dropout:
        model.add(Dropout(0.5))
    model.add(Dense(units=128, activation='relu'))
    if use_dropout:
        model.add(Dropout(0.5))
    model.add(Dense(units=num_classes, activation='softmax'))
    
    return model

def train_all_models(epochs=20, batch_size=128, quick_test=False):
    """
    训练所有模型并比较性能
    
    参数:
        epochs: 训练轮数
        batch_size: 批大小
        quick_test: 是否快速测试（使用较少的epochs）
    
    返回:
        all_results: 所有模型的结果列表
    """
    if quick_test:
        epochs = 5
        print("\n*** 快速测试模式: 仅训练5个epoch ***\n")
    
    # 加载数据
    print("加载MNIST数据集...")
    (X_train, Y_train), (X_test, Y_test) = load_mnist_data()
    
    # 为CNN预处理数据
    X_train_cnn, Y_train_cat, X_test_cnn, Y_test_cat = preprocess_data_for_cnn(
        X_train, Y_train, X_test, Y_test)
    
    # 为全连接网络预处理数据
    X_train_fc, _, X_test_fc, _ = preprocess_data_for_fc(
        X_train, Y_train, X_test, Y_test)
    
    print(f"训练数据形状 (CNN): {X_train_cnn.shape}")
    print(f"测试数据形状 (CNN): {X_test_cnn.shape}")
    print(f"训练数据形状 (FC): {X_train_fc.shape}")
    
    all_results = []
    
    # 1. 训练全连接网络（用于对比）
    print("\n" + "="*80)
    print("1. 训练全连接网络 (Baseline)")
    print("="*80)
    fc_model = create_fc_model(use_dropout=True)
    fc_results = train_model(
        fc_model, 'FullyConnected',
        X_train_fc, Y_train_cat, X_test_fc, Y_test_cat,
        epochs=epochs, batch_size=batch_size
    )
    all_results.append(fc_results)
    
    # 2. 训练LeNet
    print("\n" + "="*80)
    print("2. 训练LeNet-5")
    print("="*80)
    lenet_model = create_lenet(use_dropout=True)
    lenet_results = train_model(
        lenet_model, 'LeNet-5',
        X_train_cnn, Y_train_cat, X_test_cnn, Y_test_cat,
        epochs=epochs, batch_size=batch_size
    )
    all_results.append(lenet_results)
    
    # 3. 训练AlexNet
    print("\n" + "="*80)
    print("3. 训练AlexNet")
    print("="*80)
    alexnet_model = create_alexnet(use_dropout=True)
    alexnet_results = train_model(
        alexnet_model, 'AlexNet',
        X_train_cnn, Y_train_cat, X_test_cnn, Y_test_cat,
        epochs=epochs, batch_size=batch_size
    )
    all_results.append(alexnet_results)
    
    # 4. 训练VGG16
    print("\n" + "="*80)
    print("4. 训练VGG16")
    print("="*80)
    vgg16_model = create_vgg16_simplified(use_dropout=True)  # 使用简化版以加快训练
    vgg16_results = train_model(
        vgg16_model, 'VGG16',
        X_train_cnn, Y_train_cat, X_test_cnn, Y_test_cat,
        epochs=epochs, batch_size=batch_size
    )
    all_results.append(vgg16_results)
    
    # 5. 训练GoogleNet
    print("\n" + "="*80)
    print("5. 训练GoogleNet")
    print("="*80)
    googlenet_model = create_googlenet(use_dropout=True)
    googlenet_results = train_model(
        googlenet_model, 'GoogLeNet',
        X_train_cnn, Y_train_cat, X_test_cnn, Y_test_cat,
        epochs=epochs, batch_size=batch_size
    )
    all_results.append(googlenet_results)
    
    return all_results

if __name__ == '__main__':
    # 设置随机种子以保证可重复性
    np.random.seed(42)
    
    # 训练所有模型
    results = train_all_models(epochs=20, batch_size=128, quick_test=False)
    
    # 打印结果对比
    from utils import print_results_table, plot_model_comparison
    print_results_table(results)
    plot_model_comparison(results)
    
    print("\n所有模型训练完成!")
    print("结果已保存到 results/ 目录")
    print("模型已保存到 saved_models/ 目录")
    print("TensorBoard日志已保存到 logs/ 目录")
    print("\n查看TensorBoard: tensorboard --logdir=./logs")
