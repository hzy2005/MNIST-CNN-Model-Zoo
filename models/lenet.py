"""
LeNet-5 模型实现
LeNet是最早的卷积神经网络之一，由Yann LeCun提出
适用于手写数字识别任务
"""
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.layers import AveragePooling2D, Activation

def create_lenet(input_shape=(28, 28, 1), num_classes=10, use_dropout=False):
    """
    创建LeNet-5模型
    
    参数:
        input_shape: 输入图像形状
        num_classes: 分类数量
        use_dropout: 是否使用Dropout层
    
    返回:
        model: Keras模型
    """
    model = Sequential(name='LeNet-5')
    
    # 第一层卷积 + 池化
    # C1: 卷积层，6个5x5的卷积核
    model.add(Conv2D(filters=6, kernel_size=(5, 5), strides=(1, 1), 
                     activation='relu', input_shape=input_shape, padding='same',
                     name='C1'))
    # S2: 池化层，2x2平均池化
    model.add(AveragePooling2D(pool_size=(2, 2), strides=(2, 2), name='S2'))
    
    # 第二层卷积 + 池化
    # C3: 卷积层，16个5x5的卷积核
    model.add(Conv2D(filters=16, kernel_size=(5, 5), strides=(1, 1), 
                     activation='relu', padding='valid', name='C3'))
    # S4: 池化层，2x2平均池化
    model.add(AveragePooling2D(pool_size=(2, 2), strides=(2, 2), name='S4'))
    
    # 展平层
    model.add(Flatten(name='Flatten'))
    
    # 全连接层
    # C5: 全连接层，120个神经元
    model.add(Dense(units=120, activation='relu', name='C5'))
    if use_dropout:
        model.add(Dropout(0.5))
    
    # F6: 全连接层，84个神经元
    model.add(Dense(units=84, activation='relu', name='F6'))
    if use_dropout:
        model.add(Dropout(0.5))
    
    # 输出层
    model.add(Dense(units=num_classes, activation='softmax', name='Output'))
    
    return model

def create_lenet_modern(input_shape=(28, 28, 1), num_classes=10, use_dropout=True):
    """
    创建现代化的LeNet模型（使用MaxPooling和Dropout）
    
    参数:
        input_shape: 输入图像形状
        num_classes: 分类数量
        use_dropout: 是否使用Dropout层
    
    返回:
        model: Keras模型
    """
    model = Sequential(name='LeNet-Modern')
    
    # 第一层卷积 + 池化
    model.add(Conv2D(filters=32, kernel_size=(5, 5), strides=(1, 1), 
                     activation='relu', input_shape=input_shape, padding='same'))
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))
    
    # 第二层卷积 + 池化
    model.add(Conv2D(filters=64, kernel_size=(5, 5), strides=(1, 1), 
                     activation='relu', padding='same'))
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))
    
    # 展平层
    model.add(Flatten())
    
    # 全连接层
    model.add(Dense(units=512, activation='relu'))
    if use_dropout:
        model.add(Dropout(0.5))
    
    model.add(Dense(units=128, activation='relu'))
    if use_dropout:
        model.add(Dropout(0.5))
    
    # 输出层
    model.add(Dense(units=num_classes, activation='softmax'))
    
    return model

if __name__ == '__main__':
    # 测试模型创建
    model = create_lenet()
    model.summary()
    print("\n模型参数总数:", model.count_params())