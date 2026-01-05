"""
VGG16 模型实现
VGG16是由牛津大学Visual Geometry Group提出的深度卷积神经网络
特点是使用小的3x3卷积核堆叠，网络结构简单统一
针对MNIST数据集进行了适配
"""
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.layers import BatchNormalization

def create_vgg16(input_shape=(28, 28, 1), num_classes=10, use_dropout=True):
    """
    创建适配MNIST的VGG16模型
    
    原始VGG16针对224x224的ImageNet图像设计
    这里针对28x28的MNIST图像进行了调整，保持VGG的设计理念
    
    参数:
        input_shape: 输入图像形状
        num_classes: 分类数量
        use_dropout: 是否使用Dropout层
    
    返回:
        model: Keras模型
    """
    model = Sequential(name='VGG16-MNIST')
    
    # Block 1: 2个卷积层 + 池化
    model.add(Conv2D(filters=32, kernel_size=(3, 3), padding='same',
                     activation='relu', input_shape=input_shape, name='block1_conv1'))
    model.add(Conv2D(filters=32, kernel_size=(3, 3), padding='same',
                     activation='relu', name='block1_conv2'))
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2), name='block1_pool'))
    
    # Block 2: 2个卷积层 + 池化
    model.add(Conv2D(filters=64, kernel_size=(3, 3), padding='same',
                     activation='relu', name='block2_conv1'))
    model.add(Conv2D(filters=64, kernel_size=(3, 3), padding='same',
                     activation='relu', name='block2_conv2'))
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2), name='block2_pool'))
    
    # Block 3: 3个卷积层 + 池化
    model.add(Conv2D(filters=128, kernel_size=(3, 3), padding='same',
                     activation='relu', name='block3_conv1'))
    model.add(Conv2D(filters=128, kernel_size=(3, 3), padding='same',
                     activation='relu', name='block3_conv2'))
    model.add(Conv2D(filters=128, kernel_size=(3, 3), padding='same',
                     activation='relu', name='block3_conv3'))
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2), name='block3_pool'))
    
    # Block 4: 3个卷积层（MNIST图像较小，这里不再池化）
    model.add(Conv2D(filters=256, kernel_size=(3, 3), padding='same',
                     activation='relu', name='block4_conv1'))
    model.add(Conv2D(filters=256, kernel_size=(3, 3), padding='same',
                     activation='relu', name='block4_conv2'))
    model.add(Conv2D(filters=256, kernel_size=(3, 3), padding='same',
                     activation='relu', name='block4_conv3'))
    
    # Block 5: 3个卷积层（MNIST图像较小，这里不再池化）
    model.add(Conv2D(filters=256, kernel_size=(3, 3), padding='same',
                     activation='relu', name='block5_conv1'))
    model.add(Conv2D(filters=256, kernel_size=(3, 3), padding='same',
                     activation='relu', name='block5_conv2'))
    model.add(Conv2D(filters=256, kernel_size=(3, 3), padding='same',
                     activation='relu', name='block5_conv3'))
    
    # 展平层
    model.add(Flatten(name='flatten'))
    
    # 全连接层
    # 原始VGG16: 4096个神经元
    # MNIST适配: 512个神经元
    model.add(Dense(units=512, activation='relu', name='fc1'))
    if use_dropout:
        model.add(Dropout(0.5))
    
    # 原始VGG16: 4096个神经元
    # MNIST适配: 256个神经元
    model.add(Dense(units=256, activation='relu', name='fc2'))
    if use_dropout:
        model.add(Dropout(0.5))
    
    # 输出层
    model.add(Dense(units=num_classes, activation='softmax', name='predictions'))
    
    return model

def create_vgg16_simplified(input_shape=(28, 28, 1), num_classes=10, use_dropout=True):
    """
    创建简化版VGG16模型（适合MNIST的小图像）
    
    参数:
        input_shape: 输入图像形状
        num_classes: 分类数量
        use_dropout: 是否使用Dropout层
    
    返回:
        model: Keras模型
    """
    model = Sequential(name='VGG16-Simplified')
    
    # Block 1
    model.add(Conv2D(filters=32, kernel_size=(3, 3), padding='same',
                     activation='relu', input_shape=input_shape))
    model.add(Conv2D(filters=32, kernel_size=(3, 3), padding='same',
                     activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))
    model.add(BatchNormalization())
    
    # Block 2
    model.add(Conv2D(filters=64, kernel_size=(3, 3), padding='same',
                     activation='relu'))
    model.add(Conv2D(filters=64, kernel_size=(3, 3), padding='same',
                     activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))
    model.add(BatchNormalization())
    
    # Block 3
    model.add(Conv2D(filters=128, kernel_size=(3, 3), padding='same',
                     activation='relu'))
    model.add(Conv2D(filters=128, kernel_size=(3, 3), padding='same',
                     activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))
    model.add(BatchNormalization())
    
    # 展平层
    model.add(Flatten())
    
    # 全连接层
    model.add(Dense(units=256, activation='relu'))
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
    model = create_vgg16()
    model.summary()
    print("\n模型参数总数:", model.count_params())