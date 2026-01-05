"""
AlexNet 模型实现
AlexNet是2012年ImageNet竞赛冠军，由Hinton和Alex Krizhevsky设计
针对MNIST数据集进行了适配（原始AlexNet用于224x224图像）
"""
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.layers import BatchNormalization, Activation
from tensorflow.keras.regularizers import l2

def create_alexnet(input_shape=(28, 28, 1), num_classes=10, use_dropout=True):
    """
    创建适配MNIST的AlexNet模型
    
    原始AlexNet针对224x224的ImageNet图像设计
    这里针对28x28的MNIST图像进行了调整
    
    参数:
        input_shape: 输入图像形状
        num_classes: 分类数量
        use_dropout: 是否使用Dropout层
    
    返回:
        model: Keras模型
    """
    model = Sequential(name='AlexNet-MNIST')
    
    # 第一层卷积 + 池化
    # 原始: 96个11x11卷积核，stride=4
    # MNIST适配: 32个5x5卷积核，stride=1
    model.add(Conv2D(filters=32, kernel_size=(5, 5), strides=(1, 1),
                     padding='same', activation='relu',
                     input_shape=input_shape, name='conv1'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2), name='pool1'))
    
    # 第二层卷积 + 池化
    # 原始: 256个5x5卷积核
    # MNIST适配: 64个3x3卷积核
    model.add(Conv2D(filters=64, kernel_size=(3, 3), strides=(1, 1),
                     padding='same', activation='relu', name='conv2'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2), name='pool2'))
    
    # 第三层卷积
    # 原始: 384个3x3卷积核
    # MNIST适配: 96个3x3卷积核
    model.add(Conv2D(filters=96, kernel_size=(3, 3), strides=(1, 1),
                     padding='same', activation='relu', name='conv3'))
    model.add(BatchNormalization())
    
    # 第四层卷积
    # 原始: 384个3x3卷积核
    # MNIST适配: 96个3x3卷积核
    model.add(Conv2D(filters=96, kernel_size=(3, 3), strides=(1, 1),
                     padding='same', activation='relu', name='conv4'))
    model.add(BatchNormalization())
    
    # 第五层卷积 + 池化
    # 原始: 256个3x3卷积核
    # MNIST适配: 64个3x3卷积核
    model.add(Conv2D(filters=64, kernel_size=(3, 3), strides=(1, 1),
                     padding='same', activation='relu', name='conv5'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2), name='pool3'))
    
    # 展平层
    model.add(Flatten(name='flatten'))
    
    # 全连接层
    # 原始: 4096个神经元
    # MNIST适配: 256个神经元
    model.add(Dense(units=256, activation='relu', name='fc1'))
    if use_dropout:
        model.add(Dropout(0.5))
    
    # 原始: 4096个神经元
    # MNIST适配: 128个神经元
    model.add(Dense(units=128, activation='relu', name='fc2'))
    if use_dropout:
        model.add(Dropout(0.5))
    
    # 输出层
    model.add(Dense(units=num_classes, activation='softmax', name='output'))
    
    return model

def create_alexnet_original_style(input_shape=(28, 28, 1), num_classes=10):
    """
    创建更接近原始AlexNet风格的模型（包含LRN等特性）
    
    参数:
        input_shape: 输入图像形状
        num_classes: 分类数量
    
    返回:
        model: Keras模型
    """
    model = Sequential(name='AlexNet-Original-Style')
    
    # Conv1 + ReLU + Pool + LRN
    model.add(Conv2D(filters=48, kernel_size=(5, 5), strides=(1, 1),
                     padding='same', activation='relu',
                     input_shape=input_shape,
                     kernel_regularizer=l2(0.0005)))
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))
    # 注意: Keras没有内置LRN，使用BatchNormalization代替
    model.add(BatchNormalization())
    
    # Conv2 + ReLU + Pool + LRN
    model.add(Conv2D(filters=128, kernel_size=(3, 3), strides=(1, 1),
                     padding='same', activation='relu',
                     kernel_regularizer=l2(0.0005)))
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))
    model.add(BatchNormalization())
    
    # Conv3 + ReLU
    model.add(Conv2D(filters=192, kernel_size=(3, 3), strides=(1, 1),
                     padding='same', activation='relu',
                     kernel_regularizer=l2(0.0005)))
    
    # Conv4 + ReLU
    model.add(Conv2D(filters=192, kernel_size=(3, 3), strides=(1, 1),
                     padding='same', activation='relu',
                     kernel_regularizer=l2(0.0005)))
    
    # Conv5 + ReLU + Pool
    model.add(Conv2D(filters=128, kernel_size=(3, 3), strides=(1, 1),
                     padding='same', activation='relu',
                     kernel_regularizer=l2(0.0005)))
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))
    
    # Flatten
    model.add(Flatten())
    
    # FC6 + ReLU + Dropout
    model.add(Dense(units=512, activation='relu',
                    kernel_regularizer=l2(0.0005)))
    model.add(Dropout(0.5))
    
    # FC7 + ReLU + Dropout
    model.add(Dense(units=256, activation='relu',
                    kernel_regularizer=l2(0.0005)))
    model.add(Dropout(0.5))
    
    # FC8 (Output)
    model.add(Dense(units=num_classes, activation='softmax'))
    
    return model

if __name__ == '__main__':
    # 测试模型创建
    model = create_alexnet()
    model.summary()
    print("\n模型参数总数:", model.count_params())