"""
GoogLeNet (Inception v1) 模型实现
GoogLeNet引入了Inception模块，通过并行的多尺度卷积来提取特征
针对MNIST数据集进行了适配
"""
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, AveragePooling2D
from tensorflow.keras.layers import Flatten, Dense, Dropout, Concatenate
from tensorflow.keras.layers import BatchNormalization, Activation

def inception_module(x, filters_1x1, filters_3x3_reduce, filters_3x3,
                     filters_5x5_reduce, filters_5x5, filters_pool_proj, name=None):
    """
    Inception模块
    
    参数:
        x: 输入张量
        filters_1x1: 1x1卷积的滤波器数量
        filters_3x3_reduce: 3x3卷积前的1x1降维卷积滤波器数量
        filters_3x3: 3x3卷积的滤波器数量
        filters_5x5_reduce: 5x5卷积前的1x1降维卷积滤波器数量
        filters_5x5: 5x5卷积的滤波器数量
        filters_pool_proj: 池化后的1x1卷积滤波器数量
        name: 模块名称
    
    返回:
        output: 输出张量
    """
    # 1x1卷积分支
    conv_1x1 = Conv2D(filters_1x1, (1, 1), padding='same', activation='relu',
                      name=f'{name}_1x1' if name else None)(x)
    
    # 3x3卷积分支（先1x1降维）
    conv_3x3 = Conv2D(filters_3x3_reduce, (1, 1), padding='same', activation='relu',
                      name=f'{name}_3x3_reduce' if name else None)(x)
    conv_3x3 = Conv2D(filters_3x3, (3, 3), padding='same', activation='relu',
                      name=f'{name}_3x3' if name else None)(conv_3x3)
    
    # 5x5卷积分支（先1x1降维）
    conv_5x5 = Conv2D(filters_5x5_reduce, (1, 1), padding='same', activation='relu',
                      name=f'{name}_5x5_reduce' if name else None)(x)
    conv_5x5 = Conv2D(filters_5x5, (5, 5), padding='same', activation='relu',
                      name=f'{name}_5x5' if name else None)(conv_5x5)
    
    # 池化分支
    pool_proj = MaxPooling2D((3, 3), strides=(1, 1), padding='same',
                             name=f'{name}_pool' if name else None)(x)
    pool_proj = Conv2D(filters_pool_proj, (1, 1), padding='same', activation='relu',
                       name=f'{name}_pool_proj' if name else None)(pool_proj)
    
    # 连接所有分支
    output = Concatenate(axis=-1, name=f'{name}_concat' if name else None)(
        [conv_1x1, conv_3x3, conv_5x5, pool_proj])
    
    return output

def create_googlenet(input_shape=(28, 28, 1), num_classes=10, use_dropout=True):
    """
    创建适配MNIST的GoogLeNet模型
    
    原始GoogLeNet针对224x224的ImageNet图像设计
    这里针对28x28的MNIST图像进行了简化和适配
    
    参数:
        input_shape: 输入图像形状
        num_classes: 分类数量
        use_dropout: 是否使用Dropout层
    
    返回:
        model: Keras模型
    """
    input_layer = Input(shape=input_shape, name='input')
    
    # 初始卷积层
    x = Conv2D(32, (3, 3), strides=(1, 1), padding='same', activation='relu',
               name='conv1')(input_layer)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2, 2), strides=(2, 2), padding='same', name='pool1')(x)
    
    x = Conv2D(64, (3, 3), strides=(1, 1), padding='same', activation='relu',
               name='conv2')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2, 2), strides=(2, 2), padding='same', name='pool2')(x)
    
    # Inception模块 3a
    x = inception_module(x, 
                        filters_1x1=32,
                        filters_3x3_reduce=48, filters_3x3=64,
                        filters_5x5_reduce=8, filters_5x5=16,
                        filters_pool_proj=16,
                        name='inception_3a')
    
    # Inception模块 3b
    x = inception_module(x,
                        filters_1x1=64,
                        filters_3x3_reduce=64, filters_3x3=96,
                        filters_5x5_reduce=16, filters_5x5=32,
                        filters_pool_proj=32,
                        name='inception_3b')
    
    x = MaxPooling2D((2, 2), strides=(2, 2), padding='same', name='pool3')(x)
    
    # Inception模块 4a
    x = inception_module(x,
                        filters_1x1=96,
                        filters_3x3_reduce=64, filters_3x3=128,
                        filters_5x5_reduce=16, filters_5x5=32,
                        filters_pool_proj=32,
                        name='inception_4a')
    
    # Inception模块 4b
    x = inception_module(x,
                        filters_1x1=128,
                        filters_3x3_reduce=96, filters_3x3=160,
                        filters_5x5_reduce=24, filters_5x5=48,
                        filters_pool_proj=48,
                        name='inception_4b')
    
    # 全局平均池化
    x = AveragePooling2D(pool_size=(3, 3), strides=(1, 1), name='avg_pool')(x)
    
    # 展平
    x = Flatten(name='flatten')(x)
    
    # Dropout
    if use_dropout:
        x = Dropout(0.4, name='dropout')(x)
    
    # 全连接层
    x = Dense(256, activation='relu', name='fc')(x)
    if use_dropout:
        x = Dropout(0.4)(x)
    
    # 输出层
    output = Dense(num_classes, activation='softmax', name='output')(x)
    
    # 创建模型
    model = Model(inputs=input_layer, outputs=output, name='GoogLeNet-MNIST')
    
    return model

def create_googlenet_simplified(input_shape=(28, 28, 1), num_classes=10):
    """
    创建简化版GoogLeNet模型
    
    参数:
        input_shape: 输入图像形状
        num_classes: 分类数量
    
    返回:
        model: Keras模型
    """
    input_layer = Input(shape=input_shape)
    
    # 初始层
    x = Conv2D(32, (3, 3), padding='same', activation='relu')(input_layer)
    x = MaxPooling2D((2, 2), strides=(2, 2))(x)
    
    # Inception模块 1
    x = inception_module(x,
                        filters_1x1=16,
                        filters_3x3_reduce=24, filters_3x3=32,
                        filters_5x5_reduce=4, filters_5x5=8,
                        filters_pool_proj=8,
                        name='inception_1')
    
    x = MaxPooling2D((2, 2), strides=(2, 2))(x)
    
    # Inception模块 2
    x = inception_module(x,
                        filters_1x1=32,
                        filters_3x3_reduce=32, filters_3x3=48,
                        filters_5x5_reduce=8, filters_5x5=16,
                        filters_pool_proj=16,
                        name='inception_2')
    
    # 全局平均池化
    x = AveragePooling2D(pool_size=(3, 3))(x)
    x = Flatten()(x)
    
    # 输出层
    x = Dropout(0.4)(x)
    output = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=input_layer, outputs=output, name='GoogLeNet-Simplified')
    
    return model

if __name__ == '__main__':
    # 测试模型创建
    model = create_googlenet()
    model.summary()
    print("\n模型参数总数:", model.count_params())