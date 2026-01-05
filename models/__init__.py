"""
深度学习模型包
包含LeNet, AlexNet, VGG16, GoogLeNet等经典CNN模型的实现
"""

from .lenet import create_lenet, create_lenet_modern
from .alexnet import create_alexnet, create_alexnet_original_style
from .vgg16 import create_vgg16, create_vgg16_simplified
from .googlenet import create_googlenet, create_googlenet_simplified

__all__ = [
    'create_lenet',
    'create_lenet_modern',
    'create_alexnet',
    'create_alexnet_original_style',
    'create_vgg16',
    'create_vgg16_simplified',
    'create_googlenet',
    'create_googlenet_simplified'
]

__version__ = '1.0.0'