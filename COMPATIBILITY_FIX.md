# TensorFlow/Keras 兼容性修复说明

## 问题描述

在新版本的TensorFlow 2.x中，许多Keras的导入路径已经改变。旧的`keras`包已经被整合到`tensorflow.keras`中。

## 修复内容

### 已修复的文件

1. **utils.py**
   - `from keras.utils import np_utils` → `from tensorflow.keras.utils import to_categorical`
   - `from keras.preprocessing.image import ImageDataGenerator` → `from tensorflow.keras.preprocessing.image import ImageDataGenerator`
   - `np_utils.to_categorical()` → `to_categorical()`

2. **train_model.py**
   - `from keras.optimizers import ...` → `from tensorflow.keras.optimizers import ...`
   - `from keras.callbacks import ...` → `from tensorflow.keras.callbacks import ...`
   - `import keras` → `import tensorflow.keras as keras`
   - `from keras.models import Sequential` → `from tensorflow.keras.models import Sequential`
   - `from keras.layers import ...` → `from tensorflow.keras.layers import ...`

3. **data_augmentation_comparison.py**
   - `from keras.optimizers import Adam` → `from tensorflow.keras.optimizers import Adam`
   - `from keras.callbacks import ...` → `from tensorflow.keras.callbacks import ...`

4. **test_custom_images.py**
   - `from keras.models import load_model` → `from tensorflow.keras.models import load_model`

5. **visualize_results.py**
   - `from keras.models import load_model` → `from tensorflow.keras.models import load_model`
   - `from keras.utils import plot_model` → `from tensorflow.keras.utils import plot_model`

6. **models/lenet.py**
   - `from keras.models import Sequential` → `from tensorflow.keras.models import Sequential`
   - `from keras.layers import ...` → `from tensorflow.keras.layers import ...`

7. **models/alexnet.py**
   - `from keras.models import Sequential` → `from tensorflow.keras.models import Sequential`
   - `from keras.layers import ...` → `from tensorflow.keras.layers import ...`
   - `from keras.regularizers import l2` → `from tensorflow.keras.regularizers import l2`

8. **models/vgg16.py**
   - `from keras.models import Sequential` → `from tensorflow.keras.models import Sequential`
   - `from keras.layers import ...` → `from tensorflow.keras.layers import ...`

9. **models/googlenet.py**
   - `from keras.models import Model` → `from tensorflow.keras.models import Model`
   - `from keras.layers import ...` → `from tensorflow.keras.layers import ...`

## 保持不变的导入

以下导入在新版本中仍然有效，无需修改：

- `from keras.datasets import mnist` - 数据集加载仍然使用keras命名空间

## 版本要求

修复后的代码适用于：
- TensorFlow >= 2.0.0
- Python >= 3.7

## 测试

修复完成后，可以运行以下命令测试：

```bash
# 测试导入
python -c "from utils import load_mnist_data; print('导入成功')"

# 运行训练
python train_model.py

# 或运行完整实验
python main.py --full --quick
```

## 常见错误

### 错误1: ImportError: cannot import name 'np_utils'
**原因**: `np_utils`在新版本中已被移除  
**解决**: 使用`tensorflow.keras.utils.to_categorical`替代

### 错误2: ImportError: cannot import name 'ImageDataGenerator'
**原因**: 导入路径已改变  
**解决**: 使用`tensorflow.keras.preprocessing.image.ImageDataGenerator`

### 错误3: Module 'keras' has no attribute 'xxx'
**原因**: 需要使用`tensorflow.keras`而不是独立的`keras`  
**解决**: 将所有`keras`导入改为`tensorflow.keras`

## 更新日期

2026-01-03

## 注意事项

1. 如果您使用的是独立的Keras包（非TensorFlow集成版本），可能需要安装TensorFlow：
   ```bash
   pip install tensorflow>=2.0.0
   ```

2. 如果遇到其他兼容性问题，请确保所有依赖包都是最新版本：
   ```bash
   pip install --upgrade tensorflow keras numpy matplotlib
   ```

3. 某些旧的Keras功能在TensorFlow 2.x中可能已被弃用或移除，请参考官方文档进行相应调整。