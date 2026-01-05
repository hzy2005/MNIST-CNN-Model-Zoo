# 快速开始指南

## 5分钟快速体验

### 步骤1: 安装依赖

```bash
pip install tensorflow keras numpy matplotlib pillow scikit-learn
```

### 步骤2: 运行快速测试

```bash
python main.py --full --quick
```

这将以快速模式运行完整实验（每个模型仅训练5个epoch）。

## 10分钟完整体验

### 步骤1: 安装所有依赖

```bash
pip install -r requirements.txt
```

### 步骤2: 运行交互式菜单

```bash
python main.py
```

选择选项1运行完整实验流程。

## 实验流程说明

### 完整实验包含以下步骤：

1. **模型训练** (约20-40分钟)
   - 训练5个模型：全连接网络、LeNet、AlexNet、VGG16、GoogLeNet
   - 每个模型训练20个epoch
   - 自动保存最佳模型

2. **数据增强对比** (约15-30分钟)
   - 对比使用和不使用数据增强的效果
   - 训练LeNet和AlexNet各30个epoch

3. **生成可视化** (约2-5分钟)
   - 生成模型架构图
   - 生成混淆矩阵
   - 生成预测样本可视化
   - 生成性能对比图表

4. **自定义图片测试** (可选)
   - 如果存在custom_images文件夹，将测试所有模型

## 单独运行各个实验

### 只训练模型

```bash
python train_model.py
```

### 只做数据增强对比

```bash
python data_augmentation_comparison.py
```

### 只生成可视化

```bash
python visualize_results.py --all
```

### 测试自定义图片

```bash
# 首先创建custom_images文件夹并添加图片
python test_custom_images.py --all
```

## 查看结果

### 1. 查看图表

所有图表保存在 `results/` 目录：
- `model_comparison.png` - 模型性能对比
- `*_training_history.png` - 训练历史曲线
- `confusion_matrices/` - 混淆矩阵
- `predictions/` - 预测样本

### 2. 查看TensorBoard

```bash
tensorboard --logdir=./logs
```

然后在浏览器打开 http://localhost:6006

### 3. 查看实验报告

```bash
cat results/EXPERIMENT_REPORT.md
```

## 自定义图片测试

### 准备图片

1. 创建 `custom_images` 文件夹
2. 准备黑底白字的手写数字图片
3. 命名格式：`数字_序号.png`

示例：
```
custom_images/
├── 0_1.png
├── 1_1.png
├── 2_1.png
...
└── 9_2.png
```

### 运行测试

```bash
python test_custom_images.py --all
```

## 常用命令速查

```bash
# 完整实验（快速模式）
python main.py --full --quick

# 完整实验（正常模式）
python main.py --full

# 只训练模型
python main.py --train

# 只做数据增强实验
python main.py --augmentation

# 只生成可视化
python main.py --visualize

# 只测试自定义图片
python main.py --test-custom

# 交互式菜单
python main.py

# 查看TensorBoard
tensorboard --logdir=./logs
```

## 预期结果

### 模型准确率（参考值）

- 全连接网络: ~97-98%
- LeNet-5: ~98-99%
- AlexNet: ~99%+
- VGG16: ~99%+
- GoogLeNet: ~99%+

### 训练时间（参考值，取决于硬件）

- 全连接网络: 1-2分钟
- LeNet-5: 2-3分钟
- AlexNet: 3-5分钟
- VGG16: 5-8分钟
- GoogLeNet: 4-6分钟

## 故障排除

### 问题1: 内存不足

**解决方案**：
- 使用快速测试模式：`--quick`
- 减小batch_size（修改train_model.py）
- 单独训练某个模型

### 问题2: 训练太慢

**解决方案**：
- 使用GPU版本的TensorFlow
- 减少训练的epoch数
- 使用快速测试模式

### 问题3: 导入错误

**解决方案**：
```bash
pip install --upgrade tensorflow keras
```

### 问题4: 自定义图片识别不准

**解决方案**：
- 确保图片是黑底白字
- 数字应该居中
- 参考MNIST样式绘制

## 下一步

1. 查看 [`README.md`](README.md) 了解详细信息
2. 查看 [`CUSTOM_IMAGES_GUIDE.md`](CUSTOM_IMAGES_GUIDE.md) 学习如何准备测试图片
3. 查看 `results/EXPERIMENT_REPORT.md` 了解实验结果
4. 尝试修改超参数进行实验

## 获取帮助

```bash
python main.py --help
python train_model.py --help
python test_custom_images.py --help
python visualize_results.py --help
```

---

**祝实验顺利！** 🚀