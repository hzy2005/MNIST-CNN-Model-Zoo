"""
Visualization and performance analysis utilities.

Dependencies:
- tensorflow
- scikit-learn
- matplotlib
- pydot + graphviz (optional, for plot_model)

If plot_model fails, install graphviz and pydot:
  pip install pydot
  Windows: install Graphviz and add it to PATH
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    from tensorflow.keras.utils import plot_model, to_categorical
except Exception:
    tf = None
    load_model = None
    plot_model = None
    to_categorical = None

from sklearn.metrics import classification_report, confusion_matrix, f1_score

from utils import load_mnist_data, preprocess_data_for_cnn

# Chinese font setup
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False


@dataclass
class DataBundle:
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test_int: np.ndarray
    y_test_onehot: np.ndarray
    x_test_display: np.ndarray


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if tf is not None:
        tf.random.set_seed(seed)


def get_run_id(run_id: Optional[str]) -> str:
    if run_id:
        return run_id
    return datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _ensure_onehot(y: np.ndarray, num_classes: int = 10) -> np.ndarray:
    if y.ndim == 2 and y.shape[1] == num_classes:
        row_sums = y.sum(axis=1)
        # typical one-hot: sum==1; allow 0 for safety in edge cases
        if np.all((row_sums == 1) | (row_sums == 0)):
            return y.astype('float32', copy=False)

    if to_categorical is None:
        raise RuntimeError('to_categorical is unavailable; cannot convert labels to one-hot.')
    return to_categorical(y, num_classes).astype('float32', copy=False)



def load_data_for_model() -> DataBundle:
    (x_train, y_train), (x_test, y_test) = load_mnist_data()
    x_train_cnn, y_train_cnn, x_test_cnn, y_test_cnn = preprocess_data_for_cnn(
        x_train, y_train, x_test, y_test
    )
    y_train_cnn = _ensure_onehot(y_train_cnn)
    y_test_cnn = _ensure_onehot(y_test_cnn)
    # Keep original X_test for display (0-255 uint8 or original range).
    x_test_display = x_test
    return DataBundle(
        x_train=x_train_cnn,
        y_train=y_train_cnn,
        x_test=x_test_cnn,
        y_test_int=y_test,
        y_test_onehot=y_test_cnn,
        x_test_display=x_test_display,
    )


def get_model_input(x: np.ndarray, model) -> np.ndarray:
    input_shape = getattr(model, 'input_shape', None)
    if input_shape is None:
        x_out = x.astype('float32', copy=False)
        if x_out.max() > 1.5:
            x_out = x_out / 255.0
        return x_out

    # Expect input_shape like (None, 28, 28, 1) or (None, 784)
    if len(input_shape) == 2:
        x_out = x.reshape((x.shape[0], -1)).astype('float32', copy=False)
        if x_out.max() > 1.5:
            x_out = x_out / 255.0
        return x_out

    if len(input_shape) == 4:
        target_h, target_w, target_c = input_shape[1], input_shape[2], input_shape[3]
        x_out = x.astype('float32', copy=False)
        if x_out.ndim == 3:
            x_out = x_out[..., np.newaxis]

        if target_c == 3 and x_out.shape[-1] == 1:
            x_out = np.repeat(x_out, 3, axis=-1)
        elif target_c == 1 and x_out.shape[-1] == 3:
            x_out = np.mean(x_out, axis=-1, keepdims=True)

        if target_h is not None and target_w is not None:
            if x_out.shape[1] != target_h or x_out.shape[2] != target_w:
                if tf is None:
                    raise RuntimeError('tensorflow is unavailable; cannot resize inputs.')
                x_out = tf.image.resize(x_out, [target_h, target_w], method='bilinear').numpy()


        if x_out.max() > 1.5:
            x_out = x_out / 255.0
        return x_out.astype('float32', copy=False)

    x_out = x.astype('float32', copy=False)
    if x_out.max() > 1.5:
        x_out = x_out / 255.0
    return x_out


def save_plot(path: str) -> None:
    ensure_dir(os.path.dirname(path))
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_model_architectures(save_path: str) -> None:
    ensure_dir(save_path)

    from models.lenet import create_lenet
    from models.alexnet import create_alexnet
    from models.vgg16 import create_vgg16_simplified
    from models.googlenet import create_googlenet

    models = {
        'LeNet-5': create_lenet(),
        'AlexNet': create_alexnet(),
        'VGG16': create_vgg16_simplified(),
        'GoogLeNet': create_googlenet(),
    }

    print('生成模型架构图...')
    for name, model in models.items():
        out_file = os.path.join(save_path, f'{name}_architecture.png')
        try:
            if plot_model is None:
                raise RuntimeError('plot_model 不可用 (tensorflow 未正确安装)')
            plot_model(
                model,
                to_file=out_file,
                show_shapes=True,
                show_layer_names=True,
                rankdir='TB',
                expand_nested=True,
                dpi=150,
            )
            print(f'  {name} 架构图已保存')
        except Exception as exc:
            print(f'  {name} 架构图生成失败: {exc}')
            print('  提示: 安装 pydot + Graphviz 并确保 Graphviz 在 PATH 中。')
            # Fallback: save model summary
            summary_path = os.path.join(save_path, f'{name}_summary.txt')
            try:
                with open(summary_path, 'w', encoding='utf-8') as f:
                    model.summary(print_fn=lambda x: f.write(x + '\n'))
                print(f'  已保存 summary: {summary_path}')
            except Exception as summary_exc:
                print(f'  保存 summary 失败: {summary_exc}')


def _confusion_matrix_plot(cm: np.ndarray, title: str, save_path: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=range(10),
        yticklabels=range(10),
        title=title,
        ylabel='真实标签',
        xlabel='预测标签',
    )

    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')

    thresh = cm.max() / 2.0 if cm.size else 0
    fmt = 'd' if np.issubdtype(cm.dtype, np.integer) else '.2f'
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], fmt),
                ha='center',
                va='center',
                color='white' if cm[i, j] > thresh else 'black',
            )

    fig.tight_layout()
    save_plot(save_path)


def plot_confusion_matrix(
    model_path: str,
    model_name: str,
    save_path: str,
    x_test: np.ndarray,
    y_true: np.ndarray,
) -> None:
    ensure_dir(save_path)

    if load_model is None:
        raise RuntimeError('tensorflow 未正确安装，无法加载模型。')

    if not os.path.exists(model_path):
        raise FileNotFoundError(f'模型文件不存在: {model_path}')

    print(f'为 {model_name} 生成混淆矩阵...')
    model = load_model(model_path)


    x_test_input = get_model_input(x_test, model)
    preds = model.predict(x_test_input, verbose=0)
    y_pred = np.argmax(preds, axis=1)

    acc = float(np.mean(y_pred == y_true))
    macro_f1 = f1_score(y_true, y_pred, average='macro')
    weighted_f1 = f1_score(y_true, y_pred, average='weighted')

    cm_raw = confusion_matrix(y_true, y_pred)
    cm_norm = confusion_matrix(y_true, y_pred, normalize='true')

    title = (
        f'{model_name} - 混淆矩阵 | '
        f'acc={acc:.4f} macro_f1={macro_f1:.4f} weighted_f1={weighted_f1:.4f}'
    )

    _confusion_matrix_plot(
        cm_raw,
        title + ' (raw)',
        os.path.join(save_path, f'{model_name}_cm_raw.png'),
    )
    _confusion_matrix_plot(
        cm_norm,
        title + ' (norm)',
        os.path.join(save_path, f'{model_name}_cm_norm.png'),
    )

    report = classification_report(y_true, y_pred, output_dict=True)
    report_path = os.path.join(save_path, f'{model_name}_classification_report.json')
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f'  混淆矩阵已保存到: {save_path}')


def _get_topk(preds: np.ndarray, k: int = 3) -> List[Tuple[int, float]]:
    topk_idx = np.argsort(preds)[-k:][::-1]
    return [(int(i), float(preds[i])) for i in topk_idx]


def plot_sample_predictions(
    model_path: str,
    model_name: str,
    num_samples: int,
    save_path: str,
    pred_mode: str,
    x_test: np.ndarray,
    y_true: np.ndarray,
    x_test_display: np.ndarray,
) -> None:
    ensure_dir(save_path)

    if load_model is None:
        raise RuntimeError('tensorflow 未正确安装，无法加载模型。')

    if not os.path.exists(model_path):
        raise FileNotFoundError(f'模型文件不存在: {model_path}')

    print(f'为 {model_name} 生成预测样本可视化...')
    model = load_model(model_path)

    num_samples = min(num_samples, len(x_test))


    x_test_input = get_model_input(x_test, model)
    preds = model.predict(x_test_input, verbose=0)
    y_pred = np.argmax(preds, axis=1)

    if pred_mode == 'mistakes':
        mistake_idx = np.where(y_pred != y_true)[0]
        if len(mistake_idx) >= num_samples:
            indices = mistake_idx[:num_samples].tolist()
        else:
            correct_idx = np.where(y_pred == y_true)[0]
            remaining = num_samples - len(mistake_idx)
            if remaining > 0 and len(correct_idx) > 0:
                extra = np.random.choice(
                    correct_idx,
                    size=min(remaining, len(correct_idx)),
                    replace=False
                )
                indices = np.concatenate([mistake_idx, extra]).tolist()
            else:
                indices = mistake_idx.tolist()
    else:
        indices = np.random.choice(len(x_test), num_samples, replace=False).tolist()

    actual_samples = len(indices)
    n_cols = 5
    n_rows = (actual_samples + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2 * n_cols, 2 * n_rows))
    axes = np.array(axes).reshape(-1)

    for i, idx in enumerate(indices):
        ax = axes[i]
        ax.imshow(x_test_display[idx], cmap='gray')

        true_label = int(y_true[idx])
        pred_label = int(y_pred[idx])
        top3 = _get_topk(preds[idx], k=3)
        top3_str = ', '.join([f'{k}:{v:.2f}' for k, v in top3])

        if true_label == pred_label:
            color = 'green'
            prefix = 'OK'
        else:
            color = 'red'
            prefix = 'X'

        title = f'{prefix} T:{true_label} P:{pred_label}\nTop3 {top3_str}'
        ax.set_title(title, color=color, fontsize=8)
        ax.axis('off')

    for i in range(actual_samples, len(axes)):
        axes[i].axis('off')

    plt.suptitle(f'{model_name} - 预测样本 ({pred_mode})', fontsize=14, y=1.02)
    plt.tight_layout()
    save_plot(os.path.join(save_path, f'{model_name}_predictions.png'))
    print(f'  预测样本已保存到: {save_path}/{model_name}_predictions.png')


def compare_optimizer_performance(save_path: str) -> List[Dict[str, float]]:
    ensure_dir(save_path)
    print('\n比较不同优化器的性能...')

    if tf is None:
        raise RuntimeError('tensorflow 未正确安装，无法训练模型。')

    from models.lenet import create_lenet
    from train_model import train_model

    data = load_data_for_model()

    base_model = create_lenet(use_dropout=True)
    base_weights = base_model.get_weights()

    optimizers = ['sgd', 'adam', 'rmsprop']
    results = []

    for opt in optimizers:
        print(f'\n使用 {opt.upper()} 优化器训练...')
        model = create_lenet(use_dropout=True)
        model.set_weights(base_weights)
        result = train_model(
            model,
            f'LeNet_{opt}',
            data.x_train,
            data.y_train,
            data.x_test,
            data.y_test_onehot,
            epochs=15,
            batch_size=128,
            optimizer=opt,
            use_callbacks=False,
            save_model=False,
        )
        results.append(result)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    names = [r['name'].split('_')[1].upper() for r in results]
    accuracies = []
    for r in results:
        acc = r['accuracy']
        if acc <= 1:
            acc = acc * 100
        accuracies.append(acc)
    train_times = [r['train_time'] for r in results]

    bars1 = axes[0].bar(names, accuracies, color=['skyblue', 'lightcoral', 'lightgreen'])
    axes[0].set_ylabel('准确率 (%)')
    axes[0].set_title('不同优化器的准确率对比')
    axes[0].set_ylim([min(accuracies) - 2, 100])
    for bar in bars1:
        height = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2.0, height, f'{height:.2f}%',
                    ha='center', va='bottom')

    bars2 = axes[1].bar(names, train_times, color=['skyblue', 'lightcoral', 'lightgreen'])
    axes[1].set_ylabel('训练时间 (秒)')
    axes[1].set_title('不同优化器的训练时间对比')
    for bar in bars2:
        height = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2.0, height, f'{height:.1f}s',
                    ha='center', va='bottom')

    plt.tight_layout()
    save_plot(os.path.join(save_path, 'optimizer_comparison.png'))
    print(f'\n优化器对比图已保存到: {save_path}/optimizer_comparison.png')

    return results


def generate_comprehensive_report(save_path: str) -> None:
    ensure_dir(save_path)
    report = """
# 深度学习模型实验报告

## 实验概述

本实验实现并比较了多个经典的卷积神经网络模型在MNIST手写数字识别任务上的性能。
"""
    with open(os.path.join(save_path, 'EXPERIMENT_REPORT.md'), 'w', encoding='utf-8') as f:
        f.write(report)
    print(f'实验报告已保存到: {save_path}/EXPERIMENT_REPORT.md')


def visualize_all_results(run_root: str, pred_mode: str, num_samples: int, seed: int) -> None:
    print('\n' + '=' * 80)
    print('生成所有可视化结果')
    print('=' * 80)

    data = load_data_for_model()

    try:
        plot_model_architectures(os.path.join(run_root, 'architectures'))
    except Exception as exc:
        print(f'模型架构图生成失败: {exc}')

    models_dir = 'saved_models'
    if os.path.exists(models_dir):
        model_files = [f for f in os.listdir(models_dir) if f.endswith('_final.h5')]
        for model_file in model_files:
            model_path = os.path.join(models_dir, model_file)
            model_name = model_file.replace('_final.h5', '')

            try:
                plot_confusion_matrix(
                    model_path,
                    model_name,
                    os.path.join(run_root, 'confusion_matrices'),
                    data.x_test,
                    data.y_test_int,
                )
            except Exception as exc:
                print(f'{model_name} 混淆矩阵生成失败: {exc}')

            try:
                plot_sample_predictions(
                    model_path,
                    model_name,
                    num_samples,
                    os.path.join(run_root, 'predictions'),
                    pred_mode,
                    data.x_test,
                    data.y_test_int,
                    data.x_test_display,
                )
            except Exception as exc:
                print(f'{model_name} 预测样本生成失败: {exc}')

    generate_comprehensive_report(run_root)
    print('\n所有可视化结果生成完成!')


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='可视化实验结果')
    parser.add_argument('--all', action='store_true', help='生成所有可视化结果')
    parser.add_argument('--architectures', action='store_true', help='仅生成模型架构图')
    parser.add_argument('--confusion', action='store_true', help='仅生成混淆矩阵')
    parser.add_argument('--predictions', action='store_true', help='仅生成预测样本')
    parser.add_argument('--optimizer', action='store_true', help='比较优化器性能')
    parser.add_argument('--report', action='store_true', help='生成实验报告')

    parser.add_argument('--run_id', type=str, default=None,
                        help='运行ID (默认时间戳)')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--pred_mode', choices=['random', 'mistakes'], default='random',
                        help='预测样本选择模式')
    parser.add_argument('--num_samples', type=int, default=20, help='预测样本数量')

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    run_id = get_run_id(args.run_id)
    run_root = os.path.join('results', run_id)
    ensure_dir(run_root)

    set_global_seed(args.seed)

    if args.all or (not any([
        args.architectures,
        args.confusion,
        args.predictions,
        args.optimizer,
        args.report,
    ])):
        visualize_all_results(run_root, args.pred_mode, args.num_samples, args.seed)
        return

    data = load_data_for_model()

    if args.architectures:
        plot_model_architectures(os.path.join(run_root, 'architectures'))

    if args.confusion or args.predictions:
        models_dir = 'saved_models'
        if os.path.exists(models_dir):
            model_files = [f for f in os.listdir(models_dir) if f.endswith('_final.h5')]
            for model_file in model_files:
                model_path = os.path.join(models_dir, model_file)
                model_name = model_file.replace('_final.h5', '')
                if args.confusion:
                    plot_confusion_matrix(
                        model_path,
                        model_name,
                        os.path.join(run_root, 'confusion_matrices'),
                        data.x_test,
                        data.y_test_int,
                    )
                if args.predictions:
                    plot_sample_predictions(
                        model_path,
                        model_name,
                        args.num_samples,
                        os.path.join(run_root, 'predictions'),
                        args.pred_mode,
                        data.x_test,
                        data.y_test_int,
                        data.x_test_display,
                    )

    if args.optimizer:
        compare_optimizer_performance(os.path.join(run_root, 'optimizer_comparison'))

    if args.report:
        generate_comprehensive_report(run_root)


if __name__ == '__main__':
    main()
