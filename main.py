"""
主实验运行脚本
整合所有实验功能，提供统一的入口
"""
import os
import sys
import argparse
import numpy as np

def print_banner():
    """打印欢迎横幅"""
    banner = """
    ╔═══════════════════════════════════════════════════════════════╗
    ║                                                               ║
    ║           深度学习模型初探 - MNIST手写数字识别实验              ║
    ║                                                               ║
    ║   实现模型: LeNet, AlexNet, VGG16, GoogLeNet, FullyConnected  ║
    ║                                                               ║
    ╚═══════════════════════════════════════════════════════════════╝
    """
    print(banner)

def run_full_experiment(quick_test=False):
    """
    运行完整实验流程
    
    参数:
        quick_test: 是否快速测试模式
    """
    print_banner()
    
    print("\n" + "="*80)
    print("开始完整实验流程")
    print("="*80)
    
    # 设置随机种子
    np.random.seed(42)
    
    # 步骤1: 训练所有模型
    print("\n【步骤 1/4】训练所有模型")
    print("-"*80)
    from train_model import train_all_models
    
    epochs = 5 if quick_test else 20
    results = train_all_models(epochs=epochs, batch_size=128, quick_test=quick_test)
    
    # 步骤2: 数据增强对比实验
    print("\n【步骤 2/4】数据增强对比实验")
    print("-"*80)
    from data_augmentation_comparison import run_augmentation_experiments
    
    aug_epochs = 10 if quick_test else 30
    aug_results = run_augmentation_experiments(epochs=aug_epochs, batch_size=128, quick_test=quick_test)
    
    # 步骤3: 生成可视化结果
    print("\n【步骤 3/4】生成可视化结果")
    print("-"*80)
    from visualize_results import visualize_all_results
    
    visualize_all_results()
    
    # 步骤4: 测试自定义图片（如果存在）
    print("\n【步骤 4/4】测试自定义图片")
    print("-"*80)
    if os.path.exists('custom_images'):
        from test_custom_images import test_all_models_on_custom_images
        test_all_models_on_custom_images('custom_images')
    else:
        print("未找到 custom_images 文件夹")
        print("跳过自定义图片测试")
        print("如需测试自定义图片，请创建 custom_images 文件夹并添加图片")
        print("参考 CUSTOM_IMAGES_GUIDE.md 了解如何准备图片")
    
    # 打印总结
    print("\n" + "="*80)
    print("实验完成!")
    print("="*80)
    print("\n实验结果保存位置:")
    print("  - 训练结果: results/")
    print("  - 模型文件: saved_models/")
    print("  - TensorBoard日志: logs/")
    print("  - 实验报告: results/EXPERIMENT_REPORT.md")
    print("\n查看TensorBoard可视化:")
    print("  tensorboard --logdir=./logs")
    print("\n" + "="*80)

def run_train_only(quick_test=False):
    """仅运行模型训练"""
    print_banner()
    print("\n运行模型训练...")
    
    from train_model import train_all_models
    epochs = 5 if quick_test else 20
    results = train_all_models(epochs=epochs, batch_size=128, quick_test=quick_test)
    
    print("\n模型训练完成!")

def run_augmentation_only(quick_test=False):
    """仅运行数据增强实验"""
    print_banner()
    print("\n运行数据增强对比实验...")
    
    from data_augmentation_comparison import run_augmentation_experiments
    epochs = 10 if quick_test else 30
    results = run_augmentation_experiments(epochs=epochs, batch_size=128, quick_test=quick_test)
    
    print("\n数据增强实验完成!")

def run_visualization_only():
    """仅运行可视化"""
    print_banner()
    print("\n生成可视化结果...")
    
    from visualize_results import visualize_all_results
    visualize_all_results()
    
    print("\n可视化完成!")

def run_custom_test():
    """仅运行自定义图片测试"""
    print_banner()
    print("\n测试自定义图片...")
    
    if not os.path.exists('custom_images'):
        print("错误: custom_images 文件夹不存在")
        print("请创建该文件夹并添加手写数字图片")
        print("参考 CUSTOM_IMAGES_GUIDE.md 了解如何准备图片")
        return
    
    from test_custom_images import test_all_models_on_custom_images
    test_all_models_on_custom_images('custom_images')
    
    print("\n自定义图片测试完成!")

def show_menu():
    """显示交互式菜单"""
    print_banner()
    
    menu = """
    请选择要执行的操作:
    
    1. 运行完整实验流程（训练+增强+可视化+测试）
    2. 仅训练所有模型
    3. 仅运行数据增强对比实验
    4. 仅生成可视化结果
    5. 仅测试自定义图片
    6. 快速测试模式（使用较少的epoch）
    7. 查看项目结构
    8. 退出
    
    """
    
    while True:
        print(menu)
        choice = input("请输入选项 (1-8): ").strip()
        
        if choice == '1':
            run_full_experiment(quick_test=False)
            break
        elif choice == '2':
            run_train_only(quick_test=False)
            break
        elif choice == '3':
            run_augmentation_only(quick_test=False)
            break
        elif choice == '4':
            run_visualization_only()
            break
        elif choice == '5':
            run_custom_test()
            break
        elif choice == '6':
            print("\n快速测试模式:")
            print("1. 完整实验（快速）")
            print("2. 仅训练（快速）")
            print("3. 仅数据增强（快速）")
            sub_choice = input("请选择 (1-3): ").strip()
            if sub_choice == '1':
                run_full_experiment(quick_test=True)
            elif sub_choice == '2':
                run_train_only(quick_test=True)
            elif sub_choice == '3':
                run_augmentation_only(quick_test=True)
            break
        elif choice == '7':
            show_project_structure()
        elif choice == '8':
            print("退出程序")
            break
        else:
            print("无效选项，请重新输入")

def show_project_structure():
    """显示项目结构"""
    structure = """
    项目结构:
    
    ├── models/                      # 模型定义
    │   ├── lenet.py                # LeNet-5模型
    │   ├── alexnet.py              # AlexNet模型
    │   ├── vgg16.py                # VGG16模型
    │   └── googlenet.py            # GoogLeNet模型
    │
    ├── utils.py                     # 工具函数
    ├── train_model.py              # 模型训练脚本
    ├── data_augmentation_comparison.py  # 数据增强对比
    ├── test_custom_images.py      # 自定义图片测试
    ├── visualize_results.py       # 结果可视化
    ├── main.py                     # 主程序入口
    │
    ├── results/                    # 实验结果
    │   ├── *.png                   # 各种图表
    │   ├── *_summary.txt          # 模型结构摘要
    │   └── EXPERIMENT_REPORT.md   # 实验报告
    │
    ├── saved_models/               # 保存的模型
    │   └── *_final.h5             # 训练好的模型
    │
    ├── logs/                       # TensorBoard日志
    │   └── */                      # 各模型的日志
    │
    └── custom_images/              # 自定义测试图片
        └── *.png                   # 手写数字图片
    
    """
    print(structure)

def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='深度学习模型初探 - MNIST手写数字识别实验',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  python main.py                    # 交互式菜单
  python main.py --full             # 运行完整实验
  python main.py --train            # 仅训练模型
  python main.py --augmentation     # 仅数据增强实验
  python main.py --visualize        # 仅生成可视化
  python main.py --test-custom      # 仅测试自定义图片
  python main.py --quick            # 快速测试模式
        """
    )
    
    parser.add_argument('--full', action='store_true',
                       help='运行完整实验流程')
    parser.add_argument('--train', action='store_true',
                       help='仅训练所有模型')
    parser.add_argument('--augmentation', action='store_true',
                       help='仅运行数据增强对比实验')
    parser.add_argument('--visualize', action='store_true',
                       help='仅生成可视化结果')
    parser.add_argument('--test-custom', action='store_true',
                       help='仅测试自定义图片')
    parser.add_argument('--quick', action='store_true',
                       help='快速测试模式（使用较少的epoch）')
    parser.add_argument('--menu', action='store_true',
                       help='显示交互式菜单')
    
    args = parser.parse_args()
    
    # 如果没有指定任何参数，显示菜单
    if not any([args.full, args.train, args.augmentation, 
                args.visualize, args.test_custom, args.menu]):
        show_menu()
        return
    
    # 根据参数执行相应操作
    if args.menu:
        show_menu()
    elif args.full:
        run_full_experiment(quick_test=args.quick)
    elif args.train:
        run_train_only(quick_test=args.quick)
    elif args.augmentation:
        run_augmentation_only(quick_test=args.quick)
    elif args.visualize:
        run_visualization_only()
    elif args.test_custom:
        run_custom_test()

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n程序被用户中断")
        sys.exit(0)
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)