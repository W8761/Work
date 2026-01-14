"""
消融实验：验证改进版 CA-TransUNet 各个改进点的有效性

实验设计：
1. Baseline: TransUNet（无CA）
2. Variant 1: 所有层都应用CA（原始CA-TransUNet）
3. Variant 2: 选择性CA（只在>=32通道层），但固定reduction=32，无残差
4. Variant 3: 选择性CA + 动态reduction，但无残差连接
5. Variant 4: 选择性CA + 动态reduction + 残差连接（完整改进版）
"""
import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from scipy import stats
from tqdm import tqdm

from dataset import MedicalDataset
from networks.transunet import TransUNet
from networks.transunet_ca_ablation import AblationCATransUNet


class AblationComparator:
    """消融实验对比器"""
    
    def __init__(self, device='cpu'):
        self.device = device
        self.results = {}
    
    def calculate_metrics(self, pred, gt):
        """计算所有评估指标"""
        pred_binary = (pred > 0.5).astype(np.uint8)
        gt_binary = (gt > 0.5).astype(np.uint8)
        
        # Dice Score
        if pred_binary.sum() > 0 and gt_binary.sum() > 0:
            intersection = np.logical_and(pred_binary, gt_binary).sum()
            dice = (2.0 * intersection) / (pred_binary.sum() + gt_binary.sum() + 1e-5)
        elif pred_binary.sum() > 0 and gt_binary.sum() == 0:
            dice = 1.0
        else:
            dice = 0.0
        
        # IoU
        intersection = np.logical_and(pred_binary, gt_binary).sum()
        union = np.logical_or(pred_binary, gt_binary).sum()
        iou = intersection / union if union > 0 else 0.0
        
        # Accuracy, Sensitivity, Specificity
        tp = np.logical_and(pred_binary == 1, gt_binary == 1).sum()
        tn = np.logical_and(pred_binary == 0, gt_binary == 0).sum()
        fp = np.logical_and(pred_binary == 1, gt_binary == 0).sum()
        fn = np.logical_and(pred_binary == 0, gt_binary == 1).sum()
        
        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        
        return {
            'dice': dice,
            'iou': iou,
            'accuracy': accuracy,
            'sensitivity': sensitivity,
            'specificity': specificity
        }
    
    def evaluate_model(self, model, test_loader, model_name='model'):
        """评估单个模型"""
        model.eval()
        all_metrics = {
            'dice': [], 'iou': [], 'accuracy': [], 'sensitivity': [], 'specificity': []
        }
        
        print(f"\n评估 {model_name}...")
        with torch.no_grad():
            for img, mask in tqdm(test_loader, desc=f"Evaluating {model_name}"):
                img, mask = img.to(self.device), mask.to(self.device)
                
                output = model(img)
                
                if output.shape[1] == 1:
                    pred_prob = torch.sigmoid(output)
                else:
                    pred_prob = torch.softmax(output, dim=1)[:, 1:2]
                
                pred_np = pred_prob.squeeze().cpu().numpy()
                gt_np = mask.squeeze().cpu().numpy()
                
                metrics = self.calculate_metrics(pred_np, gt_np)
                
                for key in all_metrics:
                    all_metrics[key].append(metrics[key])
        
        # 计算统计量
        stats_dict = {}
        for key in all_metrics:
            values = np.array(all_metrics[key])
            stats_dict[key] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'values': values.tolist()
            }
        
        return stats_dict
    
    def run_ablation_study(self, models_dict, test_loader):
        """运行消融实验"""
        print("\n" + "="*100)
        print("开始消融实验")
        print("="*100)
        
        # 评估所有变体
        results_dict = {}
        for name, model in models_dict.items():
            results_dict[name] = self.evaluate_model(model, test_loader, name)
        
        self.results = results_dict
        
        # 打印结果
        print("\n" + "="*100)
        print("消融实验结果")
        print("="*100)
        
        metrics = ['dice', 'iou', 'accuracy', 'sensitivity', 'specificity']
        metric_labels = {
            'dice': 'Dice Score',
            'iou': 'IoU',
            'accuracy': 'Accuracy',
            'sensitivity': 'Sensitivity',
            'specificity': 'Specificity'
        }
        
        # 打印表头
        print(f"\n{'指标':<15} ", end="")
        for name in models_dict.keys():
            print(f"{name:<25}", end="")
        print()
        print("-" * 140)
        
        # 打印每个指标的结果
        for metric in metrics:
            print(f"{metric_labels[metric]:<15} ", end="")
            for name in models_dict.keys():
                mean = results_dict[name][metric]['mean']
                std = results_dict[name][metric]['std']
                print(f"{mean:.4f}±{std:.4f}    ", end="")
            print()
        
        # 统计显著性检验（相对于Baseline）
        print("\n" + "="*100)
        print("统计显著性检验（相对于 Baseline: TransUNet）")
        print("="*100)
        print(f"{'指标':<15} {'Variant':<30} {'改进量(Δ)':<15} {'p值':<15} {'显著性':<10}")
        print("-" * 90)
        
        baseline_values = {m: np.array(results_dict['Baseline'][m]['values']) for m in metrics}
        
        for metric in metrics:
            for variant_name in models_dict.keys():
                if variant_name == 'Baseline':
                    continue
                
                variant_values = np.array(results_dict[variant_name][metric]['values'])
                t_stat, p_value = stats.ttest_rel(baseline_values[metric], variant_values)
                sig = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"
                diff = variant_values.mean() - baseline_values[metric].mean()
                
                print(f"{metric_labels[metric]:<15} {variant_name:<30} {diff:+.4f}        {p_value:.6f}      {sig}")
        
        # 逐步改进分析
        print("\n" + "="*100)
        print("逐步改进分析（相对于前一个变体）")
        print("="*100)
        
        variants_order = ['Baseline', 'Variant 1', 'Variant 2', 'Variant 3', 'Variant 4']
        variants_order = [v for v in variants_order if v in models_dict.keys()]
        
        for i in range(1, len(variants_order)):
            prev_name = variants_order[i-1]
            curr_name = variants_order[i]
            
            print(f"\n{curr_name} vs {prev_name}:")
            print(f"{'指标':<15} {'改进量(Δ)':<15} {'p值':<15} {'显著性':<10}")
            print("-" * 60)
            
            for metric in metrics:
                prev_values = np.array(results_dict[prev_name][metric]['values'])
                curr_values = np.array(results_dict[curr_name][metric]['values'])
                
                t_stat, p_value = stats.ttest_rel(prev_values, curr_values)
                sig = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"
                diff = curr_values.mean() - prev_values.mean()
                
                print(f"{metric_labels[metric]:<15} {diff:+.4f}        {p_value:.6f}      {sig}")
        
        return results_dict
    
    def plot_ablation_results(self, save_path='./comparison_results/ablation_study.png'):
        """绘制消融实验结果图"""
        metrics_names = ['dice', 'iou', 'accuracy', 'sensitivity', 'specificity']
        metric_labels = {
            'dice': 'Dice Score',
            'iou': 'IoU',
            'accuracy': 'Accuracy',
            'sensitivity': 'Sensitivity',
            'specificity': 'Specificity'
        }
        
        # 确定变体顺序
        variant_order = ['Baseline', 'Variant 1', 'Variant 2', 'Variant 3', 'Variant 4']
        variant_order = [v for v in variant_order if v in self.results.keys()]
        
        fig, axes = plt.subplots(1, len(metrics_names), figsize=(28, 4))
        
        colors = ['skyblue', 'lightcoral', 'lightgreen', 'lightyellow', 'plum']
        
        for idx, metric in enumerate(metrics_names):
            x = np.arange(len(variant_order))
            means = [self.results[v][metric]['mean'] for v in variant_order]
            stds = [self.results[v][metric]['std'] for v in variant_order]
            
            axes[idx].bar(x, means, yerr=stds, alpha=0.8, color=colors[:len(variant_order)], capsize=5)
            axes[idx].set_ylabel('Score', fontsize=12)
            axes[idx].set_title(metric_labels[metric], fontsize=12)
            axes[idx].set_xticks(x)
            axes[idx].set_xticklabels(variant_order, rotation=45, ha='right', fontsize=9)
            axes[idx].grid(axis='y', alpha=0.3)
            
            # 添加数值标签
            for i, (mean, std) in enumerate(zip(means, stds)):
                axes[idx].text(i, mean + std + 0.01, f'{mean:.3f}', 
                              ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        os.makedirs('./comparison_results', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n消融实验结果图已保存至: {save_path}")
        plt.close()


def main():
    """主函数"""
    DEVICE = 'cpu'
    TEST_IMG = './data/test/images'
    TEST_MASK = './data/test/masks'
    
    # 模型权重路径
    BASELINE_CKPT = './best_transunet.pth'
    VARIANT1_CKPT = './best_catransunet.pth'
    VARIANT2_CKPT = './best_catransunet_v2.pth'
    VARIANT3_CKPT = './best_catransunet_v3.pth'
    VARIANT4_CKPT = './best_catransunet_improved.pth'
    
    # 如果某些变体未训练，可以跳过（但会显示警告）
    SKIP_MISSING = True  # 设置为False时，如果缺少权重文件会直接退出
    
    print(f"使用设备: {DEVICE}")
    print("数据划分: 7:2:1 (train:val:test)")
    
    # 加载测试数据
    print("\n加载测试数据...")
    test_dataset = MedicalDataset(TEST_IMG, TEST_MASK, mode='test')
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)
    
    # 初始化所有变体模型
    print("\n初始化模型...")
    
    models_dict = {}
    
    # Baseline: TransUNet（无CA）
    models_dict['Baseline'] = TransUNet(
        img_size=224, patch_size=16, in_channels=3, num_classes=1,
        embed_dim=384, depth=8, num_heads=6, mlp_ratio=4.0, dropout=0.1,
        decoder_channels=[128, 64, 32, 16]
    ).to(DEVICE)
    
    # Variant 1: 所有层都应用CA（原始CA-TransUNet）
    models_dict['Variant 1'] = AblationCATransUNet(
        img_size=224, patch_size=16, in_channels=3, num_classes=1,
        embed_dim=384, depth=8, num_heads=6, mlp_ratio=4.0, dropout=0.1,
        decoder_channels=[128, 64, 32, 16], ca_reduction=32,
        use_ca=True, selective_ca=False, dynamic_reduction=False, residual_ca=False
    ).to(DEVICE)
    
    # Variant 2: 选择性CA（只在>=32通道层），但固定reduction=32，无残差
    models_dict['Variant 2'] = AblationCATransUNet(
        img_size=224, patch_size=16, in_channels=3, num_classes=1,
        embed_dim=384, depth=8, num_heads=6, mlp_ratio=4.0, dropout=0.1,
        decoder_channels=[128, 64, 32, 16], ca_reduction=32,
        use_ca=True, selective_ca=True, dynamic_reduction=False, residual_ca=False
    ).to(DEVICE)
    
    # Variant 3: 选择性CA + 动态reduction，但无残差连接
    models_dict['Variant 3'] = AblationCATransUNet(
        img_size=224, patch_size=16, in_channels=3, num_classes=1,
        embed_dim=384, depth=8, num_heads=6, mlp_ratio=4.0, dropout=0.1,
        decoder_channels=[128, 64, 32, 16], ca_reduction=32,
        use_ca=True, selective_ca=True, dynamic_reduction=True, residual_ca=False
    ).to(DEVICE)
    
    # Variant 4: 选择性CA + 动态reduction + 残差连接（完整改进版）
    models_dict['Variant 4'] = AblationCATransUNet(
        img_size=224, patch_size=16, in_channels=3, num_classes=1,
        embed_dim=384, depth=8, num_heads=6, mlp_ratio=4.0, dropout=0.1,
        decoder_channels=[128, 64, 32, 16], ca_reduction=16,
        use_ca=True, selective_ca=True, dynamic_reduction=True, residual_ca=True
    ).to(DEVICE)
    
    # 加载模型权重
    print("\n加载模型权重...")
    
    ckpt_mapping = {
        'Baseline': BASELINE_CKPT,
        'Variant 1': VARIANT1_CKPT,
        'Variant 2': VARIANT2_CKPT,
        'Variant 3': VARIANT3_CKPT,
        'Variant 4': VARIANT4_CKPT
    }
    
    missing_models = []
    for name, ckpt_path in ckpt_mapping.items():
        if os.path.exists(ckpt_path):
            models_dict[name].load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
            print(f"✓ 已加载 {name} 权重: {ckpt_path}")
        else:
            print(f"⚠️  警告: 未找到 {name} 模型权重 {ckpt_path}")
            if name != 'Baseline':
                print(f"   提示: 需要先训练 {name} 模型")
                missing_models.append(name)
    
    # 如果有关键模型缺失且不允许跳过，则退出
    if missing_models and not SKIP_MISSING:
        print(f"\n错误: 缺少以下模型的权重: {missing_models}")
        print("请先训练这些模型，或设置 SKIP_MISSING=True 跳过")
        return
    
    # 移除缺失的模型
    if missing_models:
        print(f"\n将从对比中移除以下模型: {missing_models}")
        for name in missing_models:
            del models_dict[name]
    
    # 创建对比器
    comparator = AblationComparator(device=DEVICE)
    
    # 运行消融实验
    results = comparator.run_ablation_study(models_dict, test_loader)
    
    # 绘制结果图
    comparator.plot_ablation_results()
    
    print("\n" + "="*100)
    print("消融实验完成！")
    print("="*100)
    
    # 打印实验设计说明
    print("\n实验设计说明:")
    print("="*100)
    print("Baseline: TransUNet（无CA）")
    print("Variant 1: 所有层都应用CA（原始CA-TransUNet）")
    print("Variant 2: 选择性CA（只在>=32通道层），但固定reduction=32，无残差")
    print("Variant 3: 选择性CA + 动态reduction，但无残差连接")
    print("Variant 4: 选择性CA + 动态reduction + 残差连接（完整改进版）")


if __name__ == "__main__":
    main()

