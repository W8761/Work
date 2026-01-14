"""
六模型对比实验：UNETR vs TransUNet vs CA-TransUNet vs Improved CA-TransUNet vs Swin-Unet (Baseline) vs Swin-Unet+CA (Improved)
使用7:2:1数据划分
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
from networks.unetr import UNETR
from networks.transunet import TransUNet
from networks.transunet_ca import CATransUNet
from networks.transunet_ca_improved import ImprovedCATransUNet
from networks.vision_transformer import SwinUnet
from networks.swin_unet_baseline import SwinUnetBaseline


class SixModelComparator:
    """六模型对比器"""
    
    def __init__(self, device='cpu'):
        self.device = device
        self.results = {
            'unetr': {'dice': [], 'iou': [], 'hd95': [], 'accuracy': [], 'sensitivity': [], 'specificity': []},
            'transunet': {'dice': [], 'iou': [], 'hd95': [], 'accuracy': [], 'sensitivity': [], 'specificity': []},
            'catransunet': {'dice': [], 'iou': [], 'hd95': [], 'accuracy': [], 'sensitivity': [], 'specificity': []},
            'catransunet_improved': {'dice': [], 'iou': [], 'hd95': [], 'accuracy': [], 'sensitivity': [], 'specificity': []},
            'baseline': {'dice': [], 'iou': [], 'hd95': [], 'accuracy': [], 'sensitivity': [], 'specificity': []},
            'improved': {'dice': [], 'iou': [], 'hd95': [], 'accuracy': [], 'sensitivity': [], 'specificity': []}
        }
    
    def calculate_metrics(self, pred, gt):
        """计算所有评估指标"""
        # 二值化
        pred_binary = (pred > 0.5).astype(np.uint8)
        gt_binary = (gt > 0.5).astype(np.uint8)
        
        # Dice Score
        if pred_binary.sum() > 0 and gt_binary.sum() > 0:
            intersection = np.logical_and(pred_binary, gt_binary).sum()
            dice = (2.0 * intersection) / (pred_binary.sum() + gt_binary.sum() + 1e-5)
            hd95 = 0.0  # HD95需要medpy，这里暂时设为0
        elif pred_binary.sum() > 0 and gt_binary.sum() == 0:
            dice, hd95 = 1.0, 0.0
        else:
            dice, hd95 = 0.0, 0.0
        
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
            'hd95': hd95,
            'accuracy': accuracy,
            'sensitivity': sensitivity,
            'specificity': specificity
        }
    
    def evaluate_model(self, model, test_loader, model_name='model'):
        """评估单个模型"""
        model.eval()
        all_metrics = {
            'dice': [], 'iou': [], 'hd95': [], 
            'accuracy': [], 'sensitivity': [], 'specificity': []
        }
        
        print(f"\n评估 {model_name}...")
        with torch.no_grad():
            for img, mask in tqdm(test_loader, desc=f"Evaluating {model_name}"):
                img, mask = img.to(self.device), mask.to(self.device)
                
                # 前向传播
                output = model(img)
                
                # 转换为概率
                if output.shape[1] == 1:
                    pred_prob = torch.sigmoid(output)
                else:
                    pred_prob = torch.softmax(output, dim=1)[:, 1:2]
                
                # 转换为numpy
                pred_np = pred_prob.squeeze().cpu().numpy()
                gt_np = mask.squeeze().cpu().numpy()
                
                # 计算指标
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
    
    def compare_six_models(self, unetr_model, transunet_model, catransunet_model, 
                           catransunet_improved_model, baseline_model, improved_model, test_loader):
        """对比六个模型"""
        print("\n" + "="*100)
        print("开始六模型对比实验")
        print("="*100)
        
        # 评估所有模型
        unetr_results = self.evaluate_model(unetr_model, test_loader, 'UNETR')
        transunet_results = self.evaluate_model(transunet_model, test_loader, 'TransUNet')
        catransunet_results = self.evaluate_model(catransunet_model, test_loader, 'CA-TransUNet')
        catransunet_improved_results = self.evaluate_model(catransunet_improved_model, test_loader, 'Improved CA-TransUNet')
        baseline_results = self.evaluate_model(baseline_model, test_loader, 'Swin-Unet (Baseline)')
        improved_results = self.evaluate_model(improved_model, test_loader, 'Swin-Unet+CA (Improved)')
        
        # 存储结果
        self.results['unetr'] = unetr_results
        self.results['transunet'] = transunet_results
        self.results['catransunet'] = catransunet_results
        self.results['catransunet_improved'] = catransunet_improved_results
        self.results['baseline'] = baseline_results
        self.results['improved'] = improved_results
        
        # 打印结果
        print("\n" + "="*100)
        print("六模型对比结果")
        print("="*100)
        
        metrics = ['dice', 'iou', 'accuracy', 'sensitivity', 'specificity']
        metric_labels = {
            'dice': 'Dice Score',
            'iou': 'IoU',
            'accuracy': 'Accuracy',
            'sensitivity': 'Sensitivity',
            'specificity': 'Specificity'
        }
        
        print(f"\n{'指标':<15} {'UNETR':<18} {'TransUNet':<18} {'CA-TransUNet':<18} {'Imp CA-TransUNet':<18} {'Swin-Unet':<18} {'Swin-Unet+CA':<18}")
        print("-" * 120)
        
        for metric in metrics:
            unetr_mean = unetr_results[metric]['mean']
            unetr_std = unetr_results[metric]['std']
            transunet_mean = transunet_results[metric]['mean']
            transunet_std = transunet_results[metric]['std']
            catransunet_mean = catransunet_results[metric]['mean']
            catransunet_std = catransunet_results[metric]['std']
            catransunet_improved_mean = catransunet_improved_results[metric]['mean']
            catransunet_improved_std = catransunet_improved_results[metric]['std']
            baseline_mean = baseline_results[metric]['mean']
            baseline_std = baseline_results[metric]['std']
            improved_mean = improved_results[metric]['mean']
            improved_std = improved_results[metric]['std']
            
            print(f"{metric_labels[metric]:<15} "
                  f"{unetr_mean:.4f}±{unetr_std:.4f}    "
                  f"{transunet_mean:.4f}±{transunet_std:.4f}    "
                  f"{catransunet_mean:.4f}±{catransunet_std:.4f}    "
                  f"{catransunet_improved_mean:.4f}±{catransunet_improved_std:.4f}    "
                  f"{baseline_mean:.4f}±{baseline_std:.4f}    "
                  f"{improved_mean:.4f}±{improved_std:.4f}")
        
        # 统计显著性检验（相对于Baseline和TransUNet）
        print("\n" + "="*100)
        print("统计显著性检验")
        print("="*100)
        print("\n相对于 TransUNet 的改进:")
        print(f"{'指标':<15} {'CA-TransUNet':<25} {'Imp CA-TransUNet':<25} {'Swin-Unet+CA':<25}")
        print("-" * 80)
        
        for metric in metrics:
            transunet_values = np.array(transunet_results[metric]['values'])
            catransunet_values = np.array(catransunet_results[metric]['values'])
            catransunet_improved_values = np.array(catransunet_improved_results[metric]['values'])
            improved_values = np.array(improved_results[metric]['values'])
            
            # CA-TransUNet vs TransUNet
            t_stat1, p_value1 = stats.ttest_rel(transunet_values, catransunet_values)
            sig1 = "***" if p_value1 < 0.001 else "**" if p_value1 < 0.01 else "*" if p_value1 < 0.05 else "ns"
            diff1 = catransunet_values.mean() - transunet_values.mean()
            
            # Improved CA-TransUNet vs TransUNet
            t_stat2, p_value2 = stats.ttest_rel(transunet_values, catransunet_improved_values)
            sig2 = "***" if p_value2 < 0.001 else "**" if p_value2 < 0.01 else "*" if p_value2 < 0.05 else "ns"
            diff2 = catransunet_improved_values.mean() - transunet_values.mean()
            
            # Swin-Unet+CA vs TransUNet
            t_stat3, p_value3 = stats.ttest_rel(transunet_values, improved_values)
            sig3 = "***" if p_value3 < 0.001 else "**" if p_value3 < 0.01 else "*" if p_value3 < 0.05 else "ns"
            diff3 = improved_values.mean() - transunet_values.mean()
            
            print(f"{metric_labels[metric]:<15} "
                  f"Δ={diff1:+.4f}, p={p_value1:.4f} {sig1:<3} | "
                  f"Δ={diff2:+.4f}, p={p_value2:.4f} {sig2:<3} | "
                  f"Δ={diff3:+.4f}, p={p_value3:.4f} {sig3:<3}")
        
        print("\n相对于 CA-TransUNet 的改进 (Improved CA-TransUNet):")
        print(f"{'指标':<15} {'改进量':<15} {'p值':<15} {'显著性':<10}")
        print("-" * 60)
        
        for metric in metrics:
            catransunet_values = np.array(catransunet_results[metric]['values'])
            catransunet_improved_values = np.array(catransunet_improved_results[metric]['values'])
            
            t_stat, p_value = stats.ttest_rel(catransunet_values, catransunet_improved_values)
            sig = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"
            diff = catransunet_improved_values.mean() - catransunet_values.mean()
            
            print(f"{metric_labels[metric]:<15} "
                  f"{diff:+.4f}        "
                  f"{p_value:.6f}      "
                  f"{sig}")
        
        return (unetr_results, transunet_results, catransunet_results, 
                catransunet_improved_results, baseline_results, improved_results)
    
    def plot_metrics_comparison(self, save_path='./comparison_results/six_models_comparison.png'):
        """绘制六模型指标对比图"""
        metrics_names = ['dice', 'iou', 'accuracy', 'sensitivity', 'specificity']
        metric_labels = {
            'dice': 'Dice Score',
            'iou': 'IoU',
            'accuracy': 'Accuracy',
            'sensitivity': 'Sensitivity',
            'specificity': 'Specificity'
        }
        
        fig, axes = plt.subplots(1, len(metrics_names), figsize=(32, 4))
        
        for idx, metric in enumerate(metrics_names):
            unetr_mean = self.results['unetr'][metric]['mean']
            unetr_std = self.results['unetr'][metric]['std']
            transunet_mean = self.results['transunet'][metric]['mean']
            transunet_std = self.results['transunet'][metric]['std']
            catransunet_mean = self.results['catransunet'][metric]['mean']
            catransunet_std = self.results['catransunet'][metric]['std']
            catransunet_improved_mean = self.results['catransunet_improved'][metric]['mean']
            catransunet_improved_std = self.results['catransunet_improved'][metric]['std']
            baseline_mean = self.results['baseline'][metric]['mean']
            baseline_std = self.results['baseline'][metric]['std']
            improved_mean = self.results['improved'][metric]['mean']
            improved_std = self.results['improved'][metric]['std']
            
            x = np.arange(1)
            width = 0.13
            
            axes[idx].bar(x - 2.5*width, unetr_mean, width, yerr=unetr_std, 
                         label='UNETR', alpha=0.8, color='lightgreen')
            axes[idx].bar(x - 1.5*width, transunet_mean, width, yerr=transunet_std, 
                         label='TransUNet', alpha=0.8, color='lightyellow')
            axes[idx].bar(x - 0.5*width, catransunet_mean, width, yerr=catransunet_std, 
                         label='CA-TransUNet', alpha=0.8, color='lightpink')
            axes[idx].bar(x + 0.5*width, catransunet_improved_mean, width, yerr=catransunet_improved_std, 
                         label='Imp CA-TransUNet', alpha=0.8, color='plum')
            axes[idx].bar(x + 1.5*width, baseline_mean, width, yerr=baseline_std, 
                         label='Swin-Unet', alpha=0.8, color='skyblue')
            axes[idx].bar(x + 2.5*width, improved_mean, width, yerr=improved_std, 
                         label='Swin-Unet+CA', alpha=0.8, color='lightcoral')
            
            axes[idx].set_ylabel('Score', fontsize=12)
            axes[idx].set_title(metric_labels[metric], fontsize=12)
            axes[idx].set_xticks([])
            axes[idx].legend(fontsize=7)
            axes[idx].grid(axis='y', alpha=0.3)
            
            # 添加数值标签
            axes[idx].text(x - 2.5*width, unetr_mean + unetr_std + 0.01, 
                          f'{unetr_mean:.3f}', ha='center', va='bottom', fontsize=6)
            axes[idx].text(x - 1.5*width, transunet_mean + transunet_std + 0.01, 
                          f'{transunet_mean:.3f}', ha='center', va='bottom', fontsize=6)
            axes[idx].text(x - 0.5*width, catransunet_mean + catransunet_std + 0.01, 
                          f'{catransunet_mean:.3f}', ha='center', va='bottom', fontsize=6)
            axes[idx].text(x + 0.5*width, catransunet_improved_mean + catransunet_improved_std + 0.01, 
                          f'{catransunet_improved_mean:.3f}', ha='center', va='bottom', fontsize=6)
            axes[idx].text(x + 1.5*width, baseline_mean + baseline_std + 0.01, 
                          f'{baseline_mean:.3f}', ha='center', va='bottom', fontsize=6)
            axes[idx].text(x + 2.5*width, improved_mean + improved_std + 0.01, 
                          f'{improved_mean:.3f}', ha='center', va='bottom', fontsize=6)
        
        plt.tight_layout()
        os.makedirs('./comparison_results', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n六模型指标对比图已保存至: {save_path}")
        plt.close()


def main():
    """主函数"""
    # 配置
    DEVICE = 'cpu'
    TEST_IMG = './data/test/images'
    TEST_MASK = './data/test/masks'
    UNETR_CKPT = './best_unetr.pth'
    TRANSUNET_CKPT = './best_transunet.pth'
    CATRANSUNET_CKPT = './best_catransunet.pth'
    CATRANSUNET_IMPROVED_CKPT = './best_catransunet_improved.pth'
    BASELINE_CKPT = './best_swin_baseline.pth'
    IMPROVED_CKPT = './best_swin_ca.pth'
    PRETRAINED_PATH = './pretrained_ckpt/swin_tiny_patch4_window7_224.pth'
    
    print(f"使用设备: {DEVICE}")
    print("数据划分: 7:2:1 (train:val:test)")
    
    # 加载测试数据
    print("\n加载测试数据...")
    test_dataset = MedicalDataset(TEST_IMG, TEST_MASK, mode='test')
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)
    
    # 初始化模型
    print("\n初始化模型...")
    
    # 1. UNETR模型
    unetr_model = UNETR(
        img_size=224,
        patch_size=16,
        in_channels=3,
        num_classes=1,
        embed_dim=384,
        depth=8,
        num_heads=6,
        mlp_ratio=4.0,
        dropout=0.1,
        feature_sizes=[96, 192, 384]
    ).to(DEVICE)
    
    # 2. TransUNet模型
    transunet_model = TransUNet(
        img_size=224,
        patch_size=16,
        in_channels=3,
        num_classes=1,
        embed_dim=384,
        depth=8,
        num_heads=6,
        mlp_ratio=4.0,
        dropout=0.1,
        decoder_channels=[128, 64, 32, 16]
    ).to(DEVICE)
    
    # 3. CA-TransUNet模型
    catransunet_model = CATransUNet(
        img_size=224,
        patch_size=16,
        in_channels=3,
        num_classes=1,
        embed_dim=384,
        depth=8,
        num_heads=6,
        mlp_ratio=4.0,
        dropout=0.1,
        decoder_channels=[128, 64, 32, 16],
        ca_reduction=32
    ).to(DEVICE)
    
    # 4. Improved CA-TransUNet模型（新增）
    catransunet_improved_model = ImprovedCATransUNet(
        img_size=224,
        patch_size=16,
        in_channels=3,
        num_classes=1,
        embed_dim=384,
        depth=8,
        num_heads=6,
        mlp_ratio=4.0,
        dropout=0.1,
        decoder_channels=[128, 64, 32, 16],
        ca_reduction=16
    ).to(DEVICE)
    
    # 5. Swin-Unet Baseline模型
    baseline_model = SwinUnetBaseline(
        img_size=224, patch_size=4, in_chans=3, num_classes=1,
        embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
        window_size=7
    ).to(DEVICE)
    
    # 6. Swin-Unet Improved模型
    improved_model = SwinUnet(
        img_size=224, patch_size=4, in_chans=3, num_classes=1,
        embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
        window_size=7
    ).to(DEVICE)
    
    # 加载模型权重
    print("\n加载模型权重...")
    
    if os.path.exists(UNETR_CKPT):
        unetr_model.load_state_dict(torch.load(UNETR_CKPT, map_location=DEVICE))
        print(f"✓ 已加载 UNETR 权重: {UNETR_CKPT}")
    else:
        print(f"⚠️  警告: 未找到 UNETR 模型权重 {UNETR_CKPT}")
    
    if os.path.exists(TRANSUNET_CKPT):
        transunet_model.load_state_dict(torch.load(TRANSUNET_CKPT, map_location=DEVICE))
        print(f"✓ 已加载 TransUNet 权重: {TRANSUNET_CKPT}")
    else:
        print(f"⚠️  警告: 未找到 TransUNet 模型权重 {TRANSUNET_CKPT}")
    
    if os.path.exists(CATRANSUNET_CKPT):
        catransunet_model.load_state_dict(torch.load(CATRANSUNET_CKPT, map_location=DEVICE))
        print(f"✓ 已加载 CA-TransUNet 权重: {CATRANSUNET_CKPT}")
    else:
        print(f"⚠️  警告: 未找到 CA-TransUNet 模型权重 {CATRANSUNET_CKPT}")
    
    if os.path.exists(CATRANSUNET_IMPROVED_CKPT):
        catransunet_improved_model.load_state_dict(torch.load(CATRANSUNET_IMPROVED_CKPT, map_location=DEVICE))
        print(f"✓ 已加载 Improved CA-TransUNet 权重: {CATRANSUNET_IMPROVED_CKPT}")
    else:
        print(f"⚠️  警告: 未找到 Improved CA-TransUNet 模型权重 {CATRANSUNET_IMPROVED_CKPT}")
        print("   请先运行 train_catransunet_improved.py 训练改进版模型")
    
    if os.path.exists(BASELINE_CKPT):
        baseline_model.load_state_dict(torch.load(BASELINE_CKPT, map_location=DEVICE))
        print(f"✓ 已加载 Swin-Unet Baseline 权重: {BASELINE_CKPT}")
    else:
        print(f"⚠️  警告: 未找到 Swin-Unet Baseline 模型权重 {BASELINE_CKPT}")
    
    if os.path.exists(IMPROVED_CKPT):
        improved_model.load_state_dict(torch.load(IMPROVED_CKPT, map_location=DEVICE))
        print(f"✓ 已加载 Swin-Unet+CA 权重: {IMPROVED_CKPT}")
    else:
        print(f"⚠️  警告: 未找到 Swin-Unet+CA 模型权重 {IMPROVED_CKPT}")
    
    # 创建对比器
    comparator = SixModelComparator(device=DEVICE)
    
    # 对比模型
    (unetr_results, transunet_results, catransunet_results, 
     catransunet_improved_results, baseline_results, improved_results) = \
        comparator.compare_six_models(
            unetr_model, transunet_model, catransunet_model,
            catransunet_improved_model, baseline_model, improved_model, test_loader
        )
    
    # 绘制对比图
    comparator.plot_metrics_comparison()
    
    print("\n" + "="*100)
    print("六模型对比实验完成！")
    print("="*100)


if __name__ == "__main__":
    main()

