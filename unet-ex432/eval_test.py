#!/usr/bin/env python3
"""
Post-training evaluation script for UNet on test set.
Loads best checkpoint and evaluates with comprehensive metrics and visualizations.
"""

import os
import argparse
import csv
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
from torchvision.utils import save_image, make_grid
from dataset import SegmentationDataset
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# Model definition (matching train_unet.py)
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.net(x)

class UNet(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.d1 = DoubleConv(1, 64)
        self.d2 = DoubleConv(64, 128)
        self.d3 = DoubleConv(128, 256)
        self.d4 = DoubleConv(256, 512)
        self.bottom = DoubleConv(512, 1024)
        self.u4 = DoubleConv(1024+512, 512)
        self.u3 = DoubleConv(512+256, 256)
        self.u2 = DoubleConv(256+128, 128)
        self.u1 = DoubleConv(128+64, 64)
        self.out = nn.Conv2d(64, n_classes, 1)
    def forward(self, x):
        c1 = self.d1(x); p1 = F.max_pool2d(c1, 2)
        c2 = self.d2(p1); p2 = F.max_pool2d(c2, 2)
        c3 = self.d3(p2); p3 = F.max_pool2d(c3, 2)
        c4 = self.d4(p3); p4 = F.max_pool2d(c4, 2)
        cb = self.bottom(p4)
        u4 = F.interpolate(cb, scale_factor=2, mode="bilinear", align_corners=True)
        u4 = self.u4(torch.cat([u4, c4], dim=1))
        u3 = F.interpolate(u4, scale_factor=2, mode="bilinear", align_corners=True)
        u3 = self.u3(torch.cat([u3, c3], dim=1))
        u2 = F.interpolate(u3, scale_factor=2, mode="bilinear", align_corners=True)
        u2 = self.u2(torch.cat([u2, c2], dim=1))
        u1 = F.interpolate(u2, scale_factor=2, mode="bilinear", align_corners=True)
        u1 = self.u1(torch.cat([u1, c1], dim=1))
        return self.out(u1)

@torch.no_grad()
def dice_per_class(logits, target_onehot, eps=1e-6):
    """Compute Dice coefficient per class."""
    probs = torch.softmax(logits, dim=1)
    pred_idx = probs.argmax(dim=1, keepdim=True)
    pred_onehot = torch.zeros_like(probs).scatter_(1, pred_idx, 1)
    dims = (0, 2, 3)
    intersect = (pred_onehot * target_onehot).sum(dim=dims)
    pred_area = pred_onehot.sum(dim=dims)
    tgt_area = target_onehot.sum(dim=dims)
    dice_c = (2 * intersect + eps) / (pred_area + tgt_area + eps)
    return dice_c

@torch.no_grad()
def iou_per_class(logits, target_onehot, eps=1e-6):
    """Compute IoU (Jaccard) per class."""
    probs = torch.softmax(logits, dim=1)
    pred_idx = probs.argmax(dim=1, keepdim=True)
    pred_onehot = torch.zeros_like(probs).scatter_(1, pred_idx, 1)
    dims = (0, 2, 3)
    intersect = (pred_onehot * target_onehot).sum(dim=dims)
    tgt_area = target_onehot.sum(dim=dims)
    union = pred_onehot.sum(dim=dims) + tgt_area - intersect
    iou_c = (intersect + eps) / (union + eps)
    return iou_c

def evaluate_test_set(data_root, img_size, batch_size, ckpt_path, out_dir, num_workers=4, num_qual=32):
    """Comprehensive test set evaluation."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    os.makedirs(out_dir, exist_ok=True)
    
    # Load test dataset
    test_ds = SegmentationDataset(data_root, "test", img_size)
    test_dl = DataLoader(test_ds, batch_size=batch_size, shuffle=False, 
                        num_workers=0, pin_memory=False)  # Avoid multiprocessing issues
    
    # Infer classes and load model
    xb0, yb0 = next(iter(test_dl))
    n_classes = yb0.shape[1]
    print(f"Number of classes: {n_classes}")
    print(f"Test set size: {len(test_ds)} images")
    
    model = UNet(n_classes).to(device).eval()
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    print(f"Loaded checkpoint: {ckpt_path}")
    
    # Evaluation
    all_preds = []
    all_targets = []
    per_class_dice_sum = torch.zeros(n_classes, device=device)
    per_class_iou_sum = torch.zeros(n_classes, device=device)
    total_samples = 0
    ce_loss = nn.CrossEntropyLoss(reduction="mean")
    total_ce_loss = 0.0
    
    # For qualitative visualization
    qual_inputs, qual_preds, qual_gts = [], [], []
    
    print("Evaluating on test set...")
    with torch.no_grad():
        for batch_idx, (xb, yb) in enumerate(test_dl):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            
            logits = model(xb)
            
            # Metrics
            dice_c = dice_per_class(logits, yb)
            iou_c = iou_per_class(logits, yb)
            per_class_dice_sum += dice_c * xb.size(0)
            per_class_iou_sum += iou_c * xb.size(0)
            
            ce_loss_batch = ce_loss(logits, yb.argmax(1))
            total_ce_loss += ce_loss_batch.item() * xb.size(0)
            
            # Collect predictions for confusion matrix
            pred_classes = logits.argmax(dim=1).cpu().numpy().flatten()
            target_classes = yb.argmax(dim=1).cpu().numpy().flatten()
            all_preds.extend(pred_classes)
            all_targets.extend(target_classes)
            
            total_samples += xb.size(0)
            
            # Collect samples for visualization
            if len(qual_inputs) < num_qual:
                # Convert to RGB for better visualization
                pred_idx = logits.softmax(dim=1).argmax(dim=1, keepdim=True).float()
                gt_idx = yb.argmax(dim=1, keepdim=True).float()
                
                # Normalize class indices to [0,1] range for visualization
                pred_vis = pred_idx / max(1, n_classes - 1)
                gt_vis = gt_idx / max(1, n_classes - 1)
                
                for i in range(min(xb.size(0), num_qual - len(qual_inputs))):
                    qual_inputs.append(xb[i:i+1].detach().cpu())
                    qual_preds.append(pred_vis[i:i+1].detach().cpu())
                    qual_gts.append(gt_vis[i:i+1].detach().cpu())
            
            if (batch_idx + 1) % 10 == 0:
                print(f"Processed {batch_idx + 1}/{len(test_dl)} batches")
    
    # Compute final metrics
    mean_dice_per_class = (per_class_dice_sum / total_samples).cpu().numpy()
    mean_iou_per_class = (per_class_iou_sum / total_samples).cpu().numpy()
    mean_dice = np.mean(mean_dice_per_class)
    mean_iou = np.mean(mean_iou_per_class)
    mean_ce_loss = total_ce_loss / total_samples
    
    print(f"\n=== TEST SET RESULTS ===")
    print(f"Mean Dice: {mean_dice:.4f}")
    print(f"Mean IoU: {mean_iou:.4f}")
    print(f"Mean CE Loss: {mean_ce_loss:.4f}")
    print(f"\nPer-class Dice:")
    for i, dice in enumerate(mean_dice_per_class):
        print(f"  Class {i}: {dice:.4f}")
    print(f"\nPer-class IoU:")
    for i, iou in enumerate(mean_iou_per_class):
        print(f"  Class {i}: {iou:.4f}")
    
    # Confusion Matrix
    cm = confusion_matrix(all_targets, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=[f'Class {i}' for i in range(n_classes)],
                yticklabels=[f'Class {i}' for i in range(n_classes)])
    plt.title('Confusion Matrix - Test Set')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'confusion_matrix_test.png'), dpi=200, bbox_inches='tight')
    plt.close()
    
    # Per-class metrics bar plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Dice scores
    ax1.bar(range(n_classes), mean_dice_per_class, color='skyblue', alpha=0.7)
    ax1.set_xlabel('Class')
    ax1.set_ylabel('Dice Score')
    ax1.set_title('Per-class Dice Scores (Test Set)')
    ax1.set_ylim(0, 1)
    for i, v in enumerate(mean_dice_per_class):
        ax1.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
    ax1.grid(True, alpha=0.3)
    
    # IoU scores
    ax2.bar(range(n_classes), mean_iou_per_class, color='lightcoral', alpha=0.7)
    ax2.set_xlabel('Class')
    ax2.set_ylabel('IoU Score')
    ax2.set_title('Per-class IoU Scores (Test Set)')
    ax2.set_ylim(0, 1)
    for i, v in enumerate(mean_iou_per_class):
        ax2.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'per_class_metrics_test.png'), dpi=200, bbox_inches='tight')
    plt.close()
    
    # Qualitative visualization
    if qual_inputs:
        x_cat = torch.cat(qual_inputs, dim=0)
        p_cat = torch.cat(qual_preds, dim=0)
        g_cat = torch.cat(qual_gts, dim=0)
        x_norm = (x_cat - x_cat.min()) / (x_cat.max() - x_cat.min() + 1e-8)
        # Use 8 columns for better visualization (3 groups: input, pred, gt)
        grid = make_grid(torch.cat([x_norm, p_cat, g_cat], dim=0), 
                        nrow=8, padding=2)
        save_image(grid, os.path.join(out_dir, 'test_qualitative.png'))
    
    # Save detailed results to CSV
    results_csv = os.path.join(out_dir, 'test_results.csv')
    with open(results_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Metric', 'Value'])
        writer.writerow(['Mean Dice', mean_dice])
        writer.writerow(['Mean IoU', mean_iou])
        writer.writerow(['Mean CE Loss', mean_ce_loss])
        writer.writerow(['Total Samples', total_samples])
        writer.writerow([])  # Empty row
        writer.writerow(['Class', 'Dice', 'IoU'])
        for i in range(n_classes):
            writer.writerow([f'Class {i}', mean_dice_per_class[i], mean_iou_per_class[i]])
    
    # Save classification report
    class_names = [f'Class {i}' for i in range(n_classes)]
    report = classification_report(all_targets, all_preds, target_names=class_names, output_dict=True)
    
    with open(os.path.join(out_dir, 'classification_report.txt'), 'w') as f:
        f.write("Classification Report - Test Set\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Overall Accuracy: {report['accuracy']:.4f}\n\n")
        f.write("Per-class metrics:\n")
        for class_name in class_names:
            if class_name in report:
                metrics = report[class_name]
                f.write(f"{class_name}:\n")
                f.write(f"  Precision: {metrics['precision']:.4f}\n")
                f.write(f"  Recall: {metrics['recall']:.4f}\n")
                f.write(f"  F1-score: {metrics['f1-score']:.4f}\n")
                f.write(f"  Support: {metrics['support']}\n\n")
    
    print(f"\nResults saved to: {out_dir}")
    print(f"- confusion_matrix_test.png")
    print(f"- per_class_metrics_test.png") 
    print(f"- test_qualitative.png")
    print(f"- test_results.csv")
    print(f"- classification_report.txt")

def main():
    parser = argparse.ArgumentParser(description="Evaluate UNet on test set")
    parser.add_argument("--data_root", type=str, default="/home/groups/comp3710/OASIS",
                       help="Path to dataset root")
    parser.add_argument("--img_size", type=int, default=128,
                       help="Image size")
    parser.add_argument("--batch_size", type=int, default=32,
                       help="Batch size for evaluation")
    parser.add_argument("--ckpt", type=str, default="ckpts/unet_best.pt",
                       help="Path to checkpoint")
    parser.add_argument("--out_dir", type=str, default="test_results",
                       help="Output directory for results")
    parser.add_argument("--num_workers", type=int, default=4,
                       help="Number of data loader workers")
    parser.add_argument("--num_qual", type=int, default=32,
                       help="Number of qualitative samples to visualize")
    
    args = parser.parse_args()
    
    evaluate_test_set(
        data_root=args.data_root,
        img_size=args.img_size,
        batch_size=args.batch_size,
        ckpt_path=args.ckpt,
        out_dir=args.out_dir,
        num_workers=args.num_workers,
        num_qual=args.num_qual
    )

if __name__ == "__main__":
    main()
