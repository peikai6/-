"""
MobileNetV4-TFFA 验证模块
"""

import torch
import numpy as np
from sklearn.metrics import average_precision_score, accuracy_score

from data import create_dataloader


def validate(model, opt, val_loader=None):
    """
    验证模型
    
    Args:
        model: 模型
        opt: 配置对象
        val_loader: 预创建的DataLoader (可选, 避免重复创建)
    
    Returns:
        acc: 准确率
        ap: 平均精度
        r_acc: 真实图像准确率
        f_acc: 假图像准确率
        y_true: 真实标签
        y_pred: 预测概率
    """
    if val_loader is None:
        val_loader = create_dataloader(opt)
    
    was_training = model.training
    model.eval()
    
    with torch.no_grad():
        y_true, y_pred = [], []
        for img, label in val_loader:
            in_tens = img.cuda()
            y_pred.extend(model(in_tens).sigmoid().flatten().tolist())
            y_true.extend(label.flatten().tolist())
    
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    r_mask = y_true == 0
    f_mask = y_true == 1
    r_acc = accuracy_score(y_true[r_mask], y_pred[r_mask] > 0.5) if r_mask.any() else float('nan')
    f_acc = accuracy_score(y_true[f_mask], y_pred[f_mask] > 0.5) if f_mask.any() else float('nan')
    acc = accuracy_score(y_true, y_pred > 0.5)
    ap = average_precision_score(y_true, y_pred.reshape(-1, 1))
    
    if was_training:
        model.train()
    
    return acc, ap, r_acc, f_acc, y_true, y_pred


if __name__ == '__main__':
    from options.test_options import TestOptions
    from models import build_model_from_ckpt
    
    opt = TestOptions().parse(print_options=False)
    
    device = torch.device(f'cuda:{opt.gpu_ids[0]}' if len(opt.gpu_ids) > 0 else 'cpu')
    model = build_model_from_ckpt(
        opt.model_path, device,
        use_ema=getattr(opt, 'use_ema_weights', False)
    )
    model.eval()
    
    acc, avg_precision, r_acc, f_acc, y_true, y_pred = validate(model, opt)
    
    print("accuracy:", acc)
    print("average precision:", avg_precision)
    print("accuracy of real images:", r_acc)
    print("accuracy of fake images:", f_acc)
