"""
使用方法:
    python test.py --model_path ./checkpoints/xxx/best_model.pth --dataroot ./data
    python test.py --model_path ./checkpoints/xxx/best_model.pth --single_image ./test.jpg

随机掩码测试 (检验局部检测能力):
    python test.py --model_path ./checkpoints/xxx/best_model.pth --use_random_mask --mask_type random_block

输出指标:
    - Accuracy (准确率)
    - Average Precision (平均精度)
    - Real/Fake 分类准确率
"""
import os
import sys
import time
import csv
import json
import copy
from PIL import Image

import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix

from options.test_options import TestOptions
from data.datasets import create_dataloader, get_test_transforms, RandomMaskGenerator
from models import MobileNetV4TFFA, build_model_from_ckpt, parse_opt_txt


def load_checkpoint(checkpoint_path, device, use_ema=False):
    """加载模型权重, 自动从checkpoint/opt.txt重建模型"""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f'模型文件不存在: {checkpoint_path}')
    
    model = build_model_from_ckpt(checkpoint_path, device, use_ema=use_ema)
    
    if use_ema:
        print(f'[模型] 已加载EMA权重: {checkpoint_path}')
    else:
        print(f'[模型] 已加载: {checkpoint_path}')
    
    return model


def predict_single_image(model, image_path, transform, device, opt):
    """预测单张图像"""
    model.eval()
    
    image = Image.open(image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(input_tensor)
        prob = torch.sigmoid(output.squeeze()).item()
    
    pred_label = 1 if prob > getattr(opt, 'threshold', 0.5) else 0
    pred_class = 'Fake' if pred_label == 1 else 'Real'
    
    print(f'\n[预测结果]')
    print(f'  图像: {image_path}')
    print(f'  预测概率: {prob:.4f}')
    print(f'  预测类别: {pred_class}')
    
    return prob, pred_label


def evaluate(model, test_loader, device, opt):
    """评估模型"""
    model.eval()
    
    all_labels = []
    all_probs = []
    all_preds = []
    
    mask_generator = None
    if getattr(opt, 'use_random_mask', False):
        mask_generator = RandomMaskGenerator(
            mask_type=opt.mask_type,
            mask_ratio=opt.mask_ratio,
            fill_value=opt.mask_fill_value,
            image_size=opt.image_size
        )
        print(f'\n[随机掩码] 类型={opt.mask_type}, 比例={opt.mask_ratio}')
    
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(test_loader):
            images = images.to(device)
            labels = labels.to(device)
            
            if mask_generator is not None:
                for _ in range(getattr(opt, 'num_mask_samples', 1)):
                    mask = mask_generator.generate_mask(images.size(0), device)
                    masked_images = mask_generator.apply_mask(images, mask)
                    
                    outputs = model(masked_images)
                    probs = torch.sigmoid(outputs).flatten()
                    
                    all_labels.extend(labels.cpu().flatten().tolist())
                    all_probs.extend(probs.cpu().flatten().tolist())
                    all_preds.extend((probs > getattr(opt, 'threshold', 0.5)).long().cpu().flatten().tolist())
            else:
                outputs = model(images)
                probs = torch.sigmoid(outputs).flatten()
                
                all_labels.extend(labels.cpu().flatten().tolist())
                all_probs.extend(probs.cpu().flatten().tolist())
                all_preds.extend((probs > getattr(opt, 'threshold', 0.5)).long().cpu().flatten().tolist())
    
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    all_preds = np.array(all_preds)
    
    acc = accuracy_score(all_labels, all_preds)
    ap = average_precision_score(all_labels, all_probs.reshape(-1, 1))
    cm = confusion_matrix(all_labels, all_preds)
    
    real_mask = all_labels == 0
    fake_mask = all_labels == 1
    
    real_acc = accuracy_score(all_labels[real_mask], all_preds[real_mask]) if real_mask.sum() > 0 else 0
    fake_acc = accuracy_score(all_labels[fake_mask], all_preds[fake_mask]) if fake_mask.sum() > 0 else 0
    
    metrics = {
        'accuracy': acc * 100,
        'ap': ap * 100,
        'real_acc': real_acc * 100,
        'fake_acc': fake_acc * 100,
        'confusion_matrix': cm,
        'all_labels': all_labels,
        'all_probs': all_probs,
        'all_preds': all_preds
    }
    
    return metrics


def save_results(metrics, opt, save_dir):
    """保存测试结果"""
    os.makedirs(save_dir, exist_ok=True)
    
    results = {
        'accuracy': metrics['accuracy'],
        'average_precision': metrics['ap'],
        'real_accuracy': metrics['real_acc'],
        'fake_accuracy': metrics['fake_acc'],
        'confusion_matrix': metrics['confusion_matrix'].tolist()
    }
    
    if getattr(opt, 'use_random_mask', False):
        results['mask_type'] = opt.mask_type
        results['mask_ratio'] = opt.mask_ratio
    
    per_gen = metrics.get('per_generator', {})
    if per_gen:
        results['per_generator'] = {}
        for name, m in per_gen.items():
            results['per_generator'][name] = {
                'accuracy': m['accuracy'],
                'ap': m['ap'],
                'real_acc': m['real_acc'],
                'fake_acc': m['fake_acc']
            }
    
    if getattr(opt, 'save_predictions', True):
        if opt.output_format == 'json':
            save_path = os.path.join(save_dir, 'results.json')
            with open(save_path, 'w') as f:
                json.dump(results, f, indent=2)
        elif opt.output_format == 'csv':
            save_path = os.path.join(save_dir, 'results.csv')
            with open(save_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['Metric', 'Value'])
                for key, value in results.items():
                    if key != 'confusion_matrix':
                        writer.writerow([key, f'{value:.2f}' if isinstance(value, (int, float)) else value])
        else:
            save_path = os.path.join(save_dir, 'results.txt')
            with open(save_path, 'w') as f:
                for key, value in results.items():
                    if key != 'confusion_matrix':
                        if isinstance(value, (int, float)):
                            f.write(f'{key}: {value:.2f}\n')
                        else:
                            f.write(f'{key}: {value}\n')
        
        print(f'[结果] 已保存: {save_path}')
    
    return results


def print_results(metrics):
    """打印测试结果"""
    print('\n' + '=' * 60)
    print('测试结果')
    print('=' * 60)
    print(f'准确率 (Accuracy): {metrics["accuracy"]:.2f}%')
    print(f'平均精度 (AP): {metrics["ap"]:.2f}%')
    print(f'Real 准确率: {metrics["real_acc"]:.2f}%')
    print(f'Fake 准确率: {metrics["fake_acc"]:.2f}%')
    print(f'\n混淆矩阵:')
    print(metrics['confusion_matrix'])
    
    per_gen = metrics.get('per_generator', {})
    if per_gen:
        print(f'\n{"=" * 60}')
        print(f'{"生成器":<16} {"Acc":>8} {"AP":>8} {"Real":>8} {"Fake":>8}')
        print('-' * 60)
        for name, m in per_gen.items():
            print(f'{name:<16} {m["accuracy"]:>7.2f}% {m["ap"]:>7.2f}% {m["real_acc"]:>7.2f}% {m["fake_acc"]:>7.2f}%')
        print('-' * 60)
        accs = [m['accuracy'] for m in per_gen.values()]
        aps = [m['ap'] for m in per_gen.values()]
        print(f'{"平均":<16} {np.mean(accs):>7.2f}% {np.mean(aps):>7.2f}%')
    
    print('=' * 60)


def test(opt):
    """主测试函数"""
    if len(opt.gpu_ids) > 0:
        device = torch.device(f'cuda:{opt.gpu_ids[0]}')
    else:
        device = torch.device('cpu')
    print(f'\n[设备] 使用设备: {device}')
    
    model = load_checkpoint(opt.model_path, device, 
                            use_ema=getattr(opt, 'use_ema_weights', False))
    
    if getattr(opt, 'single_image', ''):
        transform = get_test_transforms(opt)
        predict_single_image(model, opt.single_image, transform, device, opt)
        return
    
    print('\n[数据] 正在加载测试数据...')
    opt.dataroot = '{}/{}/'.format(opt.dataroot.rstrip('/'), opt.test_split)
    
    per_gen_metrics = {}
    exclude = getattr(opt, 'exclude_generators', '')
    exclude_set = set(e.strip() for e in exclude.split(',') if e.strip()) if exclude else set()
    gen_dirs = sorted([d for d in os.listdir(opt.dataroot) 
                       if os.path.isdir(os.path.join(opt.dataroot, d)) and not d.startswith('.')
                       and d not in exclude_set])
    
    if len(gen_dirs) > 1:
        print(f'[数据] 检测到 {len(gen_dirs)} 个生成器测试集, 逐个评估...')
        start_time = time.time()
        for gen_name in gen_dirs:
            gen_dataroot = '{}/{}/'.format(opt.dataroot.rstrip('/'), gen_name)
            opt_copy = copy.deepcopy(opt)
            opt_copy.dataroot = gen_dataroot
            try:
                gen_loader = create_dataloader(opt_copy)
                gen_metrics = evaluate(model, gen_loader, device, opt)
                per_gen_metrics[gen_name] = gen_metrics
                print(f'  [{gen_name}] Acc={gen_metrics["accuracy"]:.2f}%  AP={gen_metrics["ap"]:.2f}%  '
                      f'Real={gen_metrics["real_acc"]:.2f}%  Fake={gen_metrics["fake_acc"]:.2f}%')
            except Exception as e:
                print(f'  [{gen_name}] 跳过: {e}')
        test_time = time.time() - start_time
        
        all_labels = np.concatenate([m['all_labels'] for m in per_gen_metrics.values()])
        all_probs = np.concatenate([m['all_probs'] for m in per_gen_metrics.values()])
        all_preds = np.concatenate([m['all_preds'] for m in per_gen_metrics.values()])
        
        acc = accuracy_score(all_labels, all_preds)
        ap = average_precision_score(all_labels, all_probs.reshape(-1, 1))
        cm = confusion_matrix(all_labels, all_preds)
        real_mask = all_labels == 0
        fake_mask = all_labels == 1
        real_acc = accuracy_score(all_labels[real_mask], all_preds[real_mask]) if real_mask.sum() > 0 else 0
        fake_acc = accuracy_score(all_labels[fake_mask], all_preds[fake_mask]) if fake_mask.sum() > 0 else 0
        
        metrics = {
            'accuracy': acc * 100,
            'ap': ap * 100,
            'real_acc': real_acc * 100,
            'fake_acc': fake_acc * 100,
            'confusion_matrix': cm,
            'per_generator': per_gen_metrics
        }
    else:
        test_loader = create_dataloader(opt)
        print('\n[测试] 开始评估...')
        start_time = time.time()
        metrics = evaluate(model, test_loader, device, opt)
        test_time = time.time() - start_time
        metrics['per_generator'] = per_gen_metrics
    print_results(metrics)
    print(f'\n测试时间: {test_time:.2f}s')
    
    save_dir = getattr(opt, 'results_dir', './test_results')
    save_results(metrics, opt, save_dir)


def main():
    opt = TestOptions().parse()
    test(opt)


if __name__ == '__main__':
    main()
