"""
批量评估 checkpoint 目录下所有 .pth 文件并绘制 Acc/AP 趋势图

使用方法:
    # 基础评估
    python eval_epochs.py --ckpt_dir ./checkpoints/wavelet_only --dataroot ./dataset

    # 使用 EMA 权重
    python eval_epochs.py --ckpt_dir ./checkpoints/wavelet_only --dataroot ./dataset --use_ema_weights

    # 每5个epoch评估一次 (快速扫描)
    python eval_epochs.py --ckpt_dir ./checkpoints/wavelet_only --dataroot ./dataset --step 5

    # 排除部分生成器
    python eval_epochs.py --ckpt_dir ./checkpoints/wavelet_only --dataroot ./dataset --exclude_generators crn,imle,san

    # 高斯模糊扰动测试
    python eval_epochs.py --ckpt_dir ./checkpoints/wavelet_only --dataroot ./dataset --test_blur_sigma 1.0

    # JPEG压缩扰动测试
    python eval_epochs.py --ckpt_dir ./checkpoints/wavelet_only --dataroot ./dataset --test_jpeg_quality 75

    # 随机掩码测试
    python eval_epochs.py --ckpt_dir ./checkpoints/wavelet_only --dataroot ./dataset --use_random_mask --mask_type random_block --mask_ratio 0.3

输出:
    - ./results/{ckpt_dir_name}/eval_epochs.png  : Acc/AP 趋势图
    - ./results/{ckpt_dir_name}/eval_epochs.csv : 各 epoch 的详细指标
    - 控制台打印最优 epoch 信息
"""
import os
import sys
import csv
import time
import argparse

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, average_precision_score

from data import create_dataloader
from data.datasets import get_test_transforms, RandomMaskGenerator
from models import MobileNetV4TFFA, build_model_from_ckpt, parse_opt_txt


def parse_args():
    parser = argparse.ArgumentParser(description='批量评估 checkpoint 并绘制趋势图')

    parser.add_argument('--ckpt_dir', type=str, required=True,
                        help='checkpoint 目录路径 (包含 0.pth, 1.pth, ...)')
    parser.add_argument('--dataroot', type=str, required=True,
                        help='验证数据集根路径')
    parser.add_argument('--test_split', type=str, default='test',
                        help='测试集目录名 (默认test)')
    parser.add_argument('--use_ema_weights', action='store_true',
                        help='使用 EMA 权重评估')
    parser.add_argument('--step', type=int, default=1,
                        help='每隔几个 epoch 评估一次 (默认1; 设为5则只评估0,5,10,...)')
    parser.add_argument('--gpu_ids', type=str, default='0',
                        help='GPU ID (逗号分隔, 默认0)')

    parser.add_argument('--batch_size', type=int, default=64,
                        help='验证 batch size')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='数据加载线程数')
    parser.add_argument('--loadSize', type=int, default=256,
                        help='图像加载尺寸')
    parser.add_argument('--image_size', type=int, default=224,
                        help='图像裁剪尺寸')
    parser.add_argument('--no_resize', action='store_true',
                        help='不 resize')
    parser.add_argument('--no_crop', action='store_true',
                        help='不 crop')
    parser.add_argument('--no_flip', action='store_true',
                        help='不 flip')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='二分类阈值 (默认0.5)')

    parser.add_argument('--exclude_generators', type=str, default='',
                        help='排除的生成器 (逗号分隔, 如 crn,imle,san)')
    parser.add_argument('--test_jpeg_quality', type=int, default=None,
                        help='测试时JPEG压缩质量 (None=不启用, 如75)')
    parser.add_argument('--test_blur_sigma', type=float, default=None,
                        help='测试时GaussianBlur sigma (None=不启用, 如1.0)')

    parser.add_argument('--use_random_mask', action='store_true', default=False,
                        help='是否启用随机掩码测试')
    parser.add_argument('--mask_type', type=str, default='random_block',
                        choices=['random_block', 'center_block', 'random_pixel', 'checkerboard'],
                        help='掩码类型')
    parser.add_argument('--mask_ratio', type=float, default=0.3,
                        help='掩码比例 (0-1)')
    parser.add_argument('--mask_fill_value', type=str, default='mean',
                        choices=['mean', 'random', '0', '1'],
                        help='掩码填充值')
    parser.add_argument('--num_mask_samples', type=int, default=1,
                        help='每张图的掩码样本数')

    return parser.parse_args()


def evaluate_model(model, val_loader, device, args):
    model.eval()
    y_true, y_pred = [], []

    mask_generator = None
    if args.use_random_mask:
        mask_generator = RandomMaskGenerator(
            mask_type=args.mask_type,
            mask_ratio=args.mask_ratio,
            fill_value=args.mask_fill_value,
            image_size=args.image_size
        )

    with torch.no_grad():
        for img, label in val_loader:
            in_tens = img.to(device)

            if mask_generator is not None:
                for _ in range(args.num_mask_samples):
                    mask = mask_generator.generate_mask(in_tens.size(0), device)
                    masked = mask_generator.apply_mask(in_tens, mask)
                    y_pred.extend(model(masked).sigmoid().flatten().tolist())
                    y_true.extend(label.flatten().tolist())
            else:
                y_pred.extend(model(in_tens).sigmoid().flatten().tolist())
                y_true.extend(label.flatten().tolist())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    acc = accuracy_score(y_true, y_pred > args.threshold)
    ap = average_precision_score(y_true, y_pred.reshape(-1, 1))
    return acc, ap


def make_val_opt(args, dataroot=None):
    class Opt:
        pass
    opt = Opt()
    opt.dataroot = dataroot or args.dataroot
    opt.loadSize = args.loadSize
    opt.image_size = args.image_size
    opt.batch_size = args.batch_size
    opt.num_workers = args.num_workers
    opt.num_threads = args.num_workers
    opt.no_resize = args.no_resize
    opt.no_crop = args.no_crop
    opt.no_flip = args.no_flip
    opt.is_train = False
    opt.isTrain = False
    opt.serial_batches = True
    opt.class_bal = False
    opt.classes = ''
    opt.mode = 'binary'
    opt.test_blur_sigma = args.test_blur_sigma
    opt.test_jpeg_quality = args.test_jpeg_quality
    return opt


def plot_results(epochs, accs, aps, save_path, ckpt_dir_name, title_suffix=''):
    fig, ax1 = plt.subplots(figsize=(14, 6))

    color_acc = '#1f77b4'
    color_ap = '#d62728'

    ax1.set_xlabel('Epoch', fontsize=13)
    ax1.set_ylabel('Accuracy', color=color_acc, fontsize=13)
    line1, = ax1.plot(epochs, accs, color=color_acc, linewidth=2, marker='o', markersize=4, label='Accuracy')
    ax1.tick_params(axis='y', labelcolor=color_acc)
    acc_margin = max(0.01, (max(accs) - min(accs)) * 0.15)
    ax1.set_ylim(min(accs) - acc_margin, max(accs) + acc_margin)

    ax2 = ax1.twinx()
    ax2.set_ylabel('Average Precision', color=color_ap, fontsize=13)
    line2, = ax2.plot(epochs, aps, color=color_ap, linewidth=2, marker='s', markersize=4, label='AP')
    ax2.tick_params(axis='y', labelcolor=color_ap)
    ap_margin = max(0.01, (max(aps) - min(aps)) * 0.15)
    ax2.set_ylim(min(aps) - ap_margin, max(aps) + ap_margin)

    best_acc_idx = np.argmax(accs)
    best_ap_idx = np.argmax(aps)

    ax1.annotate(f'Best Acc: {accs[best_acc_idx]:.4f}\n(Epoch {epochs[best_acc_idx]})',
                 xy=(epochs[best_acc_idx], accs[best_acc_idx]),
                 xytext=(epochs[best_acc_idx], accs[best_acc_idx] + acc_margin * 0.6),
                 fontsize=10, color=color_acc, fontweight='bold',
                 arrowprops=dict(arrowstyle='->', color=color_acc, lw=1.5),
                 ha='center')

    ax2.annotate(f'Best AP: {aps[best_ap_idx]:.4f}\n(Epoch {epochs[best_ap_idx]})',
                 xy=(epochs[best_ap_idx], aps[best_ap_idx]),
                 xytext=(epochs[best_ap_idx], aps[best_ap_idx] - ap_margin * 0.8),
                 fontsize=10, color=color_ap, fontweight='bold',
                 arrowprops=dict(arrowstyle='->', color=color_ap, lw=1.5),
                 ha='center')

    ax1.axvline(x=epochs[best_acc_idx], color=color_acc, linestyle='--', alpha=0.3)
    ax1.axvline(x=epochs[best_ap_idx], color=color_ap, linestyle='--', alpha=0.3)

    lines = [line1, line2]
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='lower right', fontsize=11)

    title = f'Checkpoint Evaluation: {ckpt_dir_name}'
    if title_suffix:
        title += f'\n{title_suffix}'
    plt.title(title, fontsize=14, fontweight='bold')
    fig.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'[图表] 已保存: {save_path}')


def _eval_all_epochs(pth_files, ckpt_dir, val_loader, device, args):
    epochs, accs, aps = [], [], []
    total = len(pth_files)
    start_time = time.time()

    for i, pth_name in enumerate(pth_files):
        epoch_num = int(os.path.splitext(pth_name)[0])
        pth_path = os.path.join(ckpt_dir, pth_name)

        try:
            model = build_model_from_ckpt(pth_path, device, use_ema=args.use_ema_weights)
            acc, ap = evaluate_model(model, val_loader, device, args)
            del model
            torch.cuda.empty_cache()

            epochs.append(epoch_num)
            accs.append(acc)
            aps.append(ap)

            elapsed = time.time() - start_time
            eta = elapsed / (i + 1) * (total - i - 1)
            print(f'  [{i+1:>3}/{total}] Epoch {epoch_num:>3}  Acc={acc:.4f}  AP={ap:.4f}  '
                  f'({elapsed:.0f}s elapsed, ~{eta:.0f}s remaining)')
        except Exception as e:
            print(f'  [{i+1:>3}/{total}] Epoch {epoch_num:>3}  跳过: {e}')

    return epochs, accs, aps


def main():
    args = parse_args()

    str_ids = args.gpu_ids.split(',')
    gpu_ids = []
    for id_str in str_ids:
        id_val = int(id_str.strip())
        if id_val >= 0:
            gpu_ids.append(id_val)
    if len(gpu_ids) > 0:
        device = torch.device(f'cuda:{gpu_ids[0]}')
        torch.cuda.set_device(gpu_ids[0])
    else:
        device = torch.device('cpu')

    if not os.path.isdir(args.ckpt_dir):
        print(f'[错误] 目录不存在: {args.ckpt_dir}')
        sys.exit(1)

    all_pth_files = [f for f in os.listdir(args.ckpt_dir) if f.endswith('.pth')]
    pth_files = []
    for f in all_pth_files:
        name = os.path.splitext(f)[0]
        if name.isdigit():
            pth_files.append(f)
    pth_files.sort(key=lambda x: int(os.path.splitext(x)[0]))

    if not pth_files:
        print(f'[错误] 目录中无 .pth 文件: {args.ckpt_dir}')
        sys.exit(1)

    if args.step > 1:
        pth_files = [f for f in pth_files if int(os.path.splitext(f)[0]) % args.step == 0]

    perturb_tags = []
    if args.test_blur_sigma is not None:
        perturb_tags.append(f'Blur σ={args.test_blur_sigma}')
    if args.test_jpeg_quality is not None:
        perturb_tags.append(f'JPEG q={args.test_jpeg_quality}')
    if args.use_random_mask:
        perturb_tags.append(f'Mask {args.mask_type} r={args.mask_ratio}')
    title_suffix = ' | '.join(perturb_tags) if perturb_tags else ''

    ckpt_dir_name = os.path.basename(args.ckpt_dir.rstrip('/'))
    
    sub_dir_parts = []
    if args.test_blur_sigma is not None:
        sub_dir_parts.append(f'blur_s{args.test_blur_sigma}')
    if args.test_jpeg_quality is not None:
        sub_dir_parts.append(f'jpeg_q{args.test_jpeg_quality}')
    if args.use_random_mask:
        sub_dir_parts.append(f'mask_{args.mask_type}_r{args.mask_ratio}')
    if args.exclude_generators:
        gens = args.exclude_generators.replace(',', '_')
        sub_dir_parts.append(f'excl_{gens}')
    if args.use_ema_weights:
        sub_dir_parts.append('ema')
    
    sub_dir = '+'.join(sub_dir_parts) if sub_dir_parts else 'clean'
    results_dir = os.path.join('.', 'results', ckpt_dir_name, sub_dir)
    os.makedirs(results_dir, exist_ok=True)

    print(f'\n{"=" * 60}')
    print(f'批量评估 Checkpoint')
    print(f'{"=" * 60}')
    print(f'  目录: {args.ckpt_dir}')
    print(f'  数量: {len(pth_files)} 个 checkpoint')
    print(f'  EMA:  {"是" if args.use_ema_weights else "否"}')
    print(f'  步长: 每 {args.step} 个 epoch')
    print(f'  阈值: {args.threshold}')
    print(f'  结果: {results_dir}')
    if args.exclude_generators:
        print(f'  排除: {args.exclude_generators}')
    if perturb_tags:
        print(f'  扰动: {title_suffix}')
    print(f'{"=" * 60}\n')

    dataroot = f'{args.dataroot.rstrip("/")}/{args.test_split}/'

    exclude_set = set(e.strip() for e in args.exclude_generators.split(',') if e.strip()) if args.exclude_generators else set()

    if os.path.isdir(dataroot):
        gen_dirs = sorted([d for d in os.listdir(dataroot)
                           if os.path.isdir(os.path.join(dataroot, d)) and not d.startswith('.')
                           and d not in exclude_set])

        if len(gen_dirs) > 1:
            print(f'[数据] 检测到 {len(gen_dirs)} 个生成器测试集, 逐个评估后汇总\n')

            per_gen_data = {}

            for gen_name in gen_dirs:
                gen_dataroot = f'{dataroot}{gen_name}/'
                opt = make_val_opt(args, dataroot=gen_dataroot)
                try:
                    val_loader = create_dataloader(opt)
                except Exception as e:
                    print(f'  [{gen_name}] 数据加载失败, 跳过: {e}')
                    continue

                print(f'[{gen_name}]')
                epochs, accs, aps = _eval_all_epochs(
                    pth_files, args.ckpt_dir, val_loader, device, args)

                if epochs:
                    per_gen_data[gen_name] = (epochs, accs, aps)
                    best_acc_idx = np.argmax(accs)
                    best_ap_idx = np.argmax(aps)
                    print(f'  → 最优 Acc={accs[best_acc_idx]:.4f}(Epoch {epochs[best_acc_idx]})  '
                          f'最优 AP={aps[best_ap_idx]:.4f}(Epoch {epochs[best_ap_idx]})\n')

            if not per_gen_data:
                print('[错误] 无有效评估结果')
                sys.exit(1)

            ref_epochs = list(per_gen_data.values())[0][0]
            mean_accs = []
            mean_aps = []
            for idx in range(len(ref_epochs)):
                acc_vals = [per_gen_data[g][1][idx] for g in per_gen_data if idx < len(per_gen_data[g][1])]
                ap_vals = [per_gen_data[g][2][idx] for g in per_gen_data if idx < len(per_gen_data[g][2])]
                mean_accs.append(np.mean(acc_vals))
                mean_aps.append(np.mean(ap_vals))

            all_epochs = ref_epochs
            all_accs = mean_accs
            all_aps = mean_aps

            best_acc_idx = np.argmax(mean_accs)
            best_ap_idx = np.argmax(mean_aps)

            print(f'\n{"=" * 60}')
            print(f'各生成器平均结果')
            print(f'{"=" * 60}')
            print(f'  最优 Acc: {mean_accs[best_acc_idx]:.4f} (Epoch {ref_epochs[best_acc_idx]})')
            print(f'  最优 AP:  {mean_aps[best_ap_idx]:.4f} (Epoch {ref_epochs[best_ap_idx]})')
            print(f'{"=" * 60}')
        else:
            opt = make_val_opt(args, dataroot=dataroot)
            val_loader = create_dataloader(opt)
            all_epochs, all_accs, all_aps = _eval_all_epochs(
                pth_files, args.ckpt_dir, val_loader, device, args)
    else:
        opt = make_val_opt(args, dataroot=dataroot)
        val_loader = create_dataloader(opt)
        all_epochs, all_accs, all_aps = _eval_all_epochs(
            pth_files, args.ckpt_dir, val_loader, device, args)

    if not all_epochs:
        print('[错误] 无有效评估结果')
        sys.exit(1)

    best_acc_idx = np.argmax(all_accs)
    best_ap_idx = np.argmax(all_aps)

    print(f'\n{"=" * 60}')
    print(f'评估完成')
    print(f'{"=" * 60}')
    print(f'  最优 Acc: {all_accs[best_acc_idx]:.4f} (Epoch {all_epochs[best_acc_idx]})')
    print(f'  最优 AP:  {all_aps[best_ap_idx]:.4f} (Epoch {all_epochs[best_ap_idx]})')
    print(f'{"=" * 60}')

    csv_path = os.path.join(results_dir, 'eval_epochs.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'accuracy', 'average_precision'])
        for e, a, p in zip(all_epochs, all_accs, all_aps):
            writer.writerow([e, f'{a:.6f}', f'{p:.6f}'])
    print(f'[数据] 已保存: {csv_path}')

    plot_path = os.path.join(results_dir, 'eval_epochs.png')
    plot_results(all_epochs, all_accs, all_aps, plot_path, ckpt_dir_name, title_suffix)


if __name__ == '__main__':
    main()
