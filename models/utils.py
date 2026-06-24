"""
MobileNetV4-TFFA 模型工具函数
提供从 checkpoint 恢复模型的公共接口，避免 test.py / eval_epochs.py / validate.py 中的重复代码
"""

import os
import torch

from . import MobileNetV4TFFA

_OPT_TXT_KEYS = (
    'use_spatial_branch', 'use_fourier_branch', 'use_wavelet_branch',
    'use_tffa', 'use_conv0', 'learnable_wavelet', 'model_type', 'num_classes',
    'tffa_channels', 'stride', 'high_freq_scale',
    'wavelet_type', 'multi_wavelet', 'dwt_levels', 'spatial_type', 'dropout',
)


def parse_opt_txt(opt_path):
    """从 opt.txt 解析模型配置字典"""
    cfg = {}
    with open(opt_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if ':' in line and not line.startswith('-'):
                parts = line.split(':', 1)
                key = parts[0].strip()
                val = parts[1].split('\t')[0].strip()
                if key in _OPT_TXT_KEYS:
                    if val.lower() == 'true':
                        cfg[key] = True
                    elif val.lower() == 'false':
                        cfg[key] = False
                    elif val.isdigit():
                        cfg[key] = int(val)
                    elif val.replace('.', '', 1).isdigit():
                        cfg[key] = float(val)
                    else:
                        cfg[key] = val
    return cfg


def build_model_from_ckpt(ckpt_path, device, use_ema=False):
    """从 checkpoint 文件重建模型并加载权重

    Args:
        ckpt_path: .pth 文件路径
        device: 目标设备
        use_ema: 是否加载 EMA 权重

    Returns:
        加载好权重的模型
    """
    checkpoint = torch.load(ckpt_path, map_location='cpu')

    cfg = checkpoint.get('model_config', None)

    if cfg is None:
        ckpt_dir = os.path.dirname(ckpt_path)
        opt_path = os.path.join(ckpt_dir, 'opt.txt')
        if os.path.exists(opt_path):
            cfg = parse_opt_txt(opt_path)

    if cfg is not None:
        model = MobileNetV4TFFA(
            model_type=cfg.get('model_type', 'Net32'),
            num_classes=cfg.get('num_classes', 1),
            tffa_channels=cfg.get('tffa_channels', 32),
            stride=cfg.get('stride', 2),
            high_freq_scale=cfg.get('high_freq_scale', 4),
            learnable_wavelet=cfg.get('learnable_wavelet', False),
            wavelet_type=cfg.get('wavelet_type', 'sym4'),
            multi_wavelet=cfg.get('multi_wavelet', False),
            dwt_levels=cfg.get('dwt_levels', 1),
            use_tffa=cfg.get('use_tffa', True),
            use_conv0=cfg.get('use_conv0', True),
            use_spatial_branch=cfg.get('use_spatial_branch', True),
            use_fourier_branch=cfg.get('use_fourier_branch', True),
            use_wavelet_branch=cfg.get('use_wavelet_branch', True),
            spatial_type=cfg.get('spatial_type', 'attention'),
            dropout=cfg.get('dropout', 0.0)
        ).to(device)
    else:
        raise ValueError(f'无法从 {ckpt_path} 重建模型 (无 model_config 也无 opt.txt)')

    if use_ema and 'ema_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['ema_state_dict'])
    elif 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        if use_ema:
            print(f'[警告] 未找到EMA权重, 使用普通模型权重: {ckpt_path}')
    else:
        model.load_state_dict(checkpoint)
    return model
