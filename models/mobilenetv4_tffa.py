import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_config import MODEL_SPECS
from .backbone import build_blocks
from .tffa import TFFA

class MobileNetV4TFFA(nn.Module):
    """
    MobileNetV4-TFFA: 结合 MobileNetV4 主干网络与 TFFA 模块
    
    增强式架构: TFFA 与 conv0 并行, 输出逐元素相加后送入 backbone
    - conv0: 提取 RGB 空间特征
    - TFFA: 提取频域特征 (傅里叶/小波/空间)
    - 逐元素相加: RGB特征 + 频域特征 → backbone
    
    当 use_tffa=False 时, 退化为纯 MobileNetV4 (conv0 直连 layer1)
    当 use_conv0=False 时, 仅 TFFA 特征进入 backbone (消融实验)
    
    Args:
        model_type: MobileNetV4 模型类型
        num_classes: 分类数量
        tffa_channels: TFFA 模块输出通道数
        stride: TFFA 下采样步长 (默认2, 需与conv0 stride一致)
        high_freq_scale: 高频保留的比例因子
        learnable_wavelet: 是否使用可学习的小波滤波器
        wavelet_type: 小波类型
        multi_wavelet: 是否启用多小波融合 (sym3+sym4并行)
        dwt_levels: DWT分解级数 (1=单尺度, 2=多尺度HH₁+HH₂)
        use_tffa: 是否启用 TFFA 模块
        use_conv0: 是否启用 conv0 (False时仅TFFA特征进入backbone)
        use_spatial_branch: 是否启用空间域分支
        use_fourier_branch: 是否启用傅里叶域分支
        use_wavelet_branch: 是否启用小波域分支
    """
    def __init__(self, model_type='Net32', num_classes=1, tffa_channels=32,
                 stride=2, high_freq_scale=4, learnable_wavelet=False, wavelet_type='sym4', multi_wavelet=False,
                 dwt_levels=1,
                 use_tffa=True, use_conv0=True,
                 use_spatial_branch=True, use_fourier_branch=True, use_wavelet_branch=True,
                 spatial_type='attention', dropout=0.0):
        super(MobileNetV4TFFA, self).__init__()
        
        assert model_type in MODEL_SPECS.keys(), f"model_type must be one of {list(MODEL_SPECS.keys())}"
        
        self.model_type = model_type
        self.spec = MODEL_SPECS[model_type]
        self.use_tffa = use_tffa
        self.use_conv0 = use_conv0
        
        if not use_tffa and not use_conv0:
            raise ValueError("use_tffa 和 use_conv0 不能同时为 False, 至少需要一个特征路径")
        
        conv0_out_channels = self.spec['conv0']['block_specs'][0][1]
        
        if use_conv0:
            self.conv0 = build_blocks(self.spec['conv0'])
        else:
            self.conv0 = None
        
        if use_tffa:
            self.tffa = TFFA(
                out_channels=tffa_channels, 
                stride=stride,
                high_freq_scale=high_freq_scale,
                learnable_wavelet=learnable_wavelet,
                wavelet_type=wavelet_type,
                multi_wavelet=multi_wavelet,
                dwt_levels=dwt_levels,
                use_spatial_branch=use_spatial_branch,
                use_fourier_branch=use_fourier_branch,
                use_wavelet_branch=use_wavelet_branch,
                spatial_type=spatial_type
            )
            self.tffa_adapter = nn.Sequential(
                nn.Conv2d(tffa_channels, conv0_out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(conv0_out_channels),
            )
            # 可学习融合权重已禁用, 恢复为直接相加
            # self.alpha = nn.Parameter(torch.ones(1))
            # self.beta = nn.Parameter(torch.ones(1))
        else:
            self.tffa = None
            self.tffa_adapter = None
        
        self.layer1 = build_blocks(self.spec['layer1'])
        self.layer2 = build_blocks(self.spec['layer2'])
        self.layer3 = build_blocks(self.spec['layer3'])
        self.layer4 = build_blocks(self.spec['layer4'])
        self.layer5 = build_blocks(self.spec['layer5'])
        
        self._init_classifier(num_classes, dropout)
        self._initialize_weights()

    def _init_classifier(self, num_classes, dropout=0.0):
        layer5_specs = self.spec['layer5']['block_specs']
        last_conv_spec = None
        for spec in reversed(layer5_specs):
            if isinstance(spec, list):
                last_conv_spec = spec
                break
        
        if last_conv_spec:
            final_channels = last_conv_spec[1]
        else:
            final_channels = 1280
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(final_channels, num_classes)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x_rgb = self.conv0(x) if self.use_conv0 else None
        
        if self.use_tffa and self.tffa is not None:
            x_tffa = self.tffa(x)
            x_tffa = self.tffa_adapter(x_tffa)
        
        if self.use_conv0 and self.use_tffa and self.tffa is not None:
            x = x_rgb + x_tffa
        elif self.use_conv0:
            x = x_rgb
        else:
            x = x_tffa
        
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        x5 = self.layer5(x4)
        
        x = self.avgpool(x5)
        x = x.flatten(1)
        x = self.dropout(x)
        x = self.fc(x)

        return x
    
    def get_features(self, x):
        x_rgb = self.conv0(x) if self.use_conv0 else None
        
        if self.use_tffa and self.tffa is not None:
            x_tffa = self.tffa(x)
            x_tffa = self.tffa_adapter(x_tffa)
        
        if self.use_conv0 and self.use_tffa and self.tffa is not None:
            x = x_rgb + x_tffa
        elif self.use_conv0:
            x = x_rgb
        else:
            x = x_tffa
        
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        x5 = self.layer5(x4)
        
        return [x1, x2, x3, x4, x5]
    
    def get_tffa_features(self, x):
        """获取TFFA各分支特征,用于可视化分析"""
        if self.use_tffa and self.tffa is not None:
            return self.tffa(x, return_branches=True)
        else:
            return None
