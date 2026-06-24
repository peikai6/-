import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from pytorch_wavelets import DWTForward
except ImportError:
    DWTForward = None

#ImageNet 反归一化常量
_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

class PretrainedBranch(nn.Module):
    """
    预训练响应分支
    利用 ImageNet 预训练 ResNet50 的 stem (conv1+bn+relu) 提取特征,
    引入自然图像先验, 对合成图像的异常响应敏感。

    ResNet50 stem: 7x7 conv, stride=2, 3→64, 输出 H/2 × W/2 × 64

    Args:
        in_channels: 输入通道数 (默认3, 接收 ImageNet 归一化后的 RGB)
        out_channels: 输出通道数
        stride: 下采样步长 (默认2, 与 conv0 一致)
    """

    def __init__(self, in_channels=3, out_channels=32, stride=2):
        super().__init__()
        # 默认加载 ImageNet 预训练 ResNet50
        try:
            from torchvision.models import resnet50, ResNet50_Weights
            resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        except (ImportError, TypeError):
            from torchvision.models import resnet50
            resnet = resnet50(pretrained=True)

        # #ResNet18 加载方式
        # try:
        #     from torchvision.models import resnet18, ResNet18_Weights
        #     resnet = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        # except (ImportError, TypeError):
        #     from torchvision.models import resnet18
        #     resnet = resnet18(pretrained=True)

        # 只取 stem: conv1(7x7,s2) + bn1 + relu, 不含 maxpool
        # ResNet50 与 ResNet18 的 stem 结构相同, 均为 3→64
        self.stem = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
        )
        # 冻结 stem 参数 (不参与训练, 仅提供自然图像先验)
        for param in self.stem.parameters():
            param.requires_grad = False

        # 适配层: 64 → out_channels
        self.adapter = nn.Sequential(
            nn.Conv2d(64, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        self.stride = stride

    def forward(self, x):
        """
        Args:
            x: ImageNet 归一化后的 RGB 张量 (B, 3, H, W)
        Returns:
            预训练特征 (B, out_channels, H/stride, W/stride)
        """
        with torch.no_grad():
            feat = self.stem(x)  # (B, 64, H/2, W/2)
        out = self.adapter(feat)  # (B, out_channels, H/2, W/2)
        return out


class AttentionBranch(nn.Module):
    """
    前向注意力分支 (方案B, 默认启用)
    用 Sobel 梯度 + 通道注意力 + 空间聚合, 生成可微的"伪 Grad-CAM"。

    流程:
    1. Sobel 梯度幅值 (3通道: R/G/B 各自的 |∇I|)
    2. 轻量卷积提取特征 (3→mid)
    3. GAP+FC 计算通道权重 (SE 式)
    4. 通道加权特征图 → 取绝对值均值 → 空间注意力图 (1通道)
    5. 下采样卷积 (1→out_channels)

    与 Grad-CAM 的区别: 权重来自前向 GAP+Sigmoid (可微), 而非反向梯度 (不可微)

    Args:
        in_channels: 输入通道数 (默认3)
        out_channels: 输出通道数
        stride: 下采样步长 (默认2)
        mid_channels: 中间特征通道数 (默认32)
    """

    def __init__(self, in_channels=3, out_channels=32, stride=2, mid_channels=32):
        super().__init__()
        self.stride = stride

        # Sobel 算子 (固定, 不参与训练)
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                                dtype=torch.float32).unsqueeze(0).unsqueeze(0) / 8.0
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                                dtype=torch.float32).unsqueeze(0).unsqueeze(0) / 8.0
        self.register_buffer('sobel_x', sobel_x)  # (1, 1, 3, 3)
        self.register_buffer('sobel_y', sobel_y)  # (1, 1, 3, 3)

        # 反归一化参数 (注册为 buffer, 自动跟随 device)
        self.register_buffer('imagenet_mean', _IMAGENET_MEAN.clone())
        self.register_buffer('imagenet_std', _IMAGENET_STD.clone())

        # 特征提取: 3 → mid_channels
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
        )

        # 通道注意力 (SE 式): GAP → FC降维 → ReLU → FC升维 → Sigmoid
        reduction = max(mid_channels // 4, 1)
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(mid_channels, reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduction, mid_channels, 1, bias=True),
            nn.Sigmoid(),
        )

        # 空间注意力图 (1通道) → 下采样输出 (out_channels)
        self.conv2 = nn.Sequential(
            nn.Conv2d(1, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        """
        Args:
            x: ImageNet 归一化后的 RGB 张量 (B, 3, H, W)
        Returns:
            前向注意力特征 (B, out_channels, H/stride, W/stride)
        """
        orig_dtype = x.dtype
        with torch.amp.autocast('cuda', enabled=False):
            x = x.float()
            # 反归一化到 [0, 1]
            x_rgb = x * self.imagenet_std + self.imagenet_mean
            x_rgb = x_rgb.clamp(0.0, 1.0)

            # Sobel 梯度幅值 (3通道: R/G/B 各自的 |∇I|)
            grads = []
            for c in range(3):
                xc = x_rgb[:, c:c+1]  # (B, 1, H, W)
                gx = F.conv2d(xc, self.sobel_x, padding=1)
                gy = F.conv2d(xc, self.sobel_y, padding=1)
                mag = torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)
                grads.append(mag)
            grad = torch.cat(grads, dim=1)  # (B, 3, H, W)

        grad = grad.to(orig_dtype)

        # 特征提取
        feat = self.conv1(grad)  # (B, mid, H, W)

        # 通道注意力 (SE 式)
        weight = self.channel_att(feat)  # (B, mid, 1, 1)
        weighted_feat = feat * weight    # (B, mid, H, W)

        # 空间注意力图: 通道维度取绝对值均值, 得到 1 通道的激活响应图
        attention_map = weighted_feat.abs().mean(dim=1, keepdim=True)  # (B, 1, H, W)

        # 下采样输出
        out = self.conv2(attention_map)  # (B, out_channels, H/stride, W/stride)
        return out


class FourierBranch(nn.Module):
    """
    傅里叶特征分支 - 参照 FreqNet (AAAI2024) 设计
    
    流程:
    1. HFRI (High-Frequency Retention in Input): 高频保留 → 1x1卷积升维
    2. HFRFC (High-Frequency Retention in Frequency Channel): 通道维度高频保留
    3. FCL (Frequency Convolution Layer): FFT → 频域卷积 → IFFT
    4. HFRFS (High-Frequency Retention in Frequency Spatial): 高频保留 → 下采样卷积
    
    Args:
        in_channels: 输入通道数 (默认为3,接收归一化后的RGB张量)
        out_channels: 输出通道数 (升维后的通道数)
        stride: 下采样步长 (默认为2)
        high_freq_scale: 高频保留的比例因子 (默认为4)
    """
    def __init__(self, in_channels=3, out_channels=32, stride=2, high_freq_scale=4):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.high_freq_scale = high_freq_scale
        
        self.weight1 = nn.Parameter(torch.randn(out_channels, in_channels, 1, 1))
        self.bias1 = nn.Parameter(torch.randn(out_channels))
        
        self.conv_real = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)
        self.conv_imag = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)
        
        self.weight2 = nn.Parameter(torch.randn(out_channels, out_channels, 1, 1))
        self.bias2 = nn.Parameter(torch.randn(out_channels))
    
    def hfreqWH(self, x, scale):
        """
        高频保留滤波 (空间维度) - 去除低频信息
        参照 FreqNet 的 hfreqWH 方法实现
        """
        assert scale > 2, "scale must be greater than 2"
        
        fft = torch.fft.fft2(x, norm='ortho')
        fft = torch.fft.fftshift(fft, dim=[-2, -1])
        
        b, c, h, w = fft.shape
        h_center, w_center = h // 2, w // 2
        h_radius, w_radius = h // scale, w // scale
        
        fft[:, :, 
            h_center - h_radius:h_center + h_radius,
            w_center - w_radius:w_center + w_radius] = 0.0
        
        fft = torch.fft.ifftshift(fft, dim=[-2, -1])
        x_filtered = torch.fft.ifft2(fft, norm='ortho')
        x_filtered = torch.real(x_filtered)
        x_filtered = F.relu(x_filtered, inplace=True)
        
        return x_filtered
    
    def hfreqC(self, x, scale):
        """
        高频保留滤波 (通道维度) - 去除低频通道信息
        参照 FreqNet 的 hfreqC 方法实现
        """
        assert scale > 2, "scale must be greater than 2"
        
        fft = torch.fft.fft(x, dim=1, norm='ortho')
        fft = torch.fft.fftshift(fft, dim=1)
        
        b, c, h, w = fft.shape
        fft[:, c//2 - c//scale:c//2 + c//scale, :, :] = 0.0
        
        fft = torch.fft.ifftshift(fft, dim=1)
        x_filtered = torch.fft.ifft(fft, dim=1, norm='ortho')
        x_filtered = torch.real(x_filtered)
        x_filtered = F.relu(x_filtered, inplace=True)
        
        return x_filtered
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 归一化后的输入张量 (B, 3, H, W)
        
        Returns:
            傅里叶特征张量 (B, out_channels, H/stride, W/stride)
        """
        orig_dtype = x.dtype
        with torch.amp.autocast('cuda', enabled=False):
            x = x.float()
            
            x = self.hfreqWH(x, self.high_freq_scale)
            x = F.conv2d(x, self.weight1, self.bias1, stride=1, padding=0)
            x = F.relu(x, inplace=True)
            
            x = self.hfreqC(x, self.high_freq_scale)
            
            x = torch.fft.fft2(x, norm='ortho')
            x = torch.fft.fftshift(x, dim=[-2, -1])
            x = torch.complex(self.conv_real(x.real), self.conv_imag(x.imag))
            x = torch.fft.ifftshift(x, dim=[-2, -1])
            x = torch.fft.ifft2(x, norm='ortho')
            x = torch.real(x)
            x = F.relu(x, inplace=True)
            
            x = self.hfreqWH(x, self.high_freq_scale)
            x = F.conv2d(x, self.weight2, self.bias2, stride=self.stride, padding=0)
            x = F.relu(x, inplace=True)
            
            x = x.to(orig_dtype)
        return x


class WaveletBranch(nn.Module):
    """
    小波特征分支 - DWT 离散小波变换 (仅HH对角高频子带)
    
    仅保留HH子带 (对角高频), 与conv0的RGB空间特征互补:
    - conv0: 提取水平/垂直边缘 + 颜色 + 语义
    - HH: 提取conv0难以精确捕获的对角高频伪影
    
    支持多级分解 (dwt_levels>1):
        J=1: 仅HH₁ (2~4px对角伪影)
        J=2: HH₁ + HH₂ (2~4px + 4~8px多尺度对角伪影), 拼接后1x1 Conv融合
    
    支持多小波融合模式 (multi_wavelet=True):
        同时使用sym3和sym4两种小波,并行提取HH子带后拼接,
        由1x1 Conv自动学习最优融合比例。
    
    Args:
        in_channels: 输入通道数 (默认为3,接收归一化后的RGB张量)
        out_channels: 输出通道数 (升维后的通道数)
        stride: 下采样步长 (默认为2)
        learnable: 是否使用可学习的子带权重 (HH-only下与1x1Conv冗余,建议False)
        wavelet_type: 小波类型 ('sym3'/'sym4'/'sym5', 默认'sym4')
        multi_wavelet: 是否启用多小波融合 (sym3+sym4并行, 默认False)
        dwt_levels: DWT分解级数 (1=单尺度, 2=多尺度HH₁+HH₂, 默认1)
    """
    def __init__(self, in_channels=3, out_channels=32, stride=2, learnable=False, 
                 wavelet_type='sym4', multi_wavelet=False, dwt_levels=1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.learnable = learnable
        self.wavelet_type = wavelet_type
        self.multi_wavelet = multi_wavelet
        self.dwt_levels = dwt_levels
        
        if DWTForward is None:
            raise ImportError(
                "pytorch_wavelets 未安装，小波分支不可用。"
                "运行 pip install pytorch-wavelets"
            )
        
        assert dwt_levels in (1, 2), f"dwt_levels 必须为 1 或 2, 当前: {dwt_levels}"
        
        if multi_wavelet:
            self.dwt_sym3 = DWTForward(J=dwt_levels, wave='sym3')
            self.dwt_sym4 = DWTForward(J=dwt_levels, wave='sym4')
            # 多小波: 每种小波 dwt_levels 个HH子带, 每个in_channels通道
            hh_channels = in_channels * 2 * dwt_levels
        else:
            assert wavelet_type in ('sym3', 'sym4', 'sym5', 'db2', 'db3', 'db4'), \
                f"wavelet_type 必须是 'sym3'/'sym4'/'sym5'/'db2'/'db3'/'db4', 当前: {wavelet_type}"
            self.dwt = DWTForward(J=dwt_levels, wave=wavelet_type)
            # 单小波: dwt_levels 个HH子带, 每个in_channels通道
            hh_channels = in_channels * dwt_levels
        
        if learnable:
            self.channel_weights = nn.Parameter(torch.ones(hh_channels))
        else:
            self.register_buffer('channel_weights', torch.ones(hh_channels))
        
        self.conv = nn.Sequential(
            nn.Conv2d(hh_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 归一化后的输入张量 (B, 3, H, W)
        
        Returns:
            小波特征张量 (B, out_channels, H/stride, W/stride)
        """
        orig_dtype = x.dtype
        with torch.amp.autocast('cuda', enabled=False):
            x = x.float()
            
            hh_list = []
            
            if self.multi_wavelet:
                _, Yh3 = self.dwt_sym3(x)
                _, Yh4 = self.dwt_sym4(x)
                # 每种小波提取各级HH子带
                for Yh in [Yh3, Yh4]:
                    for level in range(self.dwt_levels):
                        hh = Yh[level][:, :, 2, :, :]
                        hh_list.append(hh)
            else:
                _, Yh = self.dwt(x)
                for level in range(self.dwt_levels):
                    hh = Yh[level][:, :, 2, :, :]
                    hh_list.append(hh)
            
            # 多级HH子带对齐: 将低级(更小尺寸)上采样到与HH₁相同尺寸
            target_size = hh_list[0].shape[-2:]
            aligned = []
            for hh in hh_list:
                if hh.shape[-2:] != target_size:
                    hh = F.interpolate(hh, size=target_size, mode='bilinear', align_corners=False)
                aligned.append(hh)
            
            hh = torch.cat(aligned, dim=1)
            hh = hh * self.channel_weights.view(1, -1, 1, 1)
            
            out = self.conv(hh)
            
            if self.stride == 1:
                out = F.interpolate(out, size=x.shape[-2:], mode='bilinear', align_corners=False)
            
            out = out.to(orig_dtype)
        return out

class TFFA(nn.Module):
    """
    Triple Feature Fusion Attention (三重特征融合注意力)
    融合空间域、傅里叶域和小波域特征
    三分支统一接收归一化后的3通道RGB张量,各自处理后输出相同维度的特征

    空间分支支持两种实现 (通过 spatial_type 切换):
      - 'attention'  (方案B, 默认): AttentionBranch, 前向注意力图 (Sobel梯度+SE+空间聚合)
      - 'pretrained' (方案A): PretrainedBranch, 预训练ResNet18 stem特征响应

    小波分支: DWT离散小波变换(sym4/sym5)仅提取HH对角高频子带
    支持多小波融合模式 (sym3+sym4并行)
    支持多级分解 (dwt_levels=2: HH₁+HH₂多尺度)

    Args:
        out_channels: 各分支输出通道数 (默认32)
        stride: 下采样步长 (默认2)
        reduction: 通道注意力降维比例
        high_freq_scale: 傅里叶分支高频保留的比例因子
        learnable_wavelet: 是否使用可学习的子带权重
        wavelet_type: 小波类型 ('sym3'/'sym4'/'sym5', 默认'sym4')
        multi_wavelet: 是否启用多小波融合 (sym3+sym4并行, 默认False)
        dwt_levels: DWT分解级数 (1=单尺度, 2=多尺度, 默认1)
        use_spatial_branch: 是否启用空间域分支 (默认True)
        use_fourier_branch: 是否启用傅里叶域分支 (默认True)
        use_wavelet_branch: 是否启用小波域分支 (默认True)
        spatial_type: 空间分支类型 ('attention'/'pretrained', 默认'attention')
    """
    def __init__(self, out_channels=32, stride=2, reduction=4, high_freq_scale=4, learnable_wavelet=False,
                 wavelet_type='sym4', multi_wavelet=False, dwt_levels=1,
                 use_spatial_branch=True, use_fourier_branch=True, use_wavelet_branch=True,
                 spatial_type='attention'):
        super().__init__()
        self.out_channels = out_channels
        self.stride = stride

        self.use_spatial_branch = use_spatial_branch
        self.use_fourier_branch = use_fourier_branch
        self.use_wavelet_branch = use_wavelet_branch
        self.spatial_type = spatial_type

        active_branches = sum([use_spatial_branch, use_fourier_branch, use_wavelet_branch])
        assert active_branches > 0, "至少需要启用一个分支"

        if use_spatial_branch:
            if spatial_type == 'pretrained':
                self.spatial_branch = PretrainedBranch(
                    in_channels=3,
                    out_channels=out_channels,
                    stride=stride,
                )
            else:
                self.spatial_branch = AttentionBranch(
                    in_channels=3,
                    out_channels=out_channels,
                    stride=stride,
                )
        
        if use_fourier_branch:
            self.fourier_branch = FourierBranch(
                in_channels=3, 
                out_channels=out_channels, 
                stride=stride,
                high_freq_scale=high_freq_scale
            )
        
        if use_wavelet_branch:
            self.wavelet_branch = WaveletBranch(
                in_channels=3, 
                out_channels=out_channels, 
                stride=stride,
                learnable=learnable_wavelet,
                wavelet_type=wavelet_type,
                multi_wavelet=multi_wavelet,
                dwt_levels=dwt_levels
            )
        
        self.active_branches = active_branches

        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channels * active_branches, out_channels * active_branches // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels * active_branches // reduction, out_channels * active_branches, 1, bias=False),
            nn.Sigmoid()
        )

        self.fusion = nn.Sequential(
            nn.Conv2d(out_channels * active_branches, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x, return_branches=False):
        """
        前向传播
        
        三分支统一接收相同的输入张量
        
        Args:
            x: 归一化后的输入张量 (B, 3, H, W)
            return_branches: 是否返回各分支特征
        
        Returns:
            融合特征 (B, out_channels, H/stride, W/stride)
        """
        branch_feats = []
        
        if self.use_spatial_branch:
            spatial_feat = self.spatial_branch(x)
            branch_feats.append(spatial_feat)
        
        if self.use_fourier_branch:
            fourier_feat = self.fourier_branch(x)
            branch_feats.append(fourier_feat)
        
        if self.use_wavelet_branch:
            wavelet_feat = self.wavelet_branch(x)
            branch_feats.append(wavelet_feat)
        
        if return_branches:
            return tuple(branch_feats)
        
        if len(branch_feats) == 0:
            return x
        
        target_h = x.shape[-2] // self.stride
        target_w = x.shape[-1] // self.stride
        aligned_feats = []
        for feat in branch_feats:
            if feat.shape[-2] != target_h or feat.shape[-1] != target_w:
                feat = F.interpolate(feat, size=(target_h, target_w), mode='bilinear', align_corners=False)
            aligned_feats.append(feat)
        
        concat_feat = torch.cat(aligned_feats, dim=1)
        
        attention = self.channel_attention(concat_feat)
        weighted_feat = concat_feat * attention
        out = self.fusion(weighted_feat)
        return out
