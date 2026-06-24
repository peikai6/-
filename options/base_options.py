"""
MobileNetV4-TFFA 基础配置选项
"""
import argparse
import os
import time
import torch

class BaseOptions:
    """
    基础配置类 - 包含训练和测试共用的配置项
    """
    
    def __init__(self):
        self.initialized = False
        self.isTrain = False
    
    def initialize(self, parser):
        # ========== 数据预处理配置 ==========
        parser.add_argument('--loadSize', type=int, default=256,
                            help='图像加载尺寸 (先缩放到此尺寸)')
        
        parser.add_argument('--image_size', type=int, default=224,
                            help='输入图像大小 (裁剪/resize目标尺寸)')
        
        # ========== 数据增强配置 ==========
        parser.add_argument('--no_flip', action='store_true',
                            help='禁用随机水平翻转')
        
        parser.add_argument('--no_random_crop', action='store_true',
                            help='禁用训练时的随机裁剪 (改用CenterCrop)')
        
        parser.add_argument('--no_color_jitter', action='store_true',
                            help='禁用ColorJitter颜色抖动')
        
        parser.add_argument('--color_jitter_b', type=float, default=0.4,
                            help='ColorJitter亮度因子')

        parser.add_argument('--color_jitter_c', type=float, default=0.4,
                            help='ColorJitter对比度因子')

        parser.add_argument('--color_jitter_s', type=float, default=0.4,
                            help='ColorJitter饱和度因子')
        
        parser.add_argument('--random_rotation', action='store_true',
                            help='启用随机旋转±180°增强 (TFFA三分支共用, 默认关闭)')

        parser.add_argument('--use_random_mask', action='store_true',
                            help='训练时启用随机掩码增强 (提升对部分遮挡的鲁棒性, 默认关闭)')

        parser.add_argument('--mask_type', type=str, default='random_block',
                            choices=['random_block', 'random_grid', 'random_holes',
                                     'center_block', 'edge_block', 'random_pixel', 'checkerboard'],
                            help='随机掩码类型 (默认random_block)')

        parser.add_argument('--mask_ratio', type=float, default=0.3,
                            help='掩码比例 (推荐0.3/0.5/0.7, 默认0.3)')

        parser.add_argument('--spatial_type', type=str, default='attention',
                            choices=['attention', 'pretrained'],
                            help='空间分支类型: attention=前向注意力(方案B,默认), pretrained=预训练响应(方案A)')

        parser.add_argument('--no_resize', action='store_true',
                            help='测试时不调整图像尺寸')
        
        parser.add_argument('--no_crop', action='store_true',
                            help='测试时不裁剪图像')
        
        # ========== 数据加载配置 ==========
        parser.add_argument('--mode', type=str, default='binary',
                            choices=['binary', 'filename'],
                            help='数据集模式: binary(二分类) 或 filename(仅返回路径)')
        
        parser.add_argument('--dataroot', type=str, default='./dataset/',
                            help='数据集根目录 (应包含train/val/test子目录)')
        
        parser.add_argument('--classes', type=str, default='',
                            help='指定训练的类别 (逗号分隔, 空表示自动检测)')
        
        parser.add_argument('--class_bal', action='store_true',
                            help='使用类别平衡采样')
        
        parser.add_argument('--batch_size', type=int, default=32,
                            help='批次大小')
        
        parser.add_argument('--num_threads', type=int, default=8,
                            help='数据加载线程数')
        
        parser.add_argument('--serial_batches', action='store_true',
                            help='按顺序加载批次 (不打乱)')
        
        # ========== 模型配置 ==========
        parser.add_argument('--model_type', type=str, default='Net32',
                            choices=['Net32', 'Net64', 'MobileNetV4ConvSmall', 'MobileNetV4ConvMedium',
                                    'MobileNetV4ConvLarge', 'MobileNetV4HybridMedium',
                                    'MobileNetV4HybridLarge'],
                            help='模型类型 (默认Net32)')
        
        parser.add_argument('--no_tffa', action='store_true',
                            help='禁用 TFFA 模块 (退化为纯MobileNetV4)')
        
        parser.add_argument('--no_conv0', action='store_true',
                            help='禁用 conv0 (仅TFFA特征进入backbone, 用于消融实验)')
        
        parser.add_argument('--tffa_channels', type=int, default=32,
                            help='TFFA 模块输出通道数')
        
        parser.add_argument('--stride', type=int, default=2,
                            help='TFFA 下采样步长')
        
        parser.add_argument('--high_freq_scale', type=int, default=4,
                            help='傅里叶分支高频保留比例因子')
        
        parser.add_argument('--learnable_wavelet', action='store_true',
                            help='是否使用可学习的子带权重')
        
        parser.add_argument('--wavelet_type', type=str, default='sym4',
                            choices=['sym3', 'sym4', 'sym5', 'db2', 'db3', 'db4'],
                            help='小波类型 (sym3 / sym4 / sym5 / db2 / db3 / db4)')
        
        parser.add_argument('--multi_wavelet', action='store_true',
                            help='启用多小波融合 (sym3+sym4并行提取HH子带)')
        
        parser.add_argument('--dwt_levels', type=int, default=1, choices=[1, 2],
                            help='DWT分解级数 (1=单尺度HH, 2=多尺度HH₁+HH₂)')
        
        parser.add_argument('--num_classes', type=int, default=1,
                            help='分类数量 (二分类任务设为1)')
        
        # ========== TFFA 分支开关 ==========
        parser.add_argument('--no_spatial_branch', action='store_true',
                            help='禁用空间分支')
        
        parser.add_argument('--no_fourier_branch', action='store_true',
                            help='禁用傅里叶分支')
        
        parser.add_argument('--no_wavelet_branch', action='store_true',
                            help='禁用小波分支')
        
        # ========== 设备配置 ==========
        parser.add_argument('--gpu_ids', type=str, default='0',
                            help='GPU 编号,多个GPU用逗号分隔,-1表示CPU')
        
        parser.add_argument('--no_amp', action='store_true',
                            help='禁用混合精度训练')
        
        # ========== 保存配置 ==========
        parser.add_argument('--checkpoints_dir', type=str, default='./checkpoints',
                            help='模型保存目录')
        
        parser.add_argument('--log_dir', type=str, default='./logs',
                            help='日志保存目录')
        
        parser.add_argument('--name', type=str, default='experiment',
                            help='实验名称')
        
        # ========== 其他配置 ==========
        parser.add_argument('--seed', type=int, default=42,
                            help='随机种子')
        
        parser.add_argument('--suffix', type=str, default='',
                            help='实验名称后缀')
        
        self.initialized = True
        return parser
    
    def gather_options(self):
        if not self.initialized:
            parser = argparse.ArgumentParser(
                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
            parser = self.initialize(parser)
        
        opt, _ = parser.parse_known_args()
        self.parser = parser
        
        return opt
    
    def print_options(self, opt):
        message = ''
        message += '----------------- Options ---------------\n'
        for k, v in sorted(vars(opt).items()):
            comment = ''
            default = self.parser.get_default(k)
            if v != default:
                comment = '\t[default: %s]' % str(default)
            message += '{:>25}: {:<30}{}\n'.format(str(k), str(v), comment)
        message += '----------------- End -------------------'
        print(message)
        
        expr_dir = os.path.join(opt.checkpoints_dir, opt.name)
        os.makedirs(expr_dir, exist_ok=True)
        file_name = os.path.join(expr_dir, 'opt.txt')
        with open(file_name, 'wt', encoding='utf-8') as opt_file:
            opt_file.write(message)
            opt_file.write('\n')
    
    def parse(self, print_options=True):
        opt = self.gather_options()
        opt.isTrain = self.isTrain
        
        opt.use_tffa = not opt.no_tffa
        opt.use_conv0 = not opt.no_conv0
        opt.use_spatial_branch = not opt.no_spatial_branch
        opt.use_fourier_branch = not opt.no_fourier_branch
        opt.use_wavelet_branch = not opt.no_wavelet_branch
        opt.use_amp = not opt.no_amp
        
        if not opt.use_tffa and not opt.use_conv0:
            raise ValueError("--no_tffa 和 --no_conv0 不能同时使用, 至少需要一个特征路径")
        
        if not opt.name:
            tags = []
            if opt.use_conv0 and opt.use_tffa:
                tags.append('conv0+tffa')
            elif opt.use_conv0:
                tags.append('conv0')
            else:
                tags.append('tffa')
            opt.name = f'{opt.model_type}_{tags[0]}'
            opt.name += time.strftime("_%Y%m%d_%H%M%S", time.localtime())
        
        if opt.suffix:
            suffix = ('_' + opt.suffix.format(**vars(opt))) if opt.suffix != '' else ''
            opt.name = opt.name + suffix
        
        if print_options:
            self.print_options(opt)
        
        str_ids = opt.gpu_ids.split(',')
        opt.gpu_ids = []
        for str_id in str_ids:
            gpu_id = int(str_id)
            if gpu_id >= 0:
                opt.gpu_ids.append(gpu_id)
        
        if len(opt.gpu_ids) > 0:
            torch.cuda.set_device(opt.gpu_ids[0])
        
        opt.classes = opt.classes.split(',') if opt.classes else []
        
        self.opt = opt
        return self.opt
