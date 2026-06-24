"""
MobileNetV4-TFFA 训练配置选项
"""

from .base_options import BaseOptions

class TrainOptions(BaseOptions):
    """
    训练配置类 - 继承基础配置，添加训练相关参数
    """
    
    def initialize(self, parser):
        parser = BaseOptions.initialize(self, parser)
        
        # ========== 训练基础配置 ==========
        parser.add_argument('--niter', type=int, default=100,
                            help='训练轮数')
        
        parser.add_argument('--lr', type=float, default=0.0002,
                            help='初始学习率')
        
        parser.add_argument('--optimizer', type=str, default='adam',
                            choices=['adam', 'adamw', 'sgd'],
                            help='优化器类型')
        
        parser.add_argument('--scheduler', type=str, default='cosine',
                            choices=['step', 'cosine'],
                            help='学习率调度器类型')
        
        parser.add_argument('--weight_decay', type=float, default=0.0001,
                            help='权重衰减 (正则化)')
        
        parser.add_argument('--grad_clip', type=float, default=1.0,
                            help='梯度裁剪阈值')
        
        parser.add_argument('--beta1', type=float, default=0.9,
                            help='Adam优化器的beta1参数')
        
        # ========== 学习率调度参数 ==========
        parser.add_argument('--lr_step_size', type=int, default=20,
                            help='StepLR调度器的步长')
        
        parser.add_argument('--lr_gamma', type=float, default=0.5,
                            help='Step模式学习率衰减因子 (cosine模式忽略此参数)')
        
        parser.add_argument('--lr_min', type=float, default=1e-6,
                            help='CosineAnnealingLR的最小学习率')
        
        parser.add_argument('--delr_freq', type=int, default=20,
                            help='StepLR学习率调整频率 (epoch)')
        
        # ========== 数据配置 ==========
        parser.add_argument('--train_split', type=str, default='train',
                            help='训练集目录名')
        
        parser.add_argument('--val_split', type=str, default='val',
                            help='验证集目录名')
        
        parser.add_argument('--no_ema', action='store_true',
                            help='禁用EMA指数移动平均')
        
        parser.add_argument('--ema_decay', type=float, default=0.999,
                            help='EMA衰减率 (0.999或0.9999)')
        
        parser.add_argument('--label_smoothing', type=float, default=0.05,
                            help='标签平滑系数 (0则禁用, 推荐0.05)')

        parser.add_argument('--dropout', type=float, default=0.0,
                            help='FC层dropout率 (0=关闭, 0.3=推荐)')
        
        # ========== 保存配置 ==========
        parser.add_argument('--save_epoch_freq', type=int, default=1,
                            help='保存检查点的epoch间隔')
        
        # ========== 继续训练配置 ==========
        parser.add_argument('--continue_train', action='store_true',
                            help='是否继续训练 (加载最新模型)')
        
        parser.add_argument('--model_path', type=str, default='',
                            help='预训练模型路径 (用于继续训练或迁移学习)')
        
        # ========== 日志配置 ==========
        parser.add_argument('--loss_freq', type=int, default=400,
                            help='损失打印频率 (iteration)')
        
        self.isTrain = True
        return parser
