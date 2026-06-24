"""
MobileNetV4-TFFA 测试配置选项
"""

from .base_options import BaseOptions

class TestOptions(BaseOptions):
    """
    测试配置类 - 继承基础配置，添加测试相关参数
    """
    
    def initialize(self, parser):
        parser = BaseOptions.initialize(self, parser)
        
        # ========== 模型路径 ==========
        parser.add_argument('--model_path', type=str, default='',
                            help='模型权重文件路径')
        
        parser.add_argument('--use_ema_weights', action='store_true',
                            help='使用EMA权重进行测试 (而非普通模型权重)')
        
        # ========== 测试数据配置 ==========
        parser.add_argument('--test_split', type=str, default='test',
                            help='测试集目录名')
        
        parser.add_argument('--results_dir', type=str, default='./test_results',
                            help='测试结果保存目录')
        
        parser.add_argument('--output_format', type=str, default='txt',
                            choices=['txt', 'json', 'csv'],
                            help='测试结果输出格式')
        
        # ========== 测试模式配置 ==========
        parser.add_argument('--single_image', type=str, default='',
                            help='单张图像预测路径')
        
        parser.add_argument('--exclude_generators', type=str, default='',
                            help='排除的生成器 (逗号分隔, 如 crn,imle,san)')
        
        parser.add_argument('--test_jpeg_quality', type=int, default=None,
                            help='测试时JPEG压缩质量 (None=不启用, 如75)')
        
        parser.add_argument('--test_blur_sigma', type=float, default=None,
                            help='测试时GaussianBlur sigma (None=不启用, 如1.0)')
        
        # ========== 随机掩码测试 ==========
        # 注: --use_random_mask / --mask_type / --mask_ratio 已在 base_options.py 中定义,
        #     TestOptions 继承自 BaseOptions, 无需重复声明, 此处仅保留测试专用参数
        parser.add_argument('--mask_fill_value', type=str, default='mean',
                            choices=['mean', 'random', '0', '1'],
                            help='掩码填充值: mean/random/0/1')
        parser.add_argument('--num_mask_samples', type=int, default=1,
                            help='每张图的掩码样本数')
        
        self.isTrain = False
        return parser
