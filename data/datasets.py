"""
MobileNetV4-TFFA 数据集模块

数据集目录结构:
    dataset/
    ├── train/
    │   ├── 0_real/  (真实图像, 标签=0)
    │   └── 1_fake/  (生成图像, 标签=1)
    ├── val/
    │   ├── 0_real/
    │   └── 1_fake/
    └── test/
        ├── progan/
        │   ├── 0_real/
        │   └── 1_fake/
        ├── stylegan/
        └── ...
"""

import os
import numpy as np
from PIL import Image
from io import BytesIO

import torch
from torch.utils.data import DataLoader, ConcatDataset
from torch.utils.data.sampler import WeightedRandomSampler
import torchvision.datasets as datasets
import torchvision.transforms as transforms


def dataset_folder(opt, root):
    """
    根据配置创建数据集
    
    Args:
        opt: 配置对象, 需包含 mode 属性 ('binary' 或 'filename')
        root: 数据集根目录
    
    Returns:
        数据集对象
    """
    if opt.mode == 'binary':
        return binary_dataset(opt, root)
    if opt.mode == 'filename':
        return FileNameDataset(opt, root)
    raise ValueError('opt.mode needs to be binary or filename.')


def binary_dataset(opt, root):
    """
    创建二分类数据集 (完全兼容NPR格式)
    
    目录结构要求:
        root/
        ├── 0_real/  -> 标签 0
        └── 1_fake/  -> 标签 1
    
    Args:
        opt: 配置对象
        root: 数据集根目录
    
    Returns:
        ImageFolder 数据集
    """
    if opt.isTrain:
        if getattr(opt, 'no_random_crop', False):
            crop_func = transforms.CenterCrop(opt.image_size)
        else:
            crop_func = transforms.RandomCrop(opt.image_size, pad_if_needed=True)
    elif opt.no_crop:
        crop_func = transforms.Lambda(lambda img: img)
    else:
        crop_func = transforms.CenterCrop(opt.image_size)
    
    if opt.isTrain and not opt.no_flip:
        flip_func = transforms.RandomHorizontalFlip()
    else:
        flip_func = transforms.Lambda(lambda img: img)

    if opt.isTrain and getattr(opt, 'random_rotation', False):
        rotation_func = transforms.RandomRotation(180)
    else:
        rotation_func = transforms.Lambda(lambda img: img)

    if opt.isTrain and not getattr(opt, 'no_color_jitter', False):
        jitter_func = transforms.ColorJitter(
            brightness=getattr(opt, 'color_jitter_b', 0.4),
            contrast=getattr(opt, 'color_jitter_c', 0.4),
            saturation=getattr(opt, 'color_jitter_s', 0.4)
        )
    else:
        jitter_func = transforms.Lambda(lambda img: img)
    
    # Resize 已禁用: 双线性插值是低通滤波器, 会模糊高频伪影, 损害频域检测能力
    # 直接裁剪到目标尺寸, 保留原始像素信息
    # if not opt.isTrain and opt.no_resize:
    #     rz_func = transforms.Lambda(lambda img: img)
    # else:
    #     rz_func = transforms.Resize((opt.loadSize, opt.loadSize))
    rz_func = transforms.Lambda(lambda img: img)
    
    transform_list = [
        rz_func,
        crop_func,
        flip_func,
        rotation_func,
        jitter_func,
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225]),
    ]
    
    # 训练时随机掩码增强 (在 Normalize 之后应用, 避免被归一化覆盖)
    if opt.isTrain and getattr(opt, 'use_random_mask', False):
        transform_list.append(RandomMaskTransform(
            mask_type=getattr(opt, 'mask_type', 'random_block'),
            mask_ratio=getattr(opt, 'mask_ratio', 0.3),
            image_size=opt.image_size
        ))
    
    dset = datasets.ImageFolder(
        root,
        transforms.Compose(transform_list)
    )
    return dset


class FileNameDataset(datasets.ImageFolder):
    """
    文件名数据集 - 只返回文件路径 (用于某些特殊测试场景)
    """
    
    def name(self):
        return 'FileNameDataset'
    
    def __init__(self, opt, root):
        self.opt = opt
        super().__init__(root)
    
    def __getitem__(self, index):
        path, target = self.samples[index]
        return path


class TestJPEG:
    """
    测试时JPEG压缩变换 (参照SAFE)
    
    Args:
        quality: JPEG压缩质量 (0-100, 越低压缩越狠)
    """
    
    def __init__(self, quality=75):
        self.quality = quality
    
    def __call__(self, img):
        buffer = BytesIO()
        img.save(buffer, format='JPEG', quality=self.quality)
        buffer.seek(0)
        return Image.open(buffer)


def get_test_transforms(opt):
    """
    获取测试时的图像变换 (无数据增强)
    
    支持测试时扰动 (参照SAFE):
        --test_blur_sigma: GaussianBlur模糊
        --test_jpeg_quality: JPEG压缩
    
    Args:
        opt: 配置对象
    
    Returns:
        transforms.Compose 对象
    """
    transform_list = []
    
    test_blur_sigma = getattr(opt, 'test_blur_sigma', None)
    test_jpeg_quality = getattr(opt, 'test_jpeg_quality', None)
    
    if test_blur_sigma is not None:
        transform_list.append(transforms.GaussianBlur(
            kernel_size=5, sigma=test_blur_sigma))
    
    if test_jpeg_quality is not None:
        transform_list.append(TestJPEG(quality=test_jpeg_quality))
    
    # Resize 已禁用: 双线性插值是低通滤波器, 会模糊高频伪影, 损害频域检测能力
    # if not opt.no_resize:
    #     transform_list.append(transforms.Resize((opt.loadSize, opt.loadSize)))
    # else:
    #     transform_list.append(transforms.Lambda(lambda img: img))
    
    if opt.no_crop:
        transform_list.append(transforms.Lambda(lambda img: img))
    else:
        transform_list.append(transforms.CenterCrop(opt.image_size))
    
    transform_list.append(transforms.ToTensor())
    transform_list.append(transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                               std=[0.229, 0.224, 0.225]))
    
    return transforms.Compose(transform_list)


def get_dataset(opt):
    """
    获取数据集 (递归查找 0_real/1_fake 目录)
    
    自动检测目录结构:
    - 如果目录包含 0_real 和 1_fake, 直接加载
    - 否则递归遍历子目录直到找到 0_real/1_fake
    
    支持的嵌套深度:
    - train/airplane/0_real  ✓ (1层嵌套)
    - test/progan/car/0_real ✓ (2层嵌套)
    - test/biggan/0_real     ✓ (1层嵌套)
    
    Args:
        opt: 配置对象
    
    Returns:
        数据集对象 (可能是 ConcatDataset)
    """
    if opt.classes:
        classes = opt.classes
    else:
        classes = [d for d in os.listdir(opt.dataroot) 
                   if os.path.isdir(os.path.join(opt.dataroot, d)) and not d.startswith('.')]
    
    if '0_real' in classes and '1_fake' in classes:
        return dataset_folder(opt, opt.dataroot)
    
    dset_lst = []
    for cls in classes:
        root = '{}/{}'.format(opt.dataroot.rstrip('/'), cls)
        dset = _find_and_load(opt, root)
        if dset is not None:
            dset_lst.append(dset)
    
    if len(dset_lst) == 0:
        raise FileNotFoundError('在 {} 中未找到 0_real/1_fake 目录'.format(opt.dataroot))
    
    return ConcatDataset(dset_lst) if len(dset_lst) > 1 else dset_lst[0]


def _find_and_load(opt, root):
    """
    递归查找包含 0_real 和 1_fake 的目录并加载
    
    Args:
        opt: 配置对象
        root: 当前搜索目录
    
    Returns:
        数据集对象 或 None
    """
    try:
        subdirs = [d for d in os.listdir(root) 
                   if os.path.isdir(os.path.join(root, d)) and not d.startswith('.')]
    except FileNotFoundError:
        return None
    
    if '0_real' in subdirs and '1_fake' in subdirs:
        return dataset_folder(opt, root)
    
    dset_lst = []
    for sub in subdirs:
        sub_root = '{}/{}'.format(root.rstrip('/'), sub)
        dset = _find_and_load(opt, sub_root)
        if dset is not None:
            dset_lst.append(dset)
    
    if len(dset_lst) == 0:
        return None
    return ConcatDataset(dset_lst) if len(dset_lst) > 1 else dset_lst[0]


def get_bal_sampler(dataset):
    """
    获取类别平衡采样器 (NPR风格)
    
    用于处理真实/假图像数量不平衡的情况
    
    Args:
        dataset: 数据集对象 (ConcatDataset)
    
    Returns:
        WeightedRandomSampler
    """
    targets = []
    for d in dataset.datasets:
        targets.extend(d.targets)
    
    ratio = np.bincount(targets)
    w = 1. / torch.tensor(ratio, dtype=torch.float)
    sample_weights = w[targets]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights)
    )
    return sampler


def create_dataloader(opt):
    """
    创建数据加载器 (NPR风格)
    
    Args:
        opt: 配置对象
    
    Returns:
        DataLoader
    """
    shuffle = not opt.serial_batches if (opt.isTrain and not opt.class_bal) else False
    dataset = get_dataset(opt)
    sampler = get_bal_sampler(dataset) if opt.class_bal else None
    
    data_loader = DataLoader(
        dataset,
        batch_size=opt.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=int(opt.num_threads)
    )
    return data_loader


class RandomMaskGenerator:
    """
    随机掩码生成器 - 用于检验模型的局部检测能力
    """
    
    def __init__(self, mask_type='random_block', mask_ratio=0.3, 
                 fill_value='mean', image_size=224):
        self.mask_type = mask_type
        self.mask_ratio = mask_ratio
        self.fill_value = fill_value
        self.image_size = image_size
        
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    
    def generate_mask(self, batch_size=1, device='cpu'):
        H, W = self.image_size, self.image_size
        
        if self.mask_type == 'random_block':
            mask = self._generate_random_block_mask(batch_size, H, W, device)
        elif self.mask_type == 'random_grid':
            mask = self._generate_random_grid_mask(batch_size, H, W, device)
        elif self.mask_type == 'random_holes':
            mask = self._generate_random_holes_mask(batch_size, H, W, device)
        elif self.mask_type == 'center_block':
            mask = self._generate_center_block_mask(batch_size, H, W, device)
        elif self.mask_type == 'edge_block':
            mask = self._generate_edge_block_mask(batch_size, H, W, device)
        elif self.mask_type == 'random_pixel':
            mask = self._generate_random_pixel_mask(batch_size, H, W, device)
        elif self.mask_type == 'checkerboard':
            mask = self._generate_checkerboard_mask(batch_size, H, W, device)
        else:
            raise ValueError(f"Unknown mask type: {self.mask_type}")
        
        return mask
    
    def _generate_random_block_mask(self, batch_size, H, W, device):
        mask = torch.zeros(batch_size, 1, H, W, device=device)
        target_area = H * W * self.mask_ratio
        
        for i in range(batch_size):
            for _ in range(10):
                aspect_ratio = np.random.uniform(0.3, 3.0)
                h = int(np.sqrt(target_area * aspect_ratio))
                w = int(np.sqrt(target_area / aspect_ratio))
                
                if h >= H or w >= W:
                    continue
                
                top = np.random.randint(0, H - h)
                left = np.random.randint(0, W - w)
                
                mask[i, 0, top:top+h, left:left+w] = 1
                break
        
        return mask
    
    def _generate_random_grid_mask(self, batch_size, H, W, device):
        mask = torch.zeros(batch_size, 1, H, W, device=device)
        grid_size = max(4, int(np.sqrt(1.0 / self.mask_ratio)))
        cell_h, cell_w = H // grid_size, W // grid_size
        num_cells_to_mask = int(grid_size * grid_size * self.mask_ratio)
        
        for i in range(batch_size):
            all_cells = [(r, c) for r in range(grid_size) for c in range(grid_size)]
            np.random.shuffle(all_cells)
            
            for r, c in all_cells[:num_cells_to_mask]:
                top, left = r * cell_h, c * cell_w
                mask[i, 0, top:top+cell_h, left:left+cell_w] = 1
        
        return mask
    
    def _generate_random_holes_mask(self, batch_size, H, W, device):
        mask = torch.zeros(batch_size, 1, H, W, device=device)
        target_area = H * W * self.mask_ratio
        num_holes = np.random.randint(5, 20)
        avg_hole_area = target_area / num_holes
        avg_radius = int(np.sqrt(avg_hole_area / np.pi))
        
        for i in range(batch_size):
            current_area = 0
            for _ in range(num_holes * 3):
                if current_area >= target_area:
                    break
                
                cx = np.random.randint(0, W)
                cy = np.random.randint(0, H)
                radius = np.random.randint(avg_radius // 2, avg_radius * 2)
                
                y, x = torch.meshgrid(
                    torch.arange(H, device=device),
                    torch.arange(W, device=device),
                    indexing='ij'
                )
                dist = torch.sqrt((x - cx).float()**2 + (y - cy).float()**2)
                hole_mask = (dist <= radius).float()
                
                new_area = hole_mask.sum().item()
                if current_area + new_area <= target_area * 1.2:
                    mask[i, 0] = torch.maximum(mask[i, 0], hole_mask)
                    current_area += new_area
        
        return mask
    
    def _generate_center_block_mask(self, batch_size, H, W, device):
        mask = torch.zeros(batch_size, 1, H, W, device=device)
        block_size = int(np.sqrt(H * W * self.mask_ratio))
        top = (H - block_size) // 2
        left = (W - block_size) // 2
        mask[:, 0, top:top+block_size, left:left+block_size] = 1
        return mask
    
    def _generate_edge_block_mask(self, batch_size, H, W, device):
        mask = torch.ones(batch_size, 1, H, W, device=device)
        keep_ratio = 1.0 - self.mask_ratio
        keep_size = int(np.sqrt(H * W * keep_ratio))
        top = (H - keep_size) // 2
        left = (W - keep_size) // 2
        mask[:, 0, top:top+keep_size, left:left+keep_size] = 0
        return mask
    
    def _generate_random_pixel_mask(self, batch_size, H, W, device):
        mask = torch.zeros(batch_size, 1, H, W, device=device)
        num_pixels = int(H * W * self.mask_ratio)
        for i in range(batch_size):
            indices = torch.randperm(H * W, device=device)[:num_pixels]
            rows = indices // W
            cols = indices % W
            mask[i, 0, rows, cols] = 1
        return mask
    
    def _generate_checkerboard_mask(self, batch_size, H, W, device):
        mask = torch.zeros(batch_size, 1, H, W, device=device)
        cell_size = max(8, int(16 * self.mask_ratio))
        for i in range(batch_size):
            offset_r = np.random.randint(0, cell_size)
            offset_c = np.random.randint(0, cell_size)
            for r in range(0, H, cell_size):
                for c in range(0, W, cell_size):
                    if (r + offset_r) // cell_size % 2 == (c + offset_c) // cell_size % 2:
                        r_end = min(r + cell_size, H)
                        c_end = min(c + cell_size, W)
                        mask[i, 0, r:r_end, c:c_end] = 1
        return mask
    
    def apply_mask(self, images, mask):
        if self.fill_value == 'mean':
            fill = self.mean.to(images.device)
        elif self.fill_value == 'random':
            fill = torch.randn_like(images) * self.std.to(images.device) + self.mean.to(images.device)
        elif self.fill_value == '0':
            fill = torch.zeros_like(images)
        elif self.fill_value == '1':
            fill = torch.ones_like(images)
        else:
            fill = self.mean.to(images.device)
        
        mask_3ch = mask.expand(-1, 3, -1, -1)
        masked_images = images * (1 - mask_3ch) + fill * mask_3ch
        
        return masked_images


class RandomMaskTransform:
    """
    随机掩码变换 (训练时数据增强)
    
    复用 RandomMaskGenerator 的掩码生成逻辑, 针对单张 tensor (C, H, W) 操作.
    在 ToTensor + Normalize 之后应用, 用于提升模型对部分遮挡的鲁棒性.
    """
    
    def __init__(self, mask_type='random_block', mask_ratio=0.3,
                 fill_value='mean', image_size=224):
        self.generator = RandomMaskGenerator(
            mask_type=mask_type,
            mask_ratio=mask_ratio,
            fill_value=fill_value,
            image_size=image_size
        )
    
    def __call__(self, img):
        """
        Args:
            img: tensor (C, H, W), 已经过 Normalize
        Returns:
            masked_img: tensor (C, H, W)
        """
        # 添加 batch 维度 -> (1, C, H, W)
        img_4d = img.unsqueeze(0)
        mask = self.generator.generate_mask(batch_size=1, device=img.device)  # (1, 1, H, W)
        masked = self.generator.apply_mask(img_4d, mask)  # (1, C, H, W)
        return masked.squeeze(0)  # (C, H, W)
