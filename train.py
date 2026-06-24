"""
    python train.py --dataroot ./dataset --name experiment_name
    python train.py --model_type MobileNetV4ConvSmall
    python train.py --model_type MobileNetV4ConvMedium --no_tffa
    python train.py --continue_train --model_path ./checkpoints/xxx/latest.pth
"""

import os
import sys
import time
import random
import datetime
import copy

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np

from options.train_options import TrainOptions
from data import create_dataloader
from models import MobileNetV4TFFA
from validate import validate


class ModelEMA:
    """
    模型参数指数移动平均 (参照 timm.utils.ModelEma)
    EMA维护一份模型参数的滑动平均副本,验证/测试时使用EMA参数,可提升模型泛化能力,减少过拟合
    
    Args:
        model: 原始模型
        decay: 衰减率，越大则更新越慢 (0.999 或 0.9999)
    """
    
    def __init__(self, model, decay=0.999):
        self.ema = copy.deepcopy(model)
        self.ema.eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)
    
    @torch.no_grad()
    def update(self, model):
        for ema_p, model_p in zip(self.ema.parameters(), model.parameters()):
            ema_p.data.mul_(self.decay).add_(model_p.data, alpha=1.0 - self.decay)
        for ema_b, model_b in zip(self.ema.buffers(), model.buffers()):
            ema_b.data.copy_(model_b.data)


def seed_torch(seed=1029):
    """设置随机种子"""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False


def get_val_opt(opt, val_dataroot):
    """获取验证配置"""
    val_opt = copy.deepcopy(opt)
    val_opt.dataroot = '{}/'.format(val_dataroot)
    val_opt.isTrain = False
    val_opt.no_resize = False
    val_opt.no_crop = False
    val_opt.serial_batches = True
    return val_opt


class Trainer:
    """训练器类"""
    
    def __init__(self, opt):
        self.opt = opt
        self.model = self._build_model()
        self.criterion = nn.BCEWithLogitsLoss()
        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()
        self.total_steps = 0
        self.loss = 0
        self.lr = opt.lr
        self.use_amp = getattr(opt, 'use_amp', True)
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)
        self.label_smoothing = getattr(opt, 'label_smoothing', 0.05)
        
        if self.label_smoothing > 0:
            print(f'[Label Smoothing] ε={self.label_smoothing} (real→{0.5*self.label_smoothing:.3f}, fake→{1.0-0.5*self.label_smoothing:.3f})')
        
        if not getattr(opt, 'no_ema', False):
            self.ema = ModelEMA(self.model, decay=getattr(opt, 'ema_decay', 0.999))
            print(f'[EMA] 已启用, decay={opt.ema_decay}')
        else:
            self.ema = None
    
    def _build_model(self):
        """构建模型"""
        model = MobileNetV4TFFA(
            model_type=self.opt.model_type,
            num_classes=self.opt.num_classes,
            tffa_channels=self.opt.tffa_channels,
            stride=self.opt.stride,
            high_freq_scale=self.opt.high_freq_scale,
            learnable_wavelet=self.opt.learnable_wavelet,
            wavelet_type=self.opt.wavelet_type,
            multi_wavelet=self.opt.multi_wavelet,
            dwt_levels=self.opt.dwt_levels,
            use_tffa=self.opt.use_tffa,
            use_conv0=self.opt.use_conv0,
            use_spatial_branch=self.opt.use_spatial_branch,
            use_fourier_branch=self.opt.use_fourier_branch,
            use_wavelet_branch=self.opt.use_wavelet_branch,
            spatial_type=self.opt.spatial_type,
            dropout=self.opt.dropout
        )
        
        model = model.cuda()
        
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f'\n[模型信息]')
        print(f'  - 模型类型: {self.opt.model_type}')
        print(f'  - 启用TFFA: {self.opt.use_tffa}')
        print(f'  - 启用conv0: {self.opt.use_conv0}')
        print(f'  - 总参数量: {total_params:,} ({total_params/1e6:.2f}M)')
        print(f'  - 可训练参数量: {trainable_params:,} ({trainable_params/1e6:.2f}M)')
        
        return model
    
    def _build_optimizer(self):
        """构建优化器"""
        if self.opt.optimizer == 'adam':
            optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.opt.lr,
                betas=(self.opt.beta1, 0.999),
                weight_decay=self.opt.weight_decay
            )
        elif self.opt.optimizer == 'adamw':
            optimizer = optim.AdamW(
                self.model.parameters(),
                lr=self.opt.lr,
                betas=(self.opt.beta1, 0.999),
                weight_decay=self.opt.weight_decay
            )
        elif self.opt.optimizer == 'sgd':
            optimizer = optim.SGD(
                self.model.parameters(),
                lr=self.opt.lr,
                momentum=0.9,
                weight_decay=self.opt.weight_decay
            )
        else:
            raise ValueError(f'不支持的优化器类型: {self.opt.optimizer}')
        
        print(f'[优化器] {self.opt.optimizer.upper()}, lr={self.opt.lr}, wd={self.opt.weight_decay}')
        return optimizer
    
    def _build_scheduler(self):
        """构建学习率调度器"""
        if self.opt.scheduler == 'cosine':
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.opt.niter,
                eta_min=getattr(self.opt, 'lr_min', 1e-6)
            )
        else:
            scheduler = None
        
        return scheduler
    
    def set_input(self, data):
        """设置输入数据"""
        self.images = data[0].cuda()
        self.labels = data[1].float().cuda()
    
    def optimize_parameters(self):
        """优化参数"""
        self.model.train()
        self.optimizer.zero_grad()
        
        with torch.amp.autocast('cuda', enabled=self.use_amp):
            outputs = self.model(self.images)
            labels = self.labels
            if self.label_smoothing > 0:
                labels = labels * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
            self.loss = self.criterion(outputs.squeeze(1), labels)
        
        self.scaler.scale(self.loss).backward()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.opt.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        
        if self.ema is not None:
            self.ema.update(self.model)
    
    def adjust_learning_rate(self, min_lr=1e-6):
        """手动衰减学习率 (参照NPR)"""
        for param_group in self.optimizer.param_groups:
            param_group['lr'] *= self.opt.lr_gamma
            if param_group['lr'] < min_lr:
                param_group['lr'] = min_lr
        self.lr = self.optimizer.param_groups[0]['lr']
        print(f'  学习率衰减: {self.lr / self.opt.lr_gamma:.2e} → {self.lr:.2e}')
    
    def train(self):
        """设置为训练模式"""
        self.model.train()
    
    def eval(self):
        """设置为评估模式"""
        self.model.eval()
    
    def _load_checkpoint(self, model_path):
        """加载检查点"""
        if not model_path:
            save_dir = os.path.join(self.opt.checkpoints_dir, self.opt.name)
            model_path = os.path.join(save_dir, 'latest.pth')
        
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location='cuda')
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint.get('epoch', 0)
            
            if self.ema is not None and 'ema_state_dict' in checkpoint:
                self.ema.ema.load_state_dict(checkpoint['ema_state_dict'])
                print(f'[加载] EMA权重已从检查点恢复')
            elif self.ema is not None:
                self.ema.ema.load_state_dict(checkpoint['model_state_dict'])
                print(f'[加载] EMA权重从模型权重初始化')
            
            print(f'[加载] 从 {model_path} 恢复训练，起始 epoch: {start_epoch}')
            return start_epoch
        else:
            print(f'[警告] 找不到检查点文件: {model_path}，从头开始训练')
            return 0
    
    def save_networks(self, epoch):
        """保存模型"""
        save_dir = os.path.join(self.opt.checkpoints_dir, self.opt.name)
        os.makedirs(save_dir, exist_ok=True)
        
        model_config = {
            'model_type': self.opt.model_type,
            'num_classes': self.opt.num_classes,
            'tffa_channels': self.opt.tffa_channels,
            'stride': self.opt.stride,
            'high_freq_scale': self.opt.high_freq_scale,
            'learnable_wavelet': self.opt.learnable_wavelet,
            'wavelet_type': self.opt.wavelet_type,
            'multi_wavelet': self.opt.multi_wavelet,
            'dwt_levels': self.opt.dwt_levels,
            'use_tffa': self.opt.use_tffa,
            'use_conv0': self.opt.use_conv0,
            'use_spatial_branch': self.opt.use_spatial_branch,
            'use_fourier_branch': self.opt.use_fourier_branch,
            'use_wavelet_branch': self.opt.use_wavelet_branch,
            'spatial_type': self.opt.spatial_type,
            'dropout': self.opt.dropout,
        }
        
        save_dict = {
            'epoch': epoch if isinstance(epoch, int) else 0,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'model_config': model_config,
        }
        
        if self.ema is not None:
            save_dict['ema_state_dict'] = self.ema.ema.state_dict()
        
        save_path = os.path.join(save_dir, f'{epoch}.pth')
        torch.save(save_dict, save_path)
        
        latest_path = os.path.join(save_dir, 'latest.pth')
        torch.save(save_dict, latest_path)
        
        print(f'[保存] 模型已保存: {save_path}')


def main():
    opt = TrainOptions().parse()
    seed_torch(opt.seed)
    
    Valdataroot = os.path.join(opt.dataroot, opt.val_split)
    opt.dataroot = '{}/{}/'.format(opt.dataroot, opt.train_split)
    
    print('  '.join(list(sys.argv)))
    
    val_opt = get_val_opt(opt, Valdataroot)
    
    data_loader = create_dataloader(opt)
    val_loader = create_dataloader(val_opt)
    
    train_writer = SummaryWriter(os.path.join(opt.checkpoints_dir, opt.name, "train"))
    val_writer = SummaryWriter(os.path.join(opt.checkpoints_dir, opt.name, "val"))
    
    model = Trainer(opt)
    start_epoch = model._load_checkpoint(opt.model_path) if opt.continue_train else 0
    
    model.train()
    print(f'cwd: {os.getcwd()}')
    
    for epoch in range(start_epoch, opt.niter):
        epoch_start_time = time.time()
        epoch_iter = 0
        
        for i, data in enumerate(data_loader):
            model.total_steps += 1
            epoch_iter += opt.batch_size
            
            model.set_input(data)
            model.optimize_parameters()
            
            if model.total_steps % opt.loss_freq == 0:
                print("{} Train loss: {} at step: {} lr {}".format(
                    time.strftime("%Y_%m_%d_%H_%M_%S", time.localtime()),
                    model.loss.item(), model.total_steps, model.lr))
                train_writer.add_scalar('loss', model.loss.item(), model.total_steps)
        
        if opt.scheduler == 'step' and epoch % opt.delr_freq == 0 and epoch != 0:
            model.adjust_learning_rate()
        elif opt.scheduler == 'cosine':
            if model.scheduler is not None:
                model.scheduler.step()
                model.lr = model.optimizer.param_groups[0]['lr']
        
        model.eval()
        try:
            val_model = model.ema.ema if model.ema is not None else model.model
            acc, ap = validate(val_model, val_opt, val_loader)[:2]
            val_writer.add_scalar('accuracy', acc, model.total_steps)
            val_writer.add_scalar('ap', ap, model.total_steps)
            ema_tag = ' (EMA)' if model.ema is not None else ''
            print(f"(Val @ epoch {epoch}{ema_tag}) acc: {acc:.6f}; ap: {ap:.6f}")
        except Exception as e:
            print(f"(Val @ epoch {epoch}) 验证失败: {e}")
        model.train()
        
        if (epoch + 1) % opt.save_epoch_freq == 0 or epoch == opt.niter - 1:
            model.save_networks(epoch)
    
    train_writer.close()
    val_writer.close()


if __name__ == '__main__':
    main()
