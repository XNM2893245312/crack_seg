import matplotlib

# 设置后端，防止在没有图形界面的服务器上报错
matplotlib.use('agg')
import matplotlib.pyplot as plt
import time
import json
import os
import numpy as np


class TrainingLogger:
    def __init__(self, log_dir):
        self.log_dir = log_dir
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)

        self.plot_save_path = os.path.join(log_dir, "training_progress.png")
        self.json_save_path = os.path.join(log_dir, "training_log.json")

        # 初始化日志字典
        self.history = {
            'epochs': [],
            'train_loss': [],
            'train_iou': [],
            'train_f1': [],
            'val_loss': [],  # 如果没有验证集，这些列表会保持为空或填充None
            'val_iou': [],
            'val_miou': [],
            'val_f1': [],
            'val_clDice': [],  # 【新增】用于存放每轮验证集的骨架连通性
            'val_HD95': [],  # 【新增】用于存放每轮验证集的边界距离
            'learning_rates': [],
            'epoch_duration': [],
            'ema_iou': []  # IoU的指数移动平均，用于观察趋势
        }

    def update(self, epoch, train_loss, train_iou, train_f1, lr, duration,
               val_loss=None, val_iou=None, val_f1=None, val_clDice=None, val_HD95=None, val_miou=None):
        """
        更新一轮的训练数据
        """
        self.history['epochs'].append(epoch)
        self.history['train_loss'].append(train_loss)
        self.history['train_iou'].append(train_iou)
        self.history['train_f1'].append(train_f1)
        self.history['learning_rates'].append(lr)
        self.history['epoch_duration'].append(duration)

        # 处理验证集数据
        if val_loss is not None:
            self.history['val_loss'].append(val_loss)
            self.history['val_iou'].append(val_iou)
            self.history['val_f1'].append(val_f1)
            # 【核心修改】：只有当验证集存在时，才把宝贵的拓扑指标记录进去
            if val_clDice is not None:
                self.history['val_clDice'].append(val_clDice)
            if val_HD95 is not None:
                self.history['val_HD95'].append(val_HD95)
            if val_miou is not None:
                self.history['val_miou'].append(val_miou)

            # 计算 EMA (Exponential Moving Average) 基于验证集 IoU
            current_metric = val_iou
        else:
            # 如果没有验证集，用训练集 IoU 计算 EMA
            current_metric = train_iou

        # 计算 EMA (平滑曲线)
        if len(self.history['ema_iou']) == 0:
            self.history['ema_iou'].append(current_metric)
        else:
            # 0.9 是平滑系数，越接近 1 越平滑
            prev_ema = self.history['ema_iou'][-1]
            new_ema = prev_ema * 0.9 + current_metric * 0.1
            self.history['ema_iou'].append(new_ema)

        # 每次更新都保存到 JSON，防止中断
        self.save_json()

    def plot_progress(self):
        """
        绘制训练进度图 (仿 nnU-Net 风格)
        """
        epochs = self.history['epochs']
        if len(epochs) == 0:
            return

        # 创建 3 行 1 列的画布
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 18))

        # --- 子图 1: Loss 和 Metrics (IoU/F1) ---
        # 绘制 Loss (左轴)
        ax1.plot(epochs, self.history['train_loss'], 'b-', label='Train Loss', linewidth=2)
        if self.history['val_loss']:
            ax1.plot(epochs, self.history['val_loss'], 'r-', label='Val Loss', linewidth=2)
        ax1.set_ylabel('Loss')
        ax1.set_xlabel('Epoch')
        ax1.grid(True, which='both', linestyle='--', alpha=0.5)
        ax1.legend(loc='upper left')

        # 绘制 IoU/F1 (右轴)
        ax1_right = ax1.twinx()
        ax1_right.plot(epochs, self.history['train_iou'], 'g--', label='Train IoU', alpha=0.5)
        if self.history['val_iou']:
            ax1_right.plot(epochs, self.history['val_iou'], 'm--', label='Val IoU', alpha=0.5)
            # 绘制平滑后的 EMA IoU (实线，加粗)
            ax1_right.plot(epochs, self.history['ema_iou'], 'm-', label='Val IoU (EMA)', linewidth=3)
        else:
            ax1_right.plot(epochs, self.history['ema_iou'], 'g-', label='Train IoU (EMA)', linewidth=3)

        ax1_right.set_ylabel('Score (IoU/F1)')
        ax1_right.legend(loc='upper right')
        ax1.set_title('Training Progress: Loss & Metrics')

        # --- 子图 2: 耗时 (Duration) ---
        ax2.plot(epochs, self.history['epoch_duration'], 'b-', linewidth=2, label='Duration (s)')
        ax2.set_ylabel('Time [s]')
        ax2.set_xlabel('Epoch')
        ax2.grid(True)
        ax2.legend()
        ax2.set_title('Epoch Duration')

        # --- 子图 3: 学习率 (Learning Rate) ---
        ax3.plot(epochs, self.history['learning_rates'], 'k-', linewidth=2, label='Learning Rate')
        ax3.set_ylabel('LR')
        ax3.set_xlabel('Epoch')
        ax3.set_yscale('log')  # 学习率通常用对数坐标看
        ax3.grid(True, which='both', linestyle='--', alpha=0.5)
        ax3.legend()
        ax3.set_title('Learning Rate Schedule')

        plt.tight_layout()
        fig.savefig(self.plot_save_path, dpi=100)
        plt.close(fig)

    def save_json(self):
        with open(self.json_save_path, 'w') as f:
            json.dump(self.history, f, indent=4)