# ACMF 裂缝分割

默认配置使用冻结的 DINOv3 ViT-L/16、四层自适应融合和子像素解码器。训练和验证均从本地加载同一份 DINOv3 权重。代码不会联网下载权重。

## 快速运行

使用 Python 3.10 及以上版本，已在 PyTorch 2.6 环境检查。需要 torch、numpy、opencv-python、scipy、scikit-image 和 tqdm。直接使用本目录下的 dinov3 源码。无需额外安装 torchvision、MedPy 和 segmentation-models-pytorch。

以下 PowerShell 命令中的权重路径为示例，请使用实际的官方 ViT-L/16 原始 state_dict 文件。训练代码严格匹配键名和形状，支持本地改名的 .pth。仅有旧版 ACMF 的训练快照无法替代原始主干权重。

```powershell
Set-Location D:\CRACK\adaptive_fusion
$py = 'D:\anaconda3\envs\yolo11\python.exe'
$weights = '.\weights\dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth'
& $py test_acmf.py
& $py train.py --weights $weights --manifest grouped.csv
```

训练开始时会打印本次运行目录。下例取最近一次运行，多个实验并行时请直接指定目标目录。

```powershell
$run = (Get-ChildItem .\runs -Directory | Sort-Object CreationTime -Descending | Select-Object -First 1).FullName
& $py validate.py "$run\best.pt" --save-masks
& $py validate.py "$run\best.pt" --split test
& $py train.py --resume "$run\last.pt"
```

只在确定模型和阈值后进行最终测试。续训读取 last.pt 中的原配置、轮次、优化器、早停状态和数据清单。训练结束后的 last.pt 不会额外增加训练轮数。验证支持用 `--data` 和 `--weights` 重新指定迁移后的数据根目录和相同的主干权重。

## 数据划分

默认数据位置为相邻目录 `..\DinoUNet-main\dataset`。每个划分含同名的 images 和 masks 文件。图像以 RGB 读入，标签支持 0/1 和 0/255。图像边长须为 16 的正整数倍。

- 默认数据目录使用随附的 grouped.csv。它将本地 train 和 val 共 9,159 对样本按约 70/15/15 重新分组，实际为 6,410 / 1,377 / 1,372。仅改变清单引用，原文件未移动。CSV 中 image 是原始相对路径，split 是实验划分。
- make_split.py 根据已知来源的文件名尾部坐标推断原图编号，合并完全相同文件关联到的组，按来源分配。新数据命名规则需核实 CROP_FIELDS。该方法无法排除所有相邻帧或不同编码的近重复图。新 test 取自曾用于开发的历史数据，不能据此声称外部独立测试。
- `--folders` 直接用原有 train/val 和可选的 test 文件夹。原本地划分存在重复和同源风险。指定其他 `--data` 时默认走文件夹，也可以显式传入对应的 `--manifest`。有官方测试划分的数据集请保留原划分。
- `python make_split.py --data 数据目录 --output 新清单.csv` 仅处理 train、val 文件夹。它不读取已有 test 文件夹。

## 模型与对照

| 参数 | 可选值 | 说明 |
|---|---|---|
| --fusion | last / mean / adaptive / acmf | 末层 / 四层等权 / 空间权重 / 空间权重加 Sobel |
| --decoder | subpixel / conv / mlp / aspp | 子像素 / 3×3 / 1×1 / 多膨胀率上下文加 Conv |
| --hidden | 128 | 融合权重网络中间宽度，设 520 可对照旧宽度 |
| --backbone | dinov3_vitl16 等 | 需与权重架构一致，详见 train.py --help |
| --edge-weight | 0.4 | 形态学边缘 BCE 系数 |
| --topo-weight | 0 | 非零时加入 soft-clDice，建议单独消融 |

四个解码器都只接收一张 1/16 融合特征，统一为 128→96→64→32→16 通道和 mask、edge 双头。aspp 是受控的空洞卷积分支对照，不含旧版 DeepLab 的 ResNet 分支。旧版解码器文件保留供查阅，新入口只调用 decoders.py。模型可通过 `model(images, return_weights=True)["weights"]` 返回各层权重。

```powershell
foreach ($head in 'conv','mlp','aspp','subpixel') {
    & $py train.py --weights $weights --manifest grouped.csv --decoder $head --seed 42
}
```

标准训练采用 512×512，批量 2，累积 8 步，满组有效批量 16。默认 100 轮，前 5 轮预热，随后余弦衰减，连续 15 轮前景 IoU 不提升就停止。支持 BF16 的 CUDA 设备自动启用混合精度，传入 --fp32 可关闭。数据增强为成对旋转、翻转及图像亮度和对比度调整。Windows 下希望减少数据进程启动开销时可试 --workers 0。

## 输出与评估口径

每次新训练写到 runs 下独立目录。config.json、splits.json、history.jsonl 记录配置、数据划分、逐轮学习率和验证指标。best.pt 按验证集前景 IoU 保存，last.pt 供断点续训。两者仅保存融合模块和解码器的权重，须保留原 DINOv3 文件。

训练期逐轮验证计算实际损失、像素混淆矩阵和图像级误报、漏检率。独立 validate.py 额外计算正样本 clDice 和双非空 HD95，写入 metrics.json。阈值默认 0.5，--tta 可平均原图及水平翻转的 logits，--save-masks 输出实际用于统计的二值掩码。所有距离和掩码均在模型输入尺度上。

- IoU、F1、Precision 和 Recall 基于全局像素统计，mIoU 为前景和背景 IoU 的平均。
- miss_rate 为正样本中预测与真值完全没有交集的比例。false_alarm_rate 为空标签图像中出现任一前景预测的比例。
- clDice 只对真值非空图取平均，空预测记 0。HD95 只对双方均非空的图计算，以像素为单位并报告有效数。无可用距离时输出 null。

## 代码入口

acmf_model.py 负责权重加载、冻结和特征融合，decoders.py 实现解码器，crack_data.py 和 crack_loss.py 管理数据与监督。train.py 与 validate.py 共享同一套评估逻辑。test_acmf.py 使用小型模拟主干检查梯度、形状、细线响应与空掩码处理，不衡量分割精度。
