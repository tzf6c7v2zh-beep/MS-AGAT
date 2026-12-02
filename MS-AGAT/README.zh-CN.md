# MS-AGAT

室内场景分类的多稀疏度自适应图注意力网络。

完整安装与运行命令见[英文首页](README.md)，模型参数见[配置说明](CONFIGURATION.md)，训练配置用法见[训练指南](docs/TRAINING_CONFIG.md)。

## 包含内容

主模型训练、评估与预测代码，三个数据集的固定划分清单，153/163类检测词表，裁剪质量筛查与语义过滤流程，独立主模型训练配置，以及补充实验数据。

## 训练入口

完成数据准备和检测缓存后，运行：

```bash
python scripts/train_from_config.py --dry-run
python scripts/train_from_config.py --experiment mit67_153
```

还支持 sun397_153、ls15_153 和 ls15_163。路径与训练参数在 configs/msagat_main_train.yaml 中设置。

## 数据处理

固定原图划分 → 每张训练原图生成四张裁剪 → CleanVision低信息检测与Pillow解码检查 → 人工复核 → ResNet-152语义过滤 → 合并原图与保留裁剪 → 检测缓存 → 训练与评估。

质量筛查仅针对训练裁剪，全部训练原图予以保留。启用 low_information 和解码检查，不启用模糊、明暗、灰度、重复或尺寸检测。人工复核 review.csv 中的 pending 行，填写 keep/drop；剔除时必须填写理由。默认使用 CleanVision 0.3.7 默认阈值和无损PNG，参数记录于 screening_metadata.json。

## 资源与验证

本包不含数据集图像、训练完成的MS-AGAT权重、已报告实验的逐裁剪人工复核记录或完整图像级预测文件。补充数据包含实验设置和汇总结果；CLIP/Swin训练程序及消融、扰动实验程序不在本包范围内。

发布验证包括离线测试、配置检查和划分审计，不包含完整基准训练。详见[验证记录](docs/RELEASE_20261202.md)和[资源索引](docs/REPRODUCIBILITY.md)。

更新后的逐类别F1均值汇总为94.64%；0.33为已报告的跨运行样本标准差，不能从逐类别均值重新计算。
