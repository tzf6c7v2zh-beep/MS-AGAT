# MS-AGAT 场景分类主模型训练工程｜正式版

本工程基于论文《Multi-Sparsity Adaptive Graph Attention Network for Indoor Scene Classification》的网络设计与训练流程，提供数据准备、检测缓存、模型训练和评估的一体化代码。使用 PyTorch 实现；不含预训练的MS-AGAT分类权重，也不包含数据集原始图像。

**模型规模**：默认配置为 `near_paper`，在 MIT-67（67个场景类别、153类检测词表）下，分类模型参数总数为 **29,462,832（约29.463M）**，统计口径不含冻结的YOLO-World检测器。

**功能范围**：原始数据划分 → 四角裁剪增强 → ResNet-152语义过滤 → YOLO-World-v2-S目标检测缓存 → ResNet-50视觉编码 + 自适应有向图 + 多稀疏度图注意力 + 三策略图池化 → 联合分类与监督对比训练 → 验证、测试、单图预测。

**交付范围**：主模型训练与推理功能；不包含消融实验、鲁棒性测试、速度对比或额外基线实验。

## 1. 工程结构与论文方法对应

参考论文：*Multi-Sparsity Adaptive Graph Attention Network for Indoor Scene Classification*（35页校订稿）。

| 文件 | 功能 | 论文来源 |
|---|---|---|
| `scripts/prepare_splits.py` | 原图分层70/10/20；优先复用既有划分 | §4.1，p.10 |
| `scripts/augment_filter.py` | 四角0.7W×0.7H裁剪；按类ResNet-152过滤 | §3.8，式22–25，p.9 |
| `configs/vocabulary_153.json`, `vocabulary_163.json` | 153/163词表与严格ID顺序 | 附录B，pp.26–30 |
| `scripts/cache_detections.py` | YOLO-World-v2-S、640、conf=0.10、classwise NMS IoU=0.50 | §3.3，p.5 |
| `msagat/model.py` | 71维节点；有向边评分；Top150、S=1/2/4；8头GAT；图池化 | §3.2–3.6，式1–17 |
| `msagat/model.py` | 单向对比和联合交叉熵 | §3.7，式18–21 |
| `scripts/train.py` | AdamW、SGDR、5种子、最佳验证模型及测试 | §4.1–4.2，pp.10–11 |
| `scripts/predict.py` | 用训练权重进行一张新图的完整分类 | 基于方法与部署需求补充 |
| `scripts/count_parameters.py` | 统计各模块注册参数量及与论文值的差距 | 核对§4.6参数表（不含冻结检测器） |
| `CONFIGURATION.md` | 模型配置、模块参数量和兼容性说明 | 工程配置说明 |

## 2. 环境安装

建议 Ubuntu 22.04, Python 3.10.14, NVIDIA GPU（Linux/Windows均可，示例以Linux为主）。建议与已有记录匹配：`torch==2.1.2+cu118`, `torchvision==0.16.2+cu118`。首先安装Torch：

```bash
python -m venv .venv
source .venv/bin/activate                # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

**重要兼容性修正**：历史环境记录的 `ultralytics==8.1.0` 版本中没有 YOLOWorld 类，无法直接执行该论文指定检测器；本包选用已确认存在 `YOLOWorld.set_classes()` 的 `ultralytics==8.1.20`。这与之前记录的软件版本有区别，应如实记入实验环境报告。第一次运行 `set_classes()` 可能需要自动安装 Ultralytics/CLIP 并下载其ViT-B/32权重，第一次运行分类器/过滤器也需要下载 torchvision 的ImageNet权重；可先准备好联网环境和权重缓存。

运行代码时，先切换至解压后的工程根目录（包含 `scripts/` 和 `msagat/`）。

## 3. 数据目录

把每个数据集按类别目录保存；举例：

```text
raw/MIT67/Images/
    airport_inside/xxx.jpg
    artstudio/xxx.jpg
    ...
    winecellar/yyy.jpg

raw/SUN397/
    a/abbey/abc.jpg
    w/wrestling_ring/indoor/def.jpg
    ...

raw/LS15/
    bedroom/xxx.jpg
    ...
```

SUN-397分类名采用相对于根目录的**完整父级路径**，例如 `w/wrestling_ring/indoor`，而非粗暴截取前两层。根路径不应包含 `train/val/test` 作为类别名；传入按类别排列的原始图像目录。

## 4. 全流程命令（MIT Indoor-67）

### 4.1 固定原图划分（随机种子42）

```bash
python scripts/prepare_splits.py --root /data/MIT67/Images --out work/mit67/splits --seed 42
```

**强烈建议**：如果你已有曾在原实验中使用的固定 `train.txt/val.txt/test.txt`，**不要重新划分**。把清单放入 `/data/my_fixed_lists/`，运行：

```bash
python scripts/prepare_splits.py --root /data/MIT67/Images --out work/mit67/splits \
    --existing-list-dir /data/my_fixed_lists
```

需要保证清单里是相对于 `--root` 的原图路径，三份没有重复并覆盖全部原图。对SUN-397和LS-15，同样更换根目录、工作目录。训练、验证和测试划分建议始终通过已保存清单固定。新建划分时，脚本按“类别排序→类别内打乱→70/10/20比例划分”的规则执行，并导出可复用清单。

### 4.2 训练集裁剪和语义过滤

```bash
python scripts/augment_filter.py --splits work/mit67/splits \
    --out work/mit67/filtered --batch-size 32 --workers 4 --device cuda
```

严格遵循公式：对**未裁剪训练原图**按类别提取ResNet-152的2048维向量，计算每类均值µ及原图到均值的平均余弦相似度阈值t；仅保留 `cos(f(crop),µ) > t` 的四角裁剪图，所有原始训练图保留。验证、测试图不参与过滤参考，不做裁剪。生成 `train_filtered.csv`、`val.csv`、`test.csv` 和 `filter_report.json`。

### 4.3 生成冻结检测缓存

```bash
python scripts/cache_detections.py --data work/mit67/filtered \
    --out work/mit67/detections_153 --vocab 153 \
    --weights yolov8s-worldv2.pt --device 0
```

先对**最终过滤后的训练集**及验证、测试原图离线运行检测，再训练CNN-GNN；缓存只含框、类ID、置信度、图像像素尺寸，图结构在每次分类前按可训练权重**在线重新计算**。脚本会阻止在词表或检测阈值不一致时误复用旧缓存。

### 4.4 五种子训练完整MS-AGAT

```bash
python scripts/train.py --data work/mit67/filtered \
    --cache work/mit67/detections_153 --out runs/mit67 \
    --vocab 153 --device cuda --batch-size 16 --epochs 40 \
    --seeds 42,123,456,789,2021 --pool-profile near_paper
```

只有主模型训练，不执行消融。40 epochs上限、patience=20、AdamW `lr=2e-4`、`weight_decay=1e-4`、余弦热重启 `T_0=10`, `T_mult=2`, `eta_min=1e-6`、梯度裁剪范数1.0、label smoothing=0.1、辅助损失系数0.4、单向对比损失系数0.05及温度0.10。

可加 `--deterministic` 尽量减少随机算子波动。**正式训练不要加 `--no-pretrained`**，该选项仅供离线测试。

默认使用 `--pool-profile near_paper`。模型权重保存 `model_config.pool_profile`，评估与预测阶段自动读取配置；兼容先前未保存此字段的模型文件（按 `minimal` 加载）。**29.463M参数规模对应MIT-67、67类场景、153类目标词表；其他数据集的分类头参数量不同。**

### 4.5 评估与单图预测

```bash
python scripts/evaluate.py --checkpoint runs/mit67/seed_42/best.pt \
    --data work/mit67/filtered --cache work/mit67/detections_153 \
    --out runs/mit67/recheck_seed42 --device cuda

python scripts/predict.py --checkpoint runs/mit67/seed_42/best.pt \
    --image /data/test_scene.jpg --weights yolov8s-worldv2.pt --device cuda --topk 5
```

输出：

```text
runs/mit67/
    seed_42/
        best.pt                 # 最佳验证Top-1权重
        last.pt                 # 最后一个epoch的模型权重（不含优化器状态，不能精确断点续训）
        history.csv             # 各epoch损失、验证准确率和学习率
        summary.json           # 最优epoch和测试结果
        test_per_class.csv      # 分类别P/R/F1/Support
        test_predictions.csv    # 每张原图的真实标签和预测标签
    seed_123/ ...
    seed_456/ ...
    seed_789/ ...
    seed_2021/ ...
    all_seed_summary.json       # 五种子均值及样本标准差(n-1)
```

## 5. SUN-397与LS-15

模型分类输出维度由 `class_to_idx.json` **自动识别**：MIT-67使用67类，SUN-397使用397类，LS-15使用15类，三个数据集分别训练。目标检测词表与**场景分类类别数是两个不同概念**。

默认使用153类标准目标词表；LS-15另支持163类扩展检测词表，使用 **`--vocab 163`** 分别生成新缓存和训练：

```bash
python scripts/cache_detections.py --data work/ls15/filtered \
    --out work/ls15/detections_163 --vocab 163
python scripts/train.py --data work/ls15/filtered --cache work/ls15/detections_163 \
    --out runs/ls15_ext163 --vocab 163
```

LS-15扩展10类：mountain、highway、tall building、tree、grass、sky、cloud、water、vehicle、bridge，ID153–162。此设置带有目标数据集语义先验，不应与153词表混为一谈。

## 6. 实现细节与配置

1. 输入与归一化：分类ResNet-50使用`Resize(224,224)`+ImageNet均值方差；ResNet-152语义过滤使用短边256、中心224裁剪+ImageNet归一化，预训练权重采用`IMAGENET1K_V1`。
2. 几何关系：中心距离按图像对角线归一化，`relative overlap = intersection/area_i`，`area ratio = area_i/area_j`。
3. 图注意力与图池化：GAT使用ELU激活；自环权重为1；图池化依次计算attention、mean、max向量并等权融合。默认评分网络为`512→1024→880→1`，可用`--pool-profile minimal`切换`512→128→1`配置。
4. 全连接候选对完成评分后，TopK截断是不可微的离散选择，**保留下来的权重仍参与梯度传播**；框坐标本身不可训练。
5. 模型选择：验证Top-1最高的epoch保存为`best.pt`；验证Top-1相同时，优先采用验证损失更低的权重。
6. 学习率与检测：余弦退火热重启按每个mini-batch的小数epoch更新；YOLO检测设置`max_det=300`。
7. 数据划分：使用已固定的原图划分清单时，始终优先通过`--existing-list-dir`加载。

训练精度由实际数据、预训练权重及运行环境决定。对比学习损失按公式采用**单向CNN→GNN、按anchor求和、不除以batch size**的实现。

## 7. 离线自检

```bash
python -m unittest discover -s tests -v
python -m compileall -q msagat scripts tests
```

离线测试包括：附录B索引对齐、数据集划分不泄漏、33节点三分支183/108/70条边（含自环）、对比损失按batch sum、空检测图像及前反向梯度传播。测试不会运行实际YOLO检测，也不会下载ImageNet或YOLO权重。

## 8. 运行提示

- 第一次下载模型权重需要网络；没有GPU时训练/过滤会显著变慢。
- Windows上若DataLoader worker启动异常，改为 `--workers 0`；若CUDA显存不足，优先减小 `--batch-size`，但需要说明这改变论文优化设置与对比损失的总规模。
- 数据集大时，所有裁剪、ResNet-152过滤与YOLO检测需要大量处理时间和磁盘空间。需要严格区分预处理耗时和训练耗时。
- 若出现预训练模型权重解码/载入失败，先核查Torch、Torchvision、Ultralytics以及所下载的 `.pt` 文件；不要直接加载不可信第三方权重。
- 本项目没有提供真实MIT/SUN/LS图像、第三方YOLO权重或训练checkpoint；请通过授权/原始来源获取。

## 9. 模型参数统计

```bash
# MIT-67、153类目标词表的默认模型
python scripts/count_parameters.py

# 其他场景类别数
python scripts/count_parameters.py --num-classes 397 --vocab-size 153
```

| 组件 | 参数量 |
|---|---:|
| ResNet-50视觉主干 | 23,508,032 |
| CNN特征投影 | 2,626,048 |
| 自适应图网络与图池化 | 2,293,098 |
| 特征融合 | 525,824 |
| 主分类器 | 435,523 |
| 辅助分类器 | 74,307 |
| **分类模型总参数（不含冻结YOLO）** | **29,462,832** |

参数数量由脚本逐模块计算并输出。更多配置及模型加载说明见 `CONFIGURATION.md`。

## 10. 测试与交付说明

- 已完成7项离线单元测试，覆盖词表索引、划分隔离、图边数量、对比损失、模型前向与梯度传播等。
- 已使用小型模拟数据检查训练、checkpoint保存/加载及独立评估流程。
- 真实YOLO-World检测、完整数据集语义过滤和MIT-67、SUN-397、LS-15正式实验需结合实际图像和预训练权重运行。
- 工程不包含原始数据集、第三方模型权重和训练完成的分类模型参数。
