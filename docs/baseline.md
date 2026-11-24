# 基线实验记录

本文件记录每次跑通的实验结果与命令，作为后续融合模型、溯源模型的对照基线。
**表中数字只用于验证工程链路是否打通，不写入正式实验表格**（原因见「结果解读」）。

## 第一次基线：CIFAKE 子集 + ResNet50 冻结特征 + 逻辑回归

- 日期：2026-11-23
- 数据：CIFAKE（返真 `data/test/REAL` 与 `data/test/FAKE` 各取 800 张，共 1600 张）
- 主干：torchvision `resnet50`（`ResNet50_Weights.IMAGENET1K_V2`），去掉分类头，输出 2048 维
- 特征：L2 归一化
- 分类器：StandardScaler + LogisticRegression（`class_weight="balanced"`，`max_iter=2000`）
- 切分：按标签分层 7:3，随机种子 42

命令（工作目录 `ai/`）：

```bat
python -m src.features --root data/test --out out/feat_test --limit 800 --backend torchvision
python -m src.probe --feat out/feat_test.npz --out models/probe.joblib
```

结果：

| 数据 | 样本数 | ACC | AUC | AP |
| --- | --- | --- | --- | --- |
| 训练集 | 1120 | 1.0000 | 1.0000 | 1.0000 |
| 测试集 | 480 | 0.8688 | 0.9336 | 0.9394 |

耗时：特征提取 77.7 s（1600 张，CPU），折合单张约 50 ms。

## 结果解读

- 训练集三项指标全是 1.0000，说明模型对训练特征完全过拟合；**只能看测试集那一行**。
  早期版本 `probe.py` 直接在训练集上评测，报出的数字是虚高的，现已改为训练/测试分开输出。
- CIFAKE 的图像为 32×32，由 Stable Diffusion 1.4 生成后下采样，与真实场景（高清、多生成器）
  差距很大，因此该数字明显偏高，仅代表「链路可用」。
- 下一步必须在 GenImage（512×512，多种生成器）上重跑，并按生成器做留出评估，才能得到
  可用于报告的泛化指标。

## 工程结论

1. 读图 → 提特征 → 训练 → 评测 → 保存模型的整条链路已跑通。
2. timm 的权重托管在 Hugging Face，当前网络不可达；`features.py` 新增 `--backend torchvision`
   后端，权重改从 `download.pytorch.org` 获取，二者特征维度一致，可无缝替换。
3. 服务端 `/health` 仍为 `mock`，需要把 `models/probe.joblib` 换成线上格式（或改用
   `models/detector.joblib` / `models/fusion.joblib`）后才会切到 `real` 模式。

## 第二次基线：全量数据 + 双分支融合

- 日期：2026-11-23
- 数据：`data/raw` 全量 20000 张（real 10000、sd14 10000），来自 CIFAKE 训练划分
- 空域：torchvision ResNet50 冻结特征，2048 维，特征提取耗时 954.9 s（单张约 48 ms）
- **后端口径：本文所有数字均由 `--backend torchvision` 产出（权重 `ResNet50_Weights.IMAGENET1K_V2`）**。
  timm 后端用的是 `resnet50.a1_in1k`，权重不同、特征空间不同（同一张图的余弦相似度仅约 0.1），
  **两种后端的特征不可混用，也不可跨后端比较指标**。复现本文数字必须指定 `--backend torchvision`。
- 频域：`freq_features --align` 按空域缓存逐行对齐，128×128 幅度谱展平为 16384 维，耗时 11.8 s
- 切分：按标签分层 7:3，seed 42

命令（工作目录 `ai/`）：

```bat
python -m src.features --root data/raw --out out/feat_raw --backend torchvision
python -m src.freq_features --align out/feat_raw.npz --out out/freq_raw
python -m src.probe --feat out/feat_raw.npz --out models/probe.joblib
python -m src.fusion --spatial out/feat_raw.npz --freq out/freq_raw.npz --out models/detector.joblib --max-samples 5000
```

结果：

| 模型 | 训练集 ACC | 测试集 ACC | 测试集 AUC | 测试集 AP |
| --- | --- | --- | --- | --- |
| 空域单分支（20000 张，测试 6000） | 0.9966 | 0.8817 | 0.9525 | 0.9471 |
| 双分支融合（每类 5000 张，测试 3000） | 1.0000 | 0.8953 | 0.9587 | 0.9565 |

融合分支比单分支测试集 AUC 提升约 0.006，ACC 提升约 0.014。提升幅度不大，原因是
CIFAKE 图像只有 32×32，频域高频信息在下采样时已大量丢失；换到 512×512 的 GenImage 后
频域分支的贡献应会明显变大，这也是后续要验证的重点。

## 服务接入验证（2026-11-23）

- `models/detector.joblib` 放入后，`GET /health` 返回 `mode: real`
- 实测：`sd14` 样本 score=0.994 → fake；`real` 样本 score=0.000 → real
- 单张推理耗时：首张约 526 ms（含主干懒加载），之后约 49 ms
- 三视图中频谱图、残差图正常返回；热力图为 `null`，因为尚未安装可选依赖
  `pytorch-grad-cam`，属预期降级
