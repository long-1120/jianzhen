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
