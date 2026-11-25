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

## 第三次基线：GenImage 全量 + 留一生成器（2026-11-24）

- 数据：`data/raw_gi` 共 23328 张（`real` 5828 张，另 7 种生成器各 2500 张：
  `adm`、`biggan`、`glide`、`midjourney`、`sd15`、`vqdm`、`wukong`），512×512
  来源：Kaggle `cartografia/unbiased-tiny-genimage`
- 空域：torchvision ResNet50 冻结特征，2048 维，23328 张耗时 1133.7 s
- 频域：`freq_features --align`，128×128 幅度谱展平 16384 维，耗时 478.2 s
- 切分：按标签分层 7:3，seed 42

命令（工作目录 `ai/`）：

```bat
python -m src.features --root data/raw_gi --out out/feat_gi --backend torchvision
python -m src.freq_features --align out/feat_gi.npz --out out/freq_gi
python -m src.probe --feat out/feat_gi.npz --out models/probe_gi.joblib
python -m src.fusion --spatial out/feat_gi.npz --freq out/freq_gi.npz --out models/detector_gi.joblib
```

同分布结果：

| 模型 | 训练集 ACC | 测试集 ACC | 测试集 AUC | 测试集 AP |
| --- | --- | --- | --- | --- |
| 空域单分支 | 0.9957 | 0.9146 | 0.9551 | 0.9794 |
| 双分支融合 | 1.0000 | 0.9666 | 0.9946 | 0.9977 |

融合比空域 AUC 提升 0.0395（CIFAKE 上仅 0.006），验证了「小图高频信息丢失、
大图频域分支才有效」的判断。

留一生成器（leave-one-generator-out）：训练时完全排除被留出的生成器，测试只用它
和被切出的真实图。三种配置由 `src/eval_loo.py` 以同一口径产出：

| 留出的生成器 | 仅空间 AUC | 仅频域 AUC | 双分支 AUC |
| --- | --- | --- | --- |
| adm | 0.9057 | 0.9356 | 0.9782 |
| biggan | 0.9767 | 0.9839 | 0.9880 |
| glide | 0.9450 | 0.9795 | 0.9847 |
| midjourney | 0.8208 | 0.9548 | 0.9722 |
| sd15 | 0.9092 | 0.9821 | 0.9891 |
| vqdm | 0.8977 | 0.9875 | 0.9902 |
| wukong | 0.9032 | 0.9835 | 0.9923 |
| **平均** | **0.9083** | **0.9724** | **0.9850** |

口径说明：11/24 早间用临时脚本得到过一组更乐观的数字（空域 0.9395 / 融合 0.9898）。
该脚本未从训练集切出负类、也未按源图分组，评估偏松。上表改用 `src/eval_loo.py`：
每折从训练集的真实图中切出 20% 加入测试集作为负类，并从训练集移除，保证同一张
真实图不会同时出现在两侧。口径更严格，数值相应下降，**对外一律使用本表**。

结论：

1. 双分支在 7 种未见过的生成器上平均 AUC 0.9850，最低 midjourney 0.9722，说明模型
   学到的不是某一种生成器的指纹，而是更普遍的生成痕迹。
2. 频域在留一场景普遍优于空域（平均 0.9724 对 0.9083）。对 midjourney 提升最大
   （0.8208 → 0.9722），印证「风格化重绘后画面特征失灵、频谱仍留痕迹」的判断。
3. midjourney 在固定阈值 0.5 下的召回仍偏低，上线需按目标场景校准阈值，不能直接套 0.5。

复现命令：

```bat
python -m src.eval_loo --feat out/feat_gi.npz --out out/loo_spatial.csv
python -m src.eval_loo --feat out/freq_gi.npz --out out/loo_freq.csv
python -m src.eval_loo --feat out/feat_gi.npz --freq out/freq_gi.npz --out out/loo_fusion.csv
```

结果 CSV 属中间产物，不入库。

## 消融对比（2026-11-24）

同分布为 7:3 随机切分，跨生成器为留一平均 AUC：

| 配置 | 同分布 AUC | 跨生成器 AUC |
| --- | --- | --- |
| 仅空间分支 | 0.9551 | 0.9083 |
| 仅频域分支 | 0.9830 | 0.9724 |
| 双分支融合 | 0.9946 | 0.9850 |

频域单独使用已明显优于空域，两路融合在两种场景下都是最优。这说明两条证据互补，
而不是简单叠加。

## 鲁棒性测试（2026-11-25）

在测试集抽样（真实 200 张、生成 210 张，7 种生成器各 30 张），施加扰动后重新提特征，
用融合模型打分：

| 扰动类型 | 参数 | AUC | 相对下降 |
| --- | --- | --- | --- |
| 原图 | — | 0.9910 | — |
| 压缩 | JPEG 质量 90 / 70 / 50 | 0.9861 / 0.9779 / 0.9688 | 0.49% / 1.32% / 2.24% |
| 缩放 | 长边缩小至 50% | 0.7734 | **21.96%** |
| 裁剪 | 中心裁剪（每边去 12.5%） | 0.9887 | 0.23% |
| 截图重存 | 长边缩至 1080 再放大，JPEG 75 | 0.9728 | 1.83% |

结论：

1. JPEG 压缩和中心裁剪几乎不损伤检测（相对下降 < 2.5%），说明判决主要依赖中低频结构。
2. **几何缩放是最大短板**：长边减半后 AUC 从 0.9910 掉到 0.7734。原因是频域特征在原
   分辨率上计算，缩放会整体改写频谱；后续可通过固定分辨率提取频域特征、或加入缩放
   增强训练来缓解。
3. 截图重存（先缩到 1080 再放大、JPEG 75）仅下降 1.83%，说明社交平台常见的「二次
   转发」影响可控。

## 生成器溯源（2026-11-24）

只用生成图样本训练（真实图不属于任何生成器，硬塞会把类别搞乱），共 17500 张、7 类。
按生成器分层 7:3 切分，seed 42。

| 特征 | 维度 | Top1 | Top3 |
| --- | --- | --- | --- |
| 空域 | 2048 | 0.6221 | 0.9128 |
| 频域 | 16384 | 0.8282 | 0.9901 |
| 双路拼接 | 18432 | **0.8735** | **0.9928** |

生成器指纹在频域比在空域明显得多（Top1 0.62 → 0.83），双路再补一点。最终选用双路。

命令（工作目录 `ai/`）：

```bat
python -m src.trace --spatial out/feat_gi.npz --freq out/freq_gi.npz --feature both --out models/tracer_both.joblib
```

接入服务时把溯源器注入模型包：

```python
import joblib, sys
sys.path.insert(0, ".")
from src.trace import GeneratorTracer

bundle = joblib.load("models/detector.joblib")
bundle["tracer"] = GeneratorTracer.load("models/tracer_both.joblib")
joblib.dump(bundle, "models/detector.joblib")
```

服务按 `tracer.scaler.mean_` 的长度自动决定用空域、频域还是双路输入，因此换溯源器
不用改服务代码。

实测（`POST /infer`）：

| 样本 | verdict | score | source_top3 首位 |
| --- | --- | --- | --- |
| midjourney | fake | 0.9999 | midjourney 0.9998 |
| biggan | fake | 0.9998 | biggan 1.0000 |
| 真实图 | real | 0.0000 | 空（仅 AI 图给溯源） |

注意：上面 Top1/Top3 来自 7:3 切分的模型，是可信的泛化成绩；保存到
`models/tracer_both.joblib` 的是用全量数据重训的版本（上线用），**不能**拿它再在
测试集上评估，否则会得到 0.99 以上的虚高数字。

## 判决阈值校准（2026-11-24）

做法：把数据按 6:2:2 切成训练 / 验证 / 测试。验证集用于扫阈值，测试集只用于报告，
避免「在同一批数据上既选阈值又报成绩」。

命令（工作目录 `ai/`）：

```bat
python -m src.calibrate --spatial out/feat_gi.npz --freq out/freq_gi.npz
```

样本 23328 张，训练 13996 / 验证 4666 / 测试 4666。验证集在 0.05~0.95 上逐点扫描
（结果写入 `out/calibration.csv`，属中间产物不入库）。测试集 AUC 0.9931，不同阈值：

| 阈值 | ACC | AI 召回 | 真实图误报 |
| --- | --- | --- | --- |
| 0.50 | **0.9651** | **0.9634** | 0.0300 |
| 0.60 | 0.9627 | 0.9591 | 0.0266 |
| 0.70 | 0.9604 | 0.9551 | 0.0240 |
| 0.80 | 0.9563 | 0.9480 | 0.0189 |
| 0.90 | 0.9471 | 0.9349 | 0.0163 |
| 0.92 | 0.9447 | 0.9314 | 0.0154 |
| 0.95 | 0.9387 | 0.9231 | 0.0146 |

按生成器的 AI 召回（阈值 0.92）：adm 0.9289、biggan 0.8859、glide 0.9275、
midjourney 0.9310、sd15 0.9428、vqdm 0.9419、wukong 0.9648。

结论：

1. **同分布场景下 0.5 已是最优**（ACC 与召回都最高），线上保持 0.5 不变。
2. 提高阈值只换取更低的误报：0.5 → 0.9 时误报从 3.0% 降到 1.6%，代价是召回从
   96.3% 降到 93.5%。对误报敏感的场景（例如自动审核）建议 0.8~0.9。
3. 验证集按「误报 ≤ 1%」选出的 0.92，在测试集上实际误报 1.54%，说明单次切分选出的
   最优点并不稳定。阈值应结合业务代价来定，不能拿一次扫描的结果硬套。
4. 更换数据或场景后必须重跑本脚本，阈值不可跨数据集沿用。
