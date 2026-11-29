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
- 空域：torchvision ResNet50 冻结特征，2048 维，23328 张耗时 1283.8 s（含长边统一到 512 的预处理）
- 频域：`freq_features --align`，128×128 幅度谱展平 16384 维，耗时 654 s
- 切分：按标签分层 7:3，seed 42

命令（工作目录 `ai/`）：

```bat
python -m src.features --root data/raw_gi --out out/feat_gi_512 --backend torchvision --side 512
python -m src.freq_features --align out/feat_gi_512.npz --out out/freq_gi
python -m src.probe --feat out/feat_gi_512.npz --out models/probe_gi.joblib
python -m src.fusion --spatial out/feat_gi_512.npz --freq out/freq_gi.npz --out models/detector_gi.joblib
```

同分布结果：

| 模型 | 训练集 ACC | 测试集 ACC | 测试集 AUC | 测试集 AP |
| --- | --- | --- | --- | --- |
| 空域单分支 | 0.9971 | 0.9186 | 0.9581 | 0.9807 |
| 频域单分支 | 1.0000 | 0.9800 | 0.9946 | 0.9973 |
| 双分支融合 | 1.0000 | 0.9844 | 0.9966 | 0.9984 |

融合比空域 AUC 提升 0.0385（CIFAKE 上仅 0.006），验证了「小图高频信息丢失、
大图频域分支才有效」的判断。

留一生成器（leave-one-generator-out）：训练时完全排除被留出的生成器，测试只用它
和被切出的真实图。三种配置由 `src/eval_loo.py` 以同一口径产出：

| 留出的生成器 | 仅空间 AUC | 仅频域 AUC | 双分支 AUC |
| --- | --- | --- | --- |
| adm | 0.9155 | 0.9997 | 0.9984 |
| biggan | 0.9753 | 0.9692 | 0.9938 |
| glide | 0.9448 | 0.9990 | 0.9976 |
| midjourney | 0.8350 | 0.9610 | 0.9753 |
| sd15 | 0.9107 | 0.9941 | 0.9950 |
| vqdm | 0.9108 | 0.9989 | 0.9986 |
| wukong | 0.9043 | 0.9965 | 0.9972 |
| **平均** | **0.9138** | **0.9883** | **0.9937** |

口径说明（一）：11/24 早间用临时脚本得到过一组更乐观的数字（空域 0.9395 / 融合 0.9898）。
该脚本未从训练集切出负类、也未按源图分组，评估偏松。上表改用 `src/eval_loo.py`：
每折从训练集的真实图中切出 20% 加入测试集作为负类，并从训练集移除，保证同一张
真实图不会同时出现在两侧。

口径说明（二）：11/26 发现训练集各生成器的原生分辨率差异极大（real 500、midjourney
1024、sd15/wukong 512、adm/glide/vqdm 256、biggan 128），频域特征若按原分辨率计算，
模型可以靠「图片多大」而不是生成痕迹来分真假。现已把频域分支统一缩放到长边 512
后再做 FFT，并据此重算频域缓存、重训全部模型。

口径说明（三）：11/27 用真实手机照片复测时发现，统一频域还不够——同一张照片原尺寸
判 fake 0.9997、缩到 512 却判 real 0.0161。原因是空域分支的 ResNet 输入由原图重采样
而来，原尺寸不同会导致特征漂移，线性分类器对此极敏感（两版特征余弦 0.997 即可翻转）。
现已把空域的特征提取也统一到长边 512（训练与推理同口径，`extract(..., side=512)`），
本节及以下所有数字均为空域、频域双双对齐 512 后的结果，模型包也相应重训。

结论：

1. 双分支在 7 种未见过的生成器上平均 AUC 0.9937，最低 midjourney 0.9753，说明模型
   学到的不是某一种生成器的指纹，而是更普遍的生成痕迹。
2. 频域在留一场景普遍优于空域（平均 0.9883 对 0.9138）。对 midjourney 提升最大
   （0.8350 → 0.9753），印证「风格化重绘后画面特征失灵、频谱仍留痕迹」的判断。
3. midjourney 在固定阈值 0.5 下的召回仍偏低，上线需按目标场景校准阈值，不能直接套 0.5。

复现命令：

```bat
python -m src.eval_loo --feat out/feat_gi_512.npz --out out/loo_spatial.csv
python -m src.eval_loo --feat out/freq_gi.npz --out out/loo_freq.csv
python -m src.eval_loo --feat out/feat_gi_512.npz --freq out/freq_gi.npz --out out/loo_fusion.csv
```

结果 CSV 属中间产物，不入库。

## 消融对比（2026-11-26）

同分布为 7:3 随机切分，跨生成器为留一平均 AUC：

| 配置 | 同分布 AUC | 跨生成器 AUC |
| --- | --- | --- |
| 仅空间分支 | 0.9581 | 0.9138 |
| 仅频域分支 | 0.9946 | 0.9883 |
| 双分支融合 | 0.9966 | 0.9937 |

频域单独使用已明显优于空域，两路融合在两种场景下都是最优。这说明两条证据互补，
而不是简单叠加。

## 鲁棒性测试（2026-11-26）

在测试集抽样（真实 200 张、生成 210 张，7 种生成器各 30 张），施加扰动后重新提特征，
用融合模型打分：

| 扰动类型 | 参数 | AUC | 相对下降 |
| --- | --- | --- | --- |
| 原图 | — | 0.9991 | — |
| 压缩 | JPEG 质量 90 / 70 / 50 | 0.9987 / 0.9954 / 0.9839 | 0.04% / 0.37% / 1.52% |
| 缩放 | 长边缩小至 50% | 0.4895 | **51.01%** |
| 裁剪 | 中心裁剪（每边去 12.5%） | 0.9086 | 9.06% |
| 截图重存 | 长边缩至 1080 再放大，JPEG 75 | 0.9858 | 1.34% |

结论：

1. JPEG 压缩和截图重存几乎不损伤检测（相对下降 ≤ 1.6%），说明判决主要依赖中低频结构，
   社交平台常见的「二次转发」影响可控。
2. **几何缩放仍是最大短板，且统一尺度后更明显**：长边减半后 AUC 从 0.9991 掉到
   0.4895。训练与推理都已固定长边 512，缩放会让图像再经历一次重采样，频谱被整体改写。
   这是去掉「按分辨率作弊」后必须付出的代价，后续应通过多尺度增广训练缓解。
3. 中心裁剪下降 9.06%，主要因为裁剪改变了构图与边缘分布，比压缩敏感但仍在可用范围。

## 生成器溯源（2026-11-24）

只用生成图样本训练（真实图不属于任何生成器，硬塞会把类别搞乱），共 17500 张、7 类。
按生成器分层 7:3 切分，seed 42。

| 特征 | 维度 | Top1 | Top3 |
| --- | --- | --- | --- |
| 空域 | 2048 | 0.6211 | 0.9124 |
| 频域 | 16384 | 0.8436 | 0.9994 |
| 双路拼接 | 18432 | **0.8924** | **0.9987** |

生成器指纹在频域比在空域明显得多（Top1 0.62 → 0.83），双路再补一点。最终选用双路。

命令（工作目录 `ai/`）：

```bat
python -m src.trace --spatial out/feat_gi_512.npz --freq out/freq_gi.npz --feature both --out models/tracer_both.joblib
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
python -m src.calibrate --spatial out/feat_gi_512.npz --freq out/freq_gi.npz
```

样本 23328 张，训练 13996 / 验证 4666 / 测试 4666。验证集在 0.05~0.95 上逐点扫描
（结果写入 `out/calibration.csv`，属中间产物不入库）。测试集 AUC 0.9973，不同阈值：

| 阈值 | ACC | AI 召回 | 真实图误报 |
| --- | --- | --- | --- |
| 0.50 | **0.9850** | **0.9843** | 0.0129 |
| 0.60 | 0.9848 | 0.9834 | 0.0111 |
| 0.70 | 0.9839 | 0.9817 | 0.0094 |
| 0.80 | 0.9816 | 0.9786 | 0.0094 |
| 0.85 | 0.9805 | 0.9771 | 0.0094 |
| 0.90 | 0.9779 | 0.9737 | 0.0094 |
| 0.95 | 0.9739 | 0.9680 | 0.0086 |

按生成器的 AI 召回（阈值取校准值 0.65）：adm 1.0000、biggan 1.0000、glide 1.0000、
midjourney 0.9195、sd15 0.9842、vqdm 1.0000、wukong 0.9917。

结论：

1. **同分布场景下 0.5 的 ACC 最高**（0.9850），但误报 1.29% 超过 1% 的约束。
2. 按「误报 ≤ 1%」的约束，验证集选出 0.65（验证集召回 0.9826、误报 0.94%），
   测试集 ACC 0.9846，是保守场景下的推荐值。
3. 提高阈值主要换取更低的误报：0.5 → 0.9 时误报从 1.29% 降到 0.94%，代价是召回从
   98.4% 降到 97.4%。对误报敏感的场景（例如自动审核）建议 0.8~0.9。
4. 更换数据或场景后必须重跑本脚本，阈值不可跨数据集沿用。

## 生产模型增广（2026-11-29）

11/27 用真实手机照片复测时发现另一类偏差：训练集的「真实」只来自 ImageNet 的物体
照片，键盘特写、墙面光影这类日常构图会被判成生成图。为此在训练集中补充了 400 张
公开真实照片（Lorem Picsum，图源 Unsplash，可自由使用），只并入训练，不动评测集。

同一切分（7:3，seed 42）下的对比：

| 配置 | 测试集 ACC | 测试集 AUC | 测试集 AP |
| --- | --- | --- | --- |
| 原始训练集 | 0.9844 | 0.9966 | 0.9984 |
| 增广后（上线模型） | 0.9830 | **0.9977** | **0.9992** |

ACC 略降 0.14 个百分点，AUC 与 AP 均小幅上升，判定为「不劣」，已据此重训上线模型
（模型包内溯源器不变）。手机照片的复测结果：

| 样本 | 增广前 | 增广后 |
| --- | --- | --- |
| 文档场景照 | unknown 0.50 | **real 0.78** |
| 键盘特写 | fake 0.998 | fake 0.727（接近阈值） |
| 建筑墙面 | fake 0.999 | fake 0.997 |

结论：增广改善了「非典型构图」的误判程度，但没有完全消除。剩余差距属于训练数据
的场景覆盖问题，需持续补充真实照片，不能靠调阈值解决。

