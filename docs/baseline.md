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

> **历史口径说明**：上表为旧频域口径（直接对原图做 FFT，未统一缩放）。`src/freq_branch.to_gray`
> 已改为「长边先归一到 512 再 FFT」，以消除分辨率与类别的绑定，频域特征分布随之变化，
> 因此上表数值在当前代码下不可直接复现，仅作历史记录保留。口径统一后的结论见第三次基线
> 与「消融对比」；如需刷新本表，在 `data/raw` 上重跑 `src.features` 与 `src.freq_features`
> 即可。本地 6000 张子集按新口径重算的结果为 ACC 0.9394 / AUC 0.9823（8192 维 B 口径），
> 仅作量级参考，非全量结论。

## 服务接入验证（2026-11-23）

- `models/detector.joblib` 放入后，`GET /health` 返回 `mode: real`
- 实测：`sd14` 样本 score=0.994 → fake；`real` 样本 score=0.000 → real
- 单张推理耗时：首张约 526 ms（含主干懒加载），之后约 49 ms
- 三视图均正常返回：`heatmap`、`spectrum`、`residual` 都是非空 PNG，长边上限 1024，
  单次 `/infer` 响应体约 4 MB
- 热力图曾长期为 `null`，原因是代码缺陷而非缺依赖：GradCAM 调用未传 `targets`
  被 `TypeError` 吞掉、主干去掉分类头后无可求梯度的标量目标、CAM 尺寸与原图不符
  导致叠加失败。已在 `7c1304f` 修复（以融合模型空域分支权重构造打分头 + CAM 回缩原图），
  需重新打包前端并重启 8001 后生效；`grad-cam` 已加入 `requirements.txt`
  （PyPI 原包名 `pytorch-grad-cam` 已更名，旧名会 404）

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
| 频域单分支 | 1.0000 | 0.9800 | 0.9946 | 0.9973 |
| 双分支融合 | 1.0000 | 0.9871 | 0.9975 | 0.9987 |

融合比空域 AUC 提升 0.0424（CIFAKE 上仅 0.006），验证了「小图高频信息丢失、
大图频域分支才有效」的判断。

留一生成器（leave-one-generator-out）：训练时完全排除被留出的生成器，测试只用它
和被切出的真实图。三种配置由 `src/eval_loo.py` 以同一口径产出：

| 留出的生成器 | 仅空间 AUC | 仅频域 AUC | 双分支 AUC |
| --- | --- | --- | --- |
| adm | 0.9057 | 0.9997 | 0.9982 |
| biggan | 0.9767 | 0.9692 | 0.9948 |
| glide | 0.9450 | 0.9990 | 0.9975 |
| midjourney | 0.8208 | 0.9610 | 0.9740 |
| sd15 | 0.9092 | 0.9941 | 0.9950 |
| vqdm | 0.8977 | 0.9989 | 0.9974 |
| wukong | 0.9032 | 0.9965 | 0.9973 |
| **平均** | **0.9083** | **0.9883** | **0.9935** |

口径说明（一）：11/24 早间用临时脚本得到过一组更乐观的数字（空域 0.9395 / 融合 0.9898）。
该脚本未从训练集切出负类、也未按源图分组，评估偏松。上表改用 `src/eval_loo.py`：
每折从训练集的真实图中切出 20% 加入测试集作为负类，并从训练集移除，保证同一张
真实图不会同时出现在两侧。

口径说明（二）：11/26 发现训练集各生成器的原生分辨率差异极大（real 500、midjourney
1024、sd15/wukong 512、adm/glide/vqdm 256、biggan 128），频域特征若按原分辨率计算，
模型可以靠「图片多大」而不是生成痕迹来分真假，对手机照片会大面积误判。现已把频域
分支统一缩放到长边 512 后再做 FFT，并据此重算频域缓存、重训全部模型，本页数字均
为修正后的结果。修正后指标不降反升，但鲁棒性中的「缩放」一项明显变差，见下文。

结论：

1. 双分支在 7 种未见过的生成器上平均 AUC 0.9935，最低 midjourney 0.9740，说明模型
   学到的不是某一种生成器的指纹，而是更普遍的生成痕迹。
2. 频域在留一场景普遍优于空域（平均 0.9883 对 0.9083）。对 midjourney 提升最大
   （0.8208 → 0.9740），印证「风格化重绘后画面特征失灵、频谱仍留痕迹」的判断。
3. midjourney 在固定阈值 0.5 下的召回仍偏低，上线需按目标场景校准阈值，不能直接套 0.5。

复现命令：

```bat
python -m src.eval_loo --feat out/feat_gi.npz --out out/loo_spatial.csv
python -m src.eval_loo --feat out/freq_gi.npz --out out/loo_freq.csv
python -m src.eval_loo --feat out/feat_gi.npz --freq out/freq_gi.npz --out out/loo_fusion.csv
```

结果 CSV 属中间产物，不入库。

## 消融对比（2026-11-26）

同分布为 7:3 随机切分，跨生成器为留一平均 AUC：

| 配置 | 同分布 AUC | 跨生成器 AUC |
| --- | --- | --- |
| 仅空间分支 | 0.9551 | 0.9083 |
| 仅频域分支 | 0.9946 | 0.9883 |
| 双分支融合 | 0.9975 | 0.9935 |

频域单独使用已明显优于空域，两路融合在两种场景下都是最优。这说明两条证据互补，
而不是简单叠加。

## 鲁棒性测试（2026-11-26）

在测试集抽样（真实 200 张、生成 210 张，7 种生成器各 30 张），施加扰动后重新提特征，
用融合模型打分：

| 扰动类型 | 参数 | AUC | 相对下降 |
| --- | --- | --- | --- |
| 原图 | — | 0.9993 | — |
| 压缩 | JPEG 质量 90 / 70 / 50 | 0.9990 / 0.9970 / 0.9890 | 0.03% / 0.22% / 1.03% |
| 缩放 | 长边缩小至 50% | 0.5430 | **45.66%** |
| 裁剪 | 中心裁剪（每边去 12.5%） | 0.9132 | 8.62% |
| 截图重存 | 长边缩至 1080 再放大，JPEG 75 | 0.9889 | 1.04% |

结论：

1. JPEG 压缩和截图重存几乎不损伤检测（相对下降 ≤ 1.1%），说明判决主要依赖中低频结构，
   社交平台常见的「二次转发」影响可控。
2. **几何缩放仍是最大短板，且修正分辨率混淆后更明显**：长边减半后 AUC 从 0.9993 掉到
   0.5430。训练与推理都已固定长边 512，缩放会让图像再经历一次重采样，频谱被整体改写。
   这是去掉「按分辨率作弊」后必须付出的代价，后续应通过多尺度增广训练缓解。
3. 中心裁剪下降 8.62%，主要因为裁剪改变了构图与边缘分布，比压缩敏感但仍在可用范围。

### 域偏移：手机实拍照片

在 GenImage 之外取本机真实照片做外域测试，误判明显：

| 输入 | verdict | score | 溯源 Top1 |
| --- | --- | --- | --- |
| 手机实拍照片 1080×1440（JPEG） | **fake** | **0.9964** | wukong 0.8556 |
| CIFAKE real（32×32 上采样） | fake | ≈1.0 | 空 |
| GenImage real（in-domain） | real | 均值 0.0055 | 空 |

同一模型在 in-domain 全量上的表现是 real 判 fake 0.50%、fake 判 real 0.35%，
ACC 0.9961 / AUC 0.9993，说明特征管线与模型包没有错配，问题出在训练域单一
（23328 张全部为 512×512 网络图像）。手机照片经过不同缩放、JPEG 二次压缩与降噪，
频域分支对这类重采样痕迹敏感；一旦被判 fake，溯源器还会给出错误来源。

改进优先级：跨域微调（混入手机照片、微信压缩图作负样本）→ 推理前统一重采样 →
答辩演示固定使用 GenImage 真实样本并声明训练域。

其他已知限制：溯源器仅在 7 类生成器上训练，遇到新模型只能落到最近邻类别；
`models/detector.joblib` 与 `out/*.npz` 均不入库，换机器需随离线包拷贝。

## 生成器溯源（2026-11-24）

只用生成图样本训练（真实图不属于任何生成器，硬塞会把类别搞乱），共 17500 张、7 类。
按生成器分层 7:3 切分，seed 42。

| 特征 | 维度 | Top1 | Top3 |
| --- | --- | --- | --- |
| 空域 | 2048 | 0.6221 | 0.9128 |
| 频域 | 16384 | 0.8436 | 0.9994 |
| 双路拼接 | 18432 | **0.8910** | **0.9992** |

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
（结果写入 `out/calibration.csv`，属中间产物不入库）。测试集 AUC 0.9970，不同阈值：

| 阈值 | ACC | AI 召回 | 真实图误报 |
| --- | --- | --- | --- |
| 0.50 | **0.9861** | **0.9866** | 0.0154 |
| 0.60 | 0.9848 | 0.9846 | 0.0146 |
| 0.70 | 0.9841 | 0.9826 | 0.0111 |
| 0.80 | 0.9829 | 0.9809 | 0.0111 |
| 0.85 | 0.9805 | 0.9777 | 0.0111 |
| 0.90 | 0.9781 | 0.9743 | 0.0103 |
| 0.95 | 0.9741 | 0.9689 | 0.0103 |

按生成器的 AI 召回（阈值取校准值 0.70）：adm 0.9980、biggan 1.0000、glide 1.0000、
midjourney 0.8946、sd15 0.9704、vqdm 0.9979、wukong 0.9876。

结论：

1. **同分布场景下 0.5 已是最优**（ACC 与召回都最高），线上保持 0.5 不变。
2. 提高阈值只换取更低的误报：0.5 → 0.9 时误报从 1.5% 降到 1.0%，代价是召回从
   98.7% 降到 97.4%。对误报敏感的场景（例如自动审核）建议 0.8~0.9。
3. 验证集按「误报 ≤ 1%」选出的 0.70，在测试集上实际误报 1.11%，与目标基本一致，
   但仍有偏差。阈值应结合业务代价来定，不能拿一次扫描的结果硬套。
4. 更换数据或场景后必须重跑本脚本，阈值不可跨数据集沿用。
