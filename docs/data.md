# 数据来源与授权说明

本项目只使用可公开获取的图像数据，不使用未授权的抓取数据，不在仓库中存放任何数据集文件。

## 一、数据来源

| 数据集 | 内容 | 获取方式 | 使用方式 | 授权与限制 |
|---|---|---|---|---|
| GenImage | 百万级生成图像基准，含多种生成器（SD 1.x、SDXL、Midjourney、ADM、GLIDE、Wukong、BigGAN 等）与对应真实图 | 官方项目页公开下载 | 训练与评测主数据 | 学术研究用途，引用原论文；不二次分发 |
| Synthbuster | 9 个生成器（DALL·E 2/3、Firefly、GLIDE、Midjourney v5、SD 1.3/1.4/2/SDXL）各 1000 张 + RAISE 真实图 999 张 | Hugging Face 镜像公开下载 | 溯源器训练与多生成器评测 | 学术研究用途，引用原论文；不二次分发 |
| CIFAKE | 真实图与 Stable Diffusion 生成图各 6 万张 | 公开数据集平台下载 | 快速验证与消融实验 | 遵循数据集页面声明的许可 |
| AIGC 检测赛题公开数据 | 国内赛事公开提供的中文场景样本 | 赛事平台公开下载 | 泛化补充 | 遵循赛事数据协议，仅限本次研究使用 |
| 真实照片 | 公开许可（CC 类）或数据集自带真实图 | 随数据集附带 | 负样本 | 逐条记录来源与许可类型 |

## 二、数据使用原则

1. **不二次分发**：数据集与派生特征文件均不进入代码仓库，`ai/data/`、`*.npz`、`*.npy` 已在 `.gitignore` 中排除。
2. **仅用于研究**：所有数据仅用于本次竞赛的作品训练与评测，不用于商业用途。
3. **来源可追溯**：每条样本的来源目录与生成器名称随特征缓存一并记录（`paths`、`generators` 字段），便于复核。
4. **最小化采集**：不使用含个人身份信息的图片；如数据中出现人脸，仅做整体统计，不做身份识别或人脸比对。
5. **评测可复现**：数据划分（留一生成器、按源图分组）由 `src/datasets.py` 固定，随机种子与划分结果可复现。

## 三、引用

使用上述数据集时，在作品文档与答辩材料中注明数据集名称、版本与获取渠道，并引用对应论文或项目页。

## 四、声明

本项目与上述数据集的发布方无隶属关系。数据集的权利归其发布方所有，本项目仅在授权范围内使用。

## 五、当前本地布局（2026-11-23）

网络中 Hugging Face 不可达、GenImage 官方下载暂不可用，先用 CIFAKE 跑通全链路：

| 目录 | 内容 | 数量 |
| --- | --- | --- |
| `ai/data/raw/real` | CIFAKE 训练划分的 REAL，取前 10000 张 | 10000 |
| `ai/data/raw/sd14` | CIFAKE 训练划分的 FAKE（Stable Diffusion 1.4 生成），取前 10000 张 | 10000 |
| `ai/data/test` | CIFAKE 测试划分，**留作最终评测，不参与训练** | 各 10000 |

注意：CIFAKE 为 32×32、单一生成器，只用于工程验证与消融；正式指标须在 GenImage
（512×512、多生成器）上重跑并做留一生成器评估。

## 六、真实场景补充（2026-11-29）

GenImage 的 `real` 只覆盖 ImageNet 物体照片，对手机日常拍摄（特写、室内、墙面光影）
覆盖不足。为缓解这一类偏差，从公开图源补充了 400 张真实照片：

| 项 | 说明 |
| --- | --- |
| 来源 | Lorem Picsum（`picsum.photos`），图源为 Unsplash |
| 授权 | Unsplash License，允许免费使用与修改，无需署名即可用于项目 |
| 数量 | 400 张，长边 1600 像素 |
| 用途 | **仅并入训练集**，不参与任何测试/留一评估，评测口径保持不变 |
| 本地位置 | `ai/data/raw_phone/`（数据目录不入库） |

复现方式（在 `ai` 目录下）：`python tools/fetch_phone.py --n 400`（按固定种子拉取同样
400 张），再执行 `python tools/augment_train.py` 提特征并重训。该增广只改善训练分布，
指标对比见 `baseline.md` 的「生产模型增广」一节。


## 七、多生成器数据：Synthbuster（2026-12-11，当前训练数据）

溯源器是多分类器，**至少要两类生成器**才能训练；CIFAKE 只有 Stable Diffusion 1.4 一种，
溯源器连 fit 都做不了。改用 Synthbuster 补上这一块。

| 项 | 说明 |
| --- | --- |
| 来源 | Hugging Face 镜像 `Irma-5/Synthbuster_compressed`（原数据集 Synthbuster，9 个生成器各 1000 张 + RAISE 真实图 999 张） |
| 授权 | 学术研究用途，引用原论文；不二次分发 |
| 实际取用 | 每个生成器按文件名排序取前 200 张，真实图前 200 张（其中 1 张镜像侧下载失败，实得 199 张） |
| 本地位置 | `ai/data/raw_synthbuster/<生成器名>/`（数据目录不入库） |
| 原生分辨率 | 见下方「生成器目录名对照」 |

复现方式（在 `ai` 目录下）：

```bash
python tools/fetch_synthbuster.py --out data/raw_synthbuster --per-generator 200 --real 200
```

脚本按文件名排序取前 N 张（结果可复现）、支持断点续传、显式绕过系统代理
（本机走代理时 hf-mirror 会返回 403）。

### 生成器目录名对照

目录名即生成器名（`ai/data/raw_synthbuster/<目录名>/`），也是溯源器输出的类别名。
**这份清单的机器可读来源是 `ai/tools/fetch_synthbuster.py` 的 `GENERATORS`**，
由 `ai/tests/test_docs_consistency.py` 校验本文与它一致——避免文档写的类别数和模型实际输出的对不上。

| 目录名 / 溯源类别 | 模型 | 原生分辨率 |
| --- | --- | --- |
| `dalle2` | DALL·E 2 | 1024×1024 |
| `dalle3` | DALL·E 3 | 1024×1024 |
| `firefly` | Adobe Firefly | 2688×1536 |
| `glide` | GLIDE | 256×256 |
| `midjourney-v5` | Midjourney v5 | 1344×896 |
| `stable-diffusion-1-3` | Stable Diffusion 1.3 | 512×512 |
| `stable-diffusion-1-4` | Stable Diffusion 1.4 | 512×512 |
| `stable-diffusion-2` | Stable Diffusion 2 | 704×1408 |
| `stable-diffusion-xl` | SDXL | 704×1408 |
| `real` | RAISE 真实图（负样本，不参与溯源） | 4288×2848 |

### 预处理口径（重要）

两路特征都先把图统一成 512×512，规则是**短边够大就居中裁剪、不重采样，短边不够才放大**，
训练与推理走同一个函数。**不要改回"长边缩放"**：缩放会把真实照片的高频噪声抹平，
实测真实图误报率从 0% 升到约 99%。决策、证据与复审条件见 ADR-009。

### 当前指标（1999 张，测试集）

| 模型 | 指标 |
| --- | --- |
| 融合判决器（双路） | AUC 0.9928 / ACC 0.9750（7:3 切分）；校准测试集 AUC 0.9965 |
| 判决阈值 | 0.95（误报率 ≤1% 约束下，验证集召回 0.9583、误报 0） |
| 溯源器（双路特征） | Top1 0.7407 / Top3 0.9704；仅空域特征时只有 0.4611 / 0.7741 |
| 留一生成器（双路，阈值 0.95） | 平均 AUC 0.9750、最差 glide 0.8765；同一阈值下 firefly 召回仅 0.3600（阈值问题，非判别力问题，详见 `baseline.md` 第四次基线） |

已知限制：溯源器对**训练时没见过的生成器**几乎不拒识（留一实验拒识率 0%~6%），
即"未知来源"这一档在溯源上基本失效；被缩放过的真实照片会被判成生成图。
两条均已登记在 `docs/debt_allowlist.py`。

## 八、缩放/重压缩增广实验（2026-12-14，未上线）

针对"被缩放过的真实照片会被判成生成图"，试了一轮训练增广。**结论是不上线**，
决策、完整数据与被否决方案见 [ADR-010](adr/ADR-010-缩放增广实验与不上线的理由.md)。

复现（在 `ai` 目录下）：

```bash
python tools/make_augmented.py --src data/raw_synthbuster --dst data/raw_synthbuster_aug
python -m src.features --root data/raw_synthbuster_aug --out out/sb/feat_aug --side 512
python -m src.freq_features --align out/sb/feat_aug.npz --out out/sb/freq_aug.npz
python tools/retrain_robust.py --base-spatial out/sb/feat.npz --base-freq out/sb/freq.npz \
    --aug-spatial out/sb/feat_aug.npz --aug-freq out/sb/freq_aug.npz --out models/detector.joblib
```

`retrain_robust.py` 按「（生成器, 源图）」**分组切分**——增广是同一张源图的多个变体，
随机切分会让同源变体同时落进训练集与测试集，指标虚高且看不出来。

测试集（3000 张，真实 300 / 生成 2700）实测：

| 变体 | 误报 A | 误报 B | AUC A | AUC B |
| --- | --- | --- | --- | --- |
| native | 0.1000 | 0.1333 | **0.9974** | 0.9307 |
| ds512 | **1.0000** | 0.3833 | **0.4175** | 0.8186 |
| ds1024 | **1.0000** | 0.3667 | 0.4312 | 0.8555 |
| jpeg70 | 0.2167 | 0.1500 | 0.9398 | 0.9418 |
| ds512jpg70 | **1.0000** | 0.4500 | 0.4591 | 0.8311 |

（A = 仅原生训练，B = 原生 + 增广训练；阈值 A=0.27、B=0.95）

- A 在缩放图上 AUC 只有 0.4175，**比瞎猜还差**——坐实了"高频噪声 = 真实"这条捷径；
- B 把缩放 AUC 拉到 0.8186，但原生 AUC 掉到 0.9307，且**没有任何阈值能满足误报 ≤1%**；
- 溯源器反而变好：Top1 0.5133 → 0.5978、Top3 0.7826 → 0.9000。

因此模型包**未被覆盖**，线上仍是 ADR-009 口径；这条缺陷继续登记在 `docs/debt_allowlist.py`。
