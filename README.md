# 鉴真 · AI 生成图像检测与生成模型溯源

一个可离线运行的生成图像检测系统。输入一张图像，输出真实性判定、生成器溯源候选，以及三类可视化依据（伪影热力图、频域幅度谱、高通残差图）。

项目背景、要解决的问题、功能边界见 [docs/overview.md](docs/overview.md)。
已知局限与适用边界（使用前务必阅读）见 [docs/limits.md](docs/limits.md)。

## 架构

```
浏览器
  │  HTTP :8080
  ▼
web (Spring Boot)          ← 页面、上传、记录、报告
  │  HTTP :8001 /infer
  ▼
ai  (Python FastAPI)       ← 推理、判决、溯源、可视化
```

两个服务通过 `docs/api.md` 中冻结的接口通信，可独立开发。

## 目录

```
jianzhen/
├─ AGENTS.md      协作规则（每条带"为什么"与"怎么验证"）
├─ docs/          项目背景、数据来源、AI 工具声明、接口契约、ADR、放行清单
├─ ai/            Python 推理与实验代码
├─ web/           Spring Boot 前端与业务层
└─ scripts/       数据下载、一键启动、质量门（ci.py）
```

## 快速开始

### 1. AI 服务（Python 3.10+）

```bash
cd ai
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m uvicorn service.main:app --host 127.0.0.1 --port 8001
```

浏览器打开 `http://127.0.0.1:8001/docs` 可看到接口文档。

**服务默认要求模型可用**：`ai/models/detector.joblib` 缺失或加载失败会直接启动失败
（退出码非 0），不会静默返回假判决。确实只想联调界面时，显式声明演示模式：

```bash
set JIANZHEN_MOCK=1
python -m uvicorn service.main:app --host 127.0.0.1 --port 8001
```

此时响应里 `mode` 为 `mock`，页面会强制显示 MOCK 横幅与水印。
`JIANZHEN_REQUIRE_MODEL=0` 可退回“缺模型自动 mock”的旧行为，仅用于本地调试。

演示模式**不需要 torch/timm**：频谱图与残差图仍由上传图真实计算（只需 opencv），
torch 只在真实推理（加载主干、出热力图）时才按需导入——否则"没有模型时先装几个 GB
的依赖才能看界面"，演示模式就没有意义了。该性质由
`ai/tests/test_service_contract.py::test_mock_mode_does_not_need_torch` 守住。

运行参数（模型名、**主干后端**、推理边长、兜底阈值、置信度下限、大小上限、监听地址）统一写在
`ai/configs/base.yaml`，由 `ai/src/settings.py` 读取；代码里不再保留业务常量，
配置缺字段会直接启动失败（见 `ai/tests/test_settings.py`）。

**模型包只有一种格式**（`ai/src/bundle.py` 的 `ModelBundle`）：旧格式或 `schema_version`
不匹配会直接启动失败并提示怎么重新导出，不再"兼容三种格式"。包内记录了训练时的
`model_name` / `infer_side` / `backend`，与配置不一致同样拒绝启动——口径对不上时分数会漂移，
而且不会自己暴露（后端尤其隐蔽：timm 与 torchvision 的权重不同，实测只换后端，
同一批真实图的判对率就从 0.940 掉到 0.870）。重新导出的顺序：

```bash
python -m src.fusion --spatial <空域.npz> --freq <频域.npz> --out models/detector.joblib
python -m src.trace --spatial <空域.npz> --detector models/detector.joblib        # 需要溯源器时
python -m src.calibrate --spatial <空域.npz> --freq <频域.npz> --detector models/detector.joblib
```

**服务行为的三条约定**：模型在启动期（lifespan）加载，`import service.main` 没有任何副作用；
启动未完成时接口返回 503；500 只回错误编号，细节写服务端日志。跨域默认关闭，
确需直连时用 `JIANZHEN_CORS_ORIGINS`（逗号分隔）放行。详见 ADR-006 / ADR-007。

### 2. Web 服务（JDK 17 + Maven）

```bash
cd web
mvn -DskipTests package
java -jar target/jianzhen-web-1.0.0.jar
```

浏览器打开 `http://127.0.0.1:8080`。

### 3. 一键启动（Windows）

```bat
scripts\start_all.bat
```

## 数据来源

| 数据集 | 用途 | 获取方式 |
| --- | --- | --- |
| Synthbuster | **当前训练数据**：9 个生成器各 200 张 + 真实图 199 张 | Hugging Face 镜像，`python tools/fetch_synthbuster.py` |
| CIFAKE | 工程验证与消融实验（已本地就位） | Kaggle 公开下载，真实图与 Stable Diffusion 1.4 生成图各 6 万张 |
| GenImage | 早期基线数据，本轮不再使用（前三次基线的来源，已被 Synthbuster 取代） | 官方项目页公开下载，含 SD、SDXL、ADM、BigGAN 等多种生成器 |
| AIGC 检测赛题公开数据 | 泛化补充（可选） | 赛事平台公开下载 |
| 真实照片 | 负样本 | 数据集自带或 CC 类公开许可图片 |

全部数据仅用于本次竞赛研究，不二次分发，数据集文件与派生特征均不入库。
完整来源、授权与引用说明见 [docs/data.md](docs/data.md)。

## 数据准备

数据统一放到 `ai/data/raw/<目录名>/`，目录名即生成器名，真实图目录命名为 `real`：

```
ai/data/raw_synthbuster/     ← 当前训练用的根目录
├─ real/                     RAISE 真实照片 199 张
├─ dalle2/  dalle3/  firefly/  glide/  midjourney-v5/
└─ stable-diffusion-1-3/  stable-diffusion-1-4/  stable-diffusion-2/  stable-diffusion-xl/
                             （每个生成器 200 张）

ai/data/raw/                  ← 早期用 CIFAKE 跑通链路时留下的目录
├─ real/  sd14/
```

溯源器是多分类器，**至少要两类生成器**才能训练，所以当前用 Synthbuster（9 类）。
复现：`python tools/fetch_synthbuster.py --out data/raw_synthbuster --per-generator 200 --real 200`
（按文件名排序取前 N 张，可断点续传；镜像地址用 `--endpoint` 覆盖）。

**数据与模型权重不入库**。预处理规则（原生分辨率居中裁剪，不缩放）见
[ADR-009](docs/adr/ADR-009-预处理改为原生分辨率裁剪.md)——缩放会把真实照片的高频噪声抹平，
实测误报率从 0% 升到 99%。
缩放/重压缩增广试过一轮但**未上线**（原生 AUC 会掉 0.067，且没有阈值能满足误报 ≤1%），见 [ADR-010](docs/adr/ADR-010-缩放增广实验与不上线的理由.md)。

## 常用命令

```bash
cd ai

# 单图频谱与残差可视化
python -m src.freq_branch --img data/raw/real/001.jpg --out out/

# 提取特征并缓存（后端取 configs/base.yaml 的 model.backend；缓存会记下实际用的后端）
# --side 是裁剪边长：短边够大就居中裁剪、不重采样，短边不够才放大
python -m src.features --root data/raw_synthbuster --model resnet50 --side 512 --out out/sb/feat

# 训练线性探针并评测
python -m src.probe --feat out/feat_resnet50.npz --out models/probe.joblib

# 批量提取频域特征（按空域缓存对齐，保证两路逐行一致）
python -m src.freq_features --align out/sb/feat.npz --out out/sb/freq.npz

# 训练融合判决器（产出服务端约定的模型包 ModelBundle）
python -m src.fusion --spatial out/sb/feat.npz --freq out/sb/freq.npz --out models/detector.joblib

# 训练溯源器并注入模型包（可选；不注入时响应的 trace_available 为 false）
# --feature both：实测双路 Top1 0.74 / Top3 0.97，仅空域只有 0.46 / 0.77
python -m src.trace --spatial out/sb/feat.npz --freq out/sb/freq.npz --feature both \
    --out models/tracer.joblib --detector models/detector.joblib --loo

# 校准判决阈值，并把推荐阈值写进模型包（线上判决与 eval_loo 都读这个值）
python -m src.calibrate --spatial out/sb/feat.npz --freq out/sb/freq.npz --detector models/detector.joblib

# 留一生成器泛化实验（核心）；阈值默认取模型包里的线上值，也可用 --threshold 显式指定
# 实测（阈值 0.95）：平均 AUC 0.9750、最差 glide 0.8765；但同阈值下 firefly 召回只有 0.3600
python -m src.eval_loo --feat out/sb/feat.npz --freq out/sb/freq.npz --out out/sb/loo_fusion.csv

# 导出 ONNX 并量化
python -m src.export_onnx --model resnet50 --out models/backbone.onnx
```

## 测试

一条命令跑完全部检查（本地与 CI 用同一个脚本）：

```bash
python scripts/ci.py            # 架构测试 → 单元测试 →（装了 coverage 就）覆盖率
python scripts/ci.py --full     # 完整环境：额外要求"零 skip"与 coverage
python scripts/ci.py --java     # 额外跑 web 端的 mvn test
```

分环境安装依赖：

```bash
cd ai

# 轻量环境（不含 torch，一两分钟）：纯计算用例，快速反馈
pip install -r requirements-test-light.txt -r requirements-dev.txt
python -m pytest tests -q -rs

# 完整环境（含 torch）：全量用例，含 /infer 契约测试与推理主链路
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest tests -q -rs
```

Python 侧共 202 个用例（本地存在模型包时有 11 个会 skip，CI 的 `full` 环境全跑），覆盖：
配置生效与 fail fast、数据集扫描/去重/划分、频域分支的形状与维度固定、
融合判决器的单调性与存取一致、溯源器 Top-3 与拒识、**模型包的唯一格式与旧格式拒绝**、
**推理主链路（`features.extract` 的批处理/顺序/失败跳过/缓存读写、`eval_loo` 读缓存出带阈值的 CSV）**、
`/infer` 字段契约、mock 的 fail-fast、启动期行为（import 无副作用、未启动 503）与错误边界（500 不外泄、CORS 白名单）、
**架构约束（分层方向、import 无副作用、路径 hack、模块 docstring）与放行清单校验**、
**预处理契约（裁剪不重采样、两路裁剪窗口一致）**、
**上传大小上限的跨端一致性（Python 配置 / Spring 配置 / 前端三处同值、提示不写死数字）**、
**适用性提示 `caveats`（短边不足时给出、不改判决、读不出尺寸不把推理搞挂）**、
**主干后端口径（特征缓存记录实际后端、模型包记录 backend、服务端不一致就拒绝启动）**、
**文档与实现的一致性（对外文档不得出现已作废口径、溯源类别数与生成器清单一致、
`limits.md` 里每个指标数字都必须有出处、文档引用的债务 id 必须存在）**。

Java 侧 15 个用例（`mvn -B test`）：`InferClient` 的字段名/文件名/健康检查降级，
`DetectController` 的透传与三种错误区分（未传文件 / 推理服务不可用 / 推理服务报错），
以及超限时的 413 提示（数字来自配置，改配置后提示跟着变）。

CI 有三个 job：`unit` 用轻量环境做快速反馈；`full` 装完整依赖跑全量，并额外检查
**不允许出现 skip**（`scripts/check_no_skip.py`）——依赖缺失时 pytest 会静默跳过，
"没跑"不能算"通过"；`web` 跑 Java 单元测试。

协作规则见 [AGENTS.md](AGENTS.md)，已知但暂不修的问题见 `docs/debt_allowlist.py`（含复审条件）。

## 打包与离线准备

```powershell
# 打包提交用源码包（自动排除 .git、数据集、权重、构建产物）
powershell -ExecutionPolicy Bypass -File scripts\pack_submit.ps1

# 指定文件名（赛题序号 + 赛题名称 + 团队名称）
powershell -ExecutionPolicy Bypass -File scripts\pack_submit.ps1 -Name "01_鉴真_团队名称.zip"

# 在有网机器上下载离线依赖，供现场无网络时安装
powershell -ExecutionPolicy Bypass -File scripts\pack_offline.ps1
```

离线安装方式：

```powershell
cd ai
python -m pip install --no-index --find-links ..\vendor\py -r requirements.txt

cd ..\web
mvn -o -Dmaven.repo.local=..\vendor\m2 -DskipTests package
```

`pack_offline.ps1` 还会把 ResNet50 预训练权重下载到 `vendor\torch_cache`。现场断网时必须设置：

```bat
set TORCH_HOME=..\vendor\torch_cache
```

否则首次推理会尝试访问 `download.pytorch.org` 而卡住。`scripts\start_all.bat` 已自动检测该目录。

## 提交前检查

- 仓库与代码中不得出现姓名、学号、学院等身份信息
- 打包源码时删除 `.git` 目录
- 材料中注明数据来源与 AI 工具使用情况，见 [docs/data.md](docs/data.md)、[docs/ai-tools.md](docs/ai-tools.md)
- `/batch` 批量接口仅在契约中预留，本轮不实现（批量检测由前端逐张调 `/api/detect` 完成）

## 团队协作

分工、里程碑与协作规则见 [docs/tasks.md](docs/tasks.md)；接口约定见 [docs/api.md](docs/api.md)。
