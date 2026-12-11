"""放行清单：已知问题登记处。

为什么需要它
------------
技术债最常见的死法不是"没人修"，而是"没人记得"——问题被默许存在，三年后没人知道
它当初为什么被放行、什么条件下该重新审视。这份清单要求每条都写清：

- **位置**（path + anchor）：anchor 是一句代码/文档原文，用来确认"这条债务还在那里"；
  代码改没了而条目还在，测试会红——**清单不会比代码活得更久**。
- **理由**：当初为什么接受它；
- **依据**：这个判断写在哪份 ADR / 文档里；
- **复审条件**：什么条件满足时该重新审视或删掉它。

清单本身不是免死金牌：它只保证"每条已知问题都有归属和到期条件"。
校验由 ai/tests/test_debt_allowlist.py 执行（位置存在、字段齐全、id 不重复）。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Debt:
    id: str
    path: str
    anchor: str
    problem: str
    reason: str
    basis: str
    review_when: str


ALLOWLIST: tuple[Debt, ...] = (
    Debt(
        id="fusion-selfcheck-fixed-threshold",
        path="ai/src/fusion.py",
        anchor="这里的 0.5 只是训练自检的固定参考线",
        problem="训练自检打印 ACC/AUC/AP 时用固定阈值 0.5，与线上判决阈值不同源。",
        reason="自检只用来判断模型是否收敛、是否明显欠拟合；线上与 eval_loo 都读模型包里的阈值。",
        basis="docs/adr/ADR-005-运行参数单一来源与阈值归属.md",
        review_when="calibrate 支持对任意模型包重算阈值之后，自检也改成读同一个值。",
    ),
    Debt(
        id="import-time-env-defaults",
        path="ai/service/main.py",
        anchor='os.environ.setdefault("HF_HUB_OFFLINE"',
        problem="service.main 在 import 期设置环境变量，是架构测试「import 无副作用」的例外。",
        reason="HF_HUB_OFFLINE 必须早于 timm/torch 导入才生效，否则启动会去联网检查权重并卡住。",
        basis="docs/adr/ADR-007-启动期加载与错误边界.md",
        review_when="权重加载改为显式离线参数（timm 的 pretrained_cfg_overlay / torch.hub 离线目录）后删除这段。",
    ),
    Debt(
        id="only-two-generators-in-data",
        path="README.md",
        anchor="Stable Diffusion 1.5（待补）",
        problem="数据侧目前只有 real 与 sd14 两类，留一生成器实验只有一个 fold，说服力有限。",
        reason="GenImage 尚未下载到位；先用 CIFAKE 完成工程验证。",
        basis="docs/data.md、docs/limits.md",
        review_when="GenImage 到位、生成器目录达到 4 个以上时重跑留一实验并更新报告。",
    ),
    Debt(
        id="backbone-loading-untested",
        path="ai/src/features.py",
        anchor="def load_backbone(",
        problem="load_backbone（下载/加载预训练主干）没有自动化测试。",
        reason="它要联网下权重，放进 CI 既慢又不稳定；extract 的批处理、顺序、失败跳过已用假主干覆盖。",
        basis="ai/tests/test_extract.py",
        review_when="CI 能缓存权重（scripts/pack_offline.ps1 产出的 vendor/torch_cache）后，补一条真实主干的冒烟用例。",
    ),
    Debt(
        id="batch-endpoint-not-implemented",
        path="README.md",
        anchor="批量接口仅在契约中预留",
        problem="/batch 批量接口只在契约里预留，尚未实现。",
        reason="M3 之后视进度决定；前端已支持多选批量检测，逐条调用 /infer 即可满足演示。",
        basis="docs/api.md",
        review_when="决定做批量推理时实现；或确认不做后，把契约里的 /batch 一并删掉。",
    ),
    Debt(
        id="no-lint-or-typecheck",
        path="scripts/ci.py",
        anchor="一条命令的质量门",
        problem="质量门里没有 ruff / mypy，只有 AST 架构测试。",
        reason="当前开发环境无法稳定安装这两个工具，贸然加门禁会红在一时修不完的历史代码上；"
        "先用架构测试锁住最关键的结构约束（分层方向、import 无副作用、路径 hack）。",
        basis="docs/adr/ADR-008-质量门与放行清单.md",
        review_when="能稳定安装后，先以「只报不拦」模式接入一个迭代，确认噪声可控再开拦截。",
    ),
    Debt(
        id="java-response-contract-not-asserted",
        path="web/src/main/java/com/jianzhen/client/InferClient.java",
        anchor="public String detect(",
        problem="Java 侧只做透传，没有对 docs/api.md 的响应字段做断言。",
        reason="字段契约由 Python 侧的 /infer 契约测试锁住；Java 不解析、不改写响应体。",
        basis="docs/api.md、ai/tests/test_service_contract.py",
        review_when="Java 侧开始读取或改写响应字段（例如自己算 verdict）时，必须补字段级契约测试。",
    ),
    Debt(
        id="frontend-single-html-untested",
        path="web/src/main/resources/static/index.html",
        anchor="<title>鉴真 · AI 生成图像检测</title>",
        problem="前端是 1105 行的单个静态 HTML，没有模板引擎、没有构建、也没有任何测试。",
        reason="赛题交付要求是普通笔记本断网可跑，引入前端构建链会增加离线交付成本；"
        "交互逻辑（MOCK 水印、批量汇总）目前靠人工点验。",
        basis="docs/overview.md、README 架构图",
        review_when="页面逻辑继续增长（超过 2000 行或出现多页面）时，拆出可测试的 JS 模块并加前端测试。",
    ),
    Debt(
        id="eval-loo-runs-on-synthetic-features",
        path="ai/tests/test_eval_loo.py",
        anchor="def test_main_writes_csv_with_threshold_column",
        problem="留一实验的端到端测试跑在合成特征缓存上，没有真实图片的回归。",
        reason="数据集与权重不入库，CI 无法复现真实数据上的指标。",
        basis="docs/data.md",
        review_when="有一个可入库的小型 fixture（每类 20 张左右）后，把端到端用例改成跑真实图片。",
    ),
)
