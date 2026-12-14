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

**复审条件不是待办。** 2026-12-14 起本清单里的问题一律按已知局限定性，本轮不再修改模型、
阈值或预处理去修它们。`review_when` 回答的是"什么情况下这条局限值得重新审视"，
用来防止问题被永久遗忘，不构成修复计划，也不该被当成排期。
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
    Debt(
        id="center-crop-ignores-borders",
        path="ai/src/features.py",
        anchor="居中裁剪 side×side",
        problem="预处理只取图像中心 512×512，边缘区域的篡改看不到。",
        reason="多块裁剪 + 投票能把覆盖率补回来，但推理成本 ×N，聚合口径（平均/最大/任一）"
        "又是一个要重新校准的阈值；当前先保证单块口径正确。",
        basis="docs/adr/ADR-009-预处理改为原生分辨率裁剪.md",
        review_when="出现边缘篡改漏检的真实案例时，实现多块裁剪并重新校准阈值。",
    ),
    Debt(
        id="resampled-real-photo-misclassified",
        path="docs/adr/ADR-010-缩放增广实验与不上线的理由.md",
        anchor="天花板约 AUC 0.82",
        problem="模型靠「高频噪声是否还在」判真假，因此已经被缩小过的真实照片会被判成生成图。"
        "按源图分组切分后实测：缩放变体上真实图误报 100%，AUC 只有 0.4175（比瞎猜还差）。"
        "社交软件与手机分享都会缩图，这是最影响真实使用的缺陷。",
        reason="2026-12-14 试过训练增广（缩放/重压缩，真实图与生成图一视同仁）："
        "缩放 AUC 0.4175 → 0.8186，但原生 AUC 0.9974 → 0.9307，且没有任何阈值能满足误报 ≤1%。"
        "加权、换 MLP、重采样检测器弃权、软路由都试过，全部更差——冻结特征的可分性天花板就在 0.82 左右。"
        "所以保留现有模型包，把结论与复审条件写进 ADR-010。",
        basis="docs/adr/ADR-010-缩放增广实验与不上线的理由.md、docs/data.md 第八节",
        review_when="主干改为微调、引入重采样/噪声取证特征，或拿到真实社交软件压缩链路样本后，"
        "重跑 ai/tools/retrain_robust.py；出现「原生 AUC 不掉且缩放 AUC ≥ 0.95」的方案时重新评估上线。",
    ),
    Debt(
        id="docs-vs-bundle-not-checked-in-ci",
        path="ai/tests/test_docs_consistency.py",
        anchor="CI 里没有模型包，这条只做「不冲突」检查",
        problem="文档与模型包的一致性（溯源类别、判决阈值）只能在本地校验：模型包不入库，"
        "CI 里 test_docs_consistency.py 拿不到它，这两条断言在 CI 上等于没跑。",
        reason="模型包与数据集都不入库是既定约束（离线交付 + 不二次分发），"
        "CI 只能校验文档之间、以及文档与 tools/fetch_synthbuster.py 的 GENERATORS 是否自洽。",
        basis="docs/limits.md、docs/data.md 第七节",
        review_when="模型包（或一个只含类别名与阈值的小型元数据文件）能入库后，"
        "把这两条断言从「本地生效」改成无条件执行。",
    ),
    Debt(
        id="tracer-does-not-reject-unknown-generators",
        path="ai/src/trace.py",
        anchor="最高概率低于 0.4 时返回空列表",
        problem="溯源器对训练时没见过的生成器几乎不拒识：留一实验里被留出的生成器"
        "Top1 命中 0，拒识率只有 0.0000~0.0600，会被自信地归到某个已知生成器。"
        "更严重的是它**不能当第二意见**：区分「未知生成图 vs 真实图」的平均 AUC 只有 0.4623"
        "（等同随机，多数折低于 0.5，真实图拿到的 max-prob 反而更高）。",
        reason="0.4 这个拒识阈值是按已知类内分布定的，没有用留一实验校准过；"
        "要修需要把拒识阈值也纳入 calibrate 的口径。"
        "2026-12-14 曾设想用它提示未知生成器，实测否掉后撤回（见 ADR-013）。",
        basis="docs/data.md 第七节、ai/src/trace.py 的 --loo 输出、docs/baseline.md「未知生成器的三条补救路径」",
        review_when="把拒识阈值改为按留一实验校准（或改用 one-vs-rest 的置信度）后重测；"
        "若留一溯源器对未知生成器的区分 AUC 仍低于 0.6，就放弃「溯源器兼作未知探测器」这条路。",
    ),
    Debt(
        id="small-native-image-unreliable",
        path="ai/service/main.py",
        anchor="图片短边仅",
        problem="短边不足 infer.side 的图会被预处理放大（唯一引入插值的情形），这条路径对真实照片不可靠："
        "原生 384 的真实图有 0.500 被判成 fake（原生 512 基线 0.020），中位分数 0.9451。"
        "截图、表情包、网页缩略图都会走到这里。",
        reason="修它要么改预处理（小图改用填充而不是放大）并重训，要么引入多尺度训练，"
        "都属于要重训模型包的动作，代价与缩放增广实验同量级（见 ADR-010）。"
        "当前选择是把条件说清楚：响应新增 caveats 字段提示适用性，不改 verdict。",
        basis="docs/baseline.md「原生小图（短边不足 512）实测」、docs/limits.md L6、docs/adr/ADR-013-阈值不动与适用性提示.md",
        review_when="拿到原生小图样本（不是从大图裁出来的）后重测；"
        "若小图改用填充预处理并重训后，原生 384 误报降到 0.0500 以下且原生 512 指标不掉，再评估上线。",
    ),
    Debt(
        id="backend-not-in-older-bundles",
        path="ai/src/bundle.py",
        anchor="backend: str = \"\"",
        problem="模型包从 2026-12-14 起才记录主干后端；此前导出的包 backend 为空，"
        "服务启动时只能提示「无法校验」，不会拒绝——用错主干（timm vs torchvision）"
        "仍可能静默发生，代价是同一批真实图基线判对率从 0.940 掉到 0.870。",
        reason="老模型包不在库里（权重不入库），无法统一补写；强制拒绝等于要求所有持有者重训。"
        "因此保留启动警告，并在配置里把后端固定为 torchvision（不再 auto）。",
        basis="docs/baseline.md「顺带发现：用错主干后端会静默掉点」、docs/adr/ADR-013-阈值不动与适用性提示.md",
        review_when="所有在用的模型包都按新流程导出（特征缓存记录 backend、模型包写入 backend）后，"
        "把启动时的警告改成拒绝启动。",
    ),
)
