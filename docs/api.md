# 接口契约（冻结）

> 本文件在项目启动时定稿。任何字段变更须三人同步，并在 PR 说明中标注影响范围。
> 变更记录追加在文末，不改动上文。

## 1. AI 推理服务

Base URL：`http://127.0.0.1:8001`

### 1.1 健康检查

```
GET /health
```

响应：

```json
{ "status": "ok", "mode": "mock", "model": "resnet50", "version": "0.1.0" }
```

`mode` 取值：`mock`（未加载模型）或 `real`（已加载模型）。

### 1.2 单图推理

```
POST /infer
Content-Type: multipart/form-data
```

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| file | file | 是 | 待检测图像，支持 jpg/png/webp，单文件不超过 32MB（上限以 `ai/configs/base.yaml` 的 `infer.max_bytes` 为准，Web 与前端必须同值，由 `ai/tests/test_upload_limit.py` 校验） |

成功响应 `200`：

```json
{
  "verdict": "fake",
  "confidence": 0.93,
  "score": 0.87,
  "source_top3": [
    { "name": "sdxl", "prob": 0.62 },
    { "name": "sd15", "prob": 0.21 },
    { "name": "midjourney", "prob": 0.08 }
  ],
  "elapsed_ms": 210,
  "mode": "real",
  "caveats": [],
  "images": {
    "heatmap": "data:image/png;base64,...",
    "spectrum": "data:image/png;base64,...",
    "residual": "data:image/png;base64,..."
  }
}
```

字段约定：

| 字段 | 类型 | 取值范围 | 说明 |
|---|---|---|---|
| verdict | string | `real` / `fake` / `unknown` | `unknown` 表示置信度低于阈值，不建议直接采信 |
| confidence | float | 0 ~ 0.999 | 对**该判定本身**的确信程度，与 `score` 方向相反：判 `fake` 时等于 `score`，判 `real` 时等于 `1 - score`。上限 0.999，不出现 100% |
| score | float | 0 ~ 1 | 生成图得分，越大越可能是生成图 |
| source_top3 | array | 长度 0 ~ 3 | 判定为 `fake` 时给出；按概率降序 |
| elapsed_ms | int | >= 0 | 服务端推理耗时，不含网络 |
| mode | string | `mock` / `real` | 便于前端区分演示数据 |
| caveats | array | 长度 0 ~ N，元素为 string | **适用性提示**，每条是一句可直接展示的话；空数组表示无提示。只描述"这张图不在模型适用范围内"，**不影响 verdict**——把"模型不确定"（`unknown`）和"输入不适用"（`caveats`）分开 |
| images | object | 三个 key 均可能为 null | base64 data URL，可直接放进 img 的 src |

错误响应：

| 状态码 | 场景 | 响应体 |
|---|---|---|
| 400 | 文件缺失、格式不支持、超过大小限制 | `{"detail": "具体原因"}` |
| 500 | 推理异常 | `{"detail": "推理失败（错误编号 X，详见服务端日志）"}` |
| 503 | 服务尚未完成启动（模型加载未结束） | `{"detail": "服务尚未完成启动"}` |

> 2026-12-11 起，500 不再回传具体异常文本（原文可能带本地路径、文件名或堆栈片段），
> 只回错误编号；细节写服务端日志，凭编号可定位。503 是 C7 把模型加载移入 lifespan 之后
> 新增的状态：启动流程没走完时不提供任何数据，而不是返回 mock 假结果。见文末变更记录。

### 1.3 跨域

浏览器只访问 Web 端的 `/api/*`，由 Spring 服务端转发到本服务，因此推理服务**默认不允许任何跨域**。
确需直连时用环境变量 `JIANZHEN_CORS_ORIGINS`（逗号分隔）显式放行，方法只放开 `GET` / `POST`：

```bash
set JIANZHEN_CORS_ORIGINS=http://127.0.0.1:8080,http://localhost:8080
```

### 1.4 批量推理（可选，M3 之后再实现）

```
POST /batch
Content-Type: multipart/form-data
```

响应：

```json
{ "task_id": "20261129-001", "total": 20, "items": [ { "file": "a.jpg", "verdict": "fake", "confidence": 0.9 } ] }
```

## 2. Web 业务服务

Base URL：`http://127.0.0.1:8080`

### 2.1 页面

| 路径 | 说明 |
|---|---|
| `/` | 检测页 |
| `/batch` | 批量页（可选） |

### 2.2 检测代理

```
POST /api/detect
Content-Type: multipart/form-data
file: <图片>
```

响应：**原样透传** AI 服务的 JSON 结构，不额外包装一层。Web 层只负责转发与记录，不改变字段。

### 2.3 服务状态

```
GET /api/health
```

响应：

```json
{ "web": "ok", "ai": "ok", "ai_mode": "mock" }
```

若 AI 服务不可达，返回 `{"web":"ok","ai":"down","ai_mode":null}`，HTTP 状态码仍为 200，由前端提示。

## 3. mock 模式约定

> 2026-12-11 起，mock 不再是“缺模型时的默认行为”，改为**显式开启**；原因见文末变更记录。

进入条件：

- 显式设置环境变量 `JIANZHEN_MOCK=1`（或 `JIANZHEN_REQUIRE_MODEL=0`，仅本地调试）；
- 且模型文件缺失，或加载失败。

未设置时，模型缺失或加载失败会让服务**启动失败**（退出码非 0），不会返回假数据。

进入 mock 后返回结构完整的假数据，其中：

- `mode` 固定为 `mock`
- `confidence` 使用固定值 `0.88`
- `images` 使用服务端生成的真实频谱与残差图（由上传图计算），保证前端展示效果接近真实
- Web 页面必须显示 MOCK 横幅与水印：单图结果卡、批量结果卡都会打上，批量每一行额外标 `MOCK`

目的是让 Web 侧在模型未就绪时就能完成界面与联调，同时保证假判决不会被误当成真结果。

## 4. 变更记录

| 日期 | 变更 | 提出人 | 影响 |
|---|---|---|---|
| 2026-11-22 | 初版冻结 | — | — |
| 2026-12-11 | mock 改为显式开启（默认 fail fast）并强制前端水印；运行参数改由 `ai/configs/base.yaml` 单一来源 | — | 服务端启动行为、字段不变、前端新增水印；见 ADR-005 |
| 2026-12-11 | 模型包收敛为唯一格式 `ModelBundle`（`ai/src/bundle.py`）：旧格式与版本不匹配直接报错；包内记录 `model_name` / `infer_side`，与配置不一致拒绝启动 | — | 旧模型包必须重新导出（`src.fusion` → `src.trace --detector` → `src.calibrate --detector`）；见 ADR-006 |
| 2026-12-11 | 模型加载移入 lifespan，运行时状态挂 `app.state`；import 不再有副作用；启动未完成返回 503 | — | 字段不变；测试与脚本可安全 import `service.main`；见 ADR-007 |
| 2026-12-11 | 500 只回错误编号，细节写日志；CORS 默认关闭，改 `JIANZHEN_CORS_ORIGINS` 白名单 | — | 500 响应体文本变化（前端只展示 `detail`，无需改动）；见 ADR-007 |
| 2026-12-14 | 单文件上限 10MB → 32MB；上限改由 `ai/configs/base.yaml` 的 `infer.max_bytes` 唯一决定，Web 与前端同值并由 `ai/tests/test_upload_limit.py` 强制校验 | — | 字段不变；原先 >10MB 的图（Synthbuster 1999 张里有 195 张）从 413 变为可检测；见 ADR-011 |
| 2026-12-14 | 新增 `caveats` 数组：短边不足 `infer.side` 的图（推理时会被放大）返回一条适用性提示；**不改 verdict** | — | 新增字段，mock 与 real 都会返回；前端展示提示，Java 层原样透传无需改动；见 ADR-013 |
