"""从 Hugging Face 镜像拉取 Synthbuster 多生成器数据，按 `<out>/<生成器名>/` 落盘。

为什么需要它
------------
溯源器（`src/trace.py`）是多分类器，**至少要两类生成器**才能训练；只有 CIFAKE
那种单一生成器的数据时，它连 fit 都做不了。Synthbuster 覆盖 9 个生成器
（DALL·E 2/3、Firefly、GLIDE、Midjourney v5、SD 1.3/1.4/2/SDXL），正好补上这一块。

本脚本只负责"把图放进对的目录"，**不做任何预处理**：各生成器原生分辨率从
256（GLIDE）到 4288（RAISE 真实图）不等，尺度统一由特征提取阶段的
`src/features.py::_prep_native_pil` 完成（原生分辨率居中裁剪到 `infer.side`，
尽量不重采样，见 ADR-009），训练与推理走同一条规则。

用法（在 `ai` 目录下）::

    python tools/fetch_synthbuster.py --out data/raw_synthbuster --per-generator 200 --real 200

网络说明：本机若配置了代理，Hugging Face 会被 403 拦截，所以这里**显式绕过代理**
（`ProxyHandler({})`）。镜像地址可用 `--endpoint` 覆盖。
"""

import argparse
import concurrent.futures as cf
import json
import os
import re
import urllib.request

DEFAULT_ENDPOINT = "https://hf-mirror.com"
REPO = "Irma-5/Synthbuster_compressed"
GENERATORS = [
    "dalle2",
    "dalle3",
    "firefly",
    "glide",
    "midjourney-v5",
    "stable-diffusion-1-3",
    "stable-diffusion-1-4",
    "stable-diffusion-2",
    "stable-diffusion-xl",
]

# 显式绕过代理：走系统代理时 hf-mirror 会返回 403
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_NEXT_LINK = re.compile(r'<([^>]+)>\s*;\s*rel="next"')


def _get(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with _OPENER.open(req, timeout=timeout) as r:
        return r.read(), r.headers.get("Link", "")


def list_files(endpoint, subdir):
    """列出仓库某个子目录下的全部文件（自动翻页）。"""
    url = f"{endpoint}/api/datasets/{REPO}/tree/main/{subdir}"
    files = []
    while url:
        raw, link = _get(url)
        files.extend(x for x in json.loads(raw) if x.get("type") == "file")
        match = _NEXT_LINK.search(link or "")
        url = match.group(1) if match else ""
    return sorted(f["path"] for f in files)


def fetch(task):
    """下载单个文件；已存在且非空则跳过（可断点续传）。"""
    url, path = task
    if os.path.exists(path) and os.path.getsize(path) > 20000:
        return True
    tmp = path + ".part"
    for attempt in range(3):
        try:
            data, _ = _get(url, timeout=180)
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
            return True
        except Exception as exc:  # 网络抖动重试三次再放弃
            err = exc
    print(f"失败 {os.path.basename(path)}: {err}")
    return False


def main():
    p = argparse.ArgumentParser(description="拉取 Synthbuster 多生成器数据")
    p.add_argument("--out", default="data/raw_synthbuster", help="输出根目录（其下按生成器建子目录）")
    p.add_argument("--per-generator", type=int, default=200, help="每个生成器取多少张")
    p.add_argument("--real", type=int, default=200, help="真实图取多少张")
    p.add_argument("--workers", type=int, default=8, help="并发下载线程数")
    p.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help="Hugging Face 镜像地址")
    a = p.parse_args()

    plan = [(f"orig/fake/{g}", g, a.per_generator) for g in GENERATORS]
    plan.append(("orig/real", "real", a.real))

    tasks = []
    for subdir, name, limit in plan:
        names = list_files(a.endpoint, subdir)
        if not names:
            raise SystemExit(f"目录为空或不可达：{subdir}")
        outdir = os.path.join(a.out, name)
        os.makedirs(outdir, exist_ok=True)
        for remote in names[:limit]:
            url = f"{a.endpoint}/datasets/{REPO}/resolve/main/{remote}"
            tasks.append((url, os.path.join(outdir, os.path.basename(remote))))
        print(f"{name:<24} 计划 {min(limit, len(names))} 张（目录共 {len(names)} 张）")

    print(f"合计 {len(tasks)} 张，开始下载……")
    done = 0
    ok = 0
    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        for result in ex.map(fetch, tasks):
            done += 1
            ok += bool(result)
            if done % 100 == 0 or done == len(tasks):
                print(f"  进度 {done}/{len(tasks)}，成功 {ok}")

    print(f"完成：成功 {ok}/{len(tasks)}，目录 {a.out}")
    if ok < len(tasks):
        raise SystemExit("有文件下载失败，可重跑本脚本（已下载的会跳过）")


if __name__ == "__main__":
    main()
