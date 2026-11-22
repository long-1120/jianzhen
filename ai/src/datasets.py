"""数据集扫描、去重与划分。

约定数据布局：data/raw/<生成器名>/*.jpg，真实图目录名固定为 real
（也兼容 nature / authentic，统一映射为生成器名 "real"）。

每条记录为 dict：
    {"path": 绝对或相对路径字符串, "label": 0/1, "generator": 生成器名}
其中 label=0 表示真实图，label=1 表示生成图。
"""

import hashlib
import json
import random
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
REAL_DIR_NAMES = {"real", "nature", "authentic"}


def scan(root):
    """扫描 root 下的生成器子目录，返回记录列表。

    目录不存在或目录下没有任何图片时抛出 FileNotFoundError 并给出中文提示。
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(
            f"数据根目录不存在：{root}。请按 data/raw/<生成器名>/ 的布局准备数据。"
        )

    records = []
    # 排序保证多次运行结果稳定
    for gen_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        dir_name = gen_dir.name
        is_real = dir_name.lower() in REAL_DIR_NAMES
        generator = "real" if is_real else dir_name
        label = 0 if is_real else 1
        for file_path in sorted(p for p in gen_dir.rglob("*") if p.is_file()):
            if file_path.suffix.lower() in IMG_EXTS:
                records.append(
                    {"path": str(file_path), "label": label, "generator": generator}
                )

    if not records:
        raise FileNotFoundError(
            f"目录 {root} 下没有找到任何图片，请检查子目录命名与图片后缀（jpg/png/webp）。"
        )
    return records


def quick_hash(path, chunk=65536):
    """廉价去重哈希：文件大小 + 头部 64KB 的 md5。

    只看头部能识破重复导入与常见截断副本，同时避免读完整个大文件。
    """
    h = hashlib.md5()
    size = 0
    with open(path, "rb") as f:
        size = f.seek(0, 2)
        f.seek(0)
        h.update(str(size).encode("ascii"))
        h.update(f.read(chunk))
    return h.hexdigest()


def dedup(records):
    """按 quick_hash 去重，保留首次出现的记录，并打印去重数量。"""
    seen = set()
    kept = []
    for rec in records:
        try:
            digest = quick_hash(rec["path"])
        except OSError as exc:
            print(f"[警告] 无法读取文件，已跳过：{rec['path']}（{exc}）")
            continue
        if digest in seen:
            continue
        seen.add(digest)
        kept.append(rec)

    removed = len(records) - len(kept)
    print(f"去重完成：原始 {len(records)} 张，保留 {len(kept)} 张，移除 {removed} 张重复图")
    return kept


def loo_split(records, holdout_generator):
    """留一生成器划分：该生成器全部样本作为测试集，其余作为训练集。

    这是检验「能否泛化到训练时没见过的生成器」的核心设置。
    """
    train = [r for r in records if r["generator"] != holdout_generator]
    test = [r for r in records if r["generator"] == holdout_generator]
    if not test:
        raise ValueError(f"记录中没有生成器 {holdout_generator} 的样本，无法做留出评测")
    if not train:
        raise ValueError("训练集为空，请至少提供两个生成器目录")
    return train, test


def grouped_split(records, test_ratio=0.2, seed=42):
    """按「同源分组」划分，避免同源图同时出现在训练集与测试集。

    分组键为 (generator, Path(path).stem.split("_")[0])，假设文件名中第一个下划线
    之前的部分标识同一张源图（例如同一张原图的多次增强/多次采样）。若数据没有这个
    命名约定，分组会退化为按生成器内前缀切分，仍然比纯随机划分更保守。
    """
    groups = {}
    for rec in records:
        gen = rec["generator"]
        src = Path(rec["path"]).stem.split("_")[0]
        groups.setdefault((gen, src), []).append(rec)

    keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)

    target = int(round(len(records) * test_ratio))
    train, test = [], []
    for i, key in enumerate(keys):
        # 至少保留一个分组给训练集，避免测试集吃掉全部样本
        into_test = len(test) < target and i < len(keys) - 1
        (test if into_test else train).extend(groups[key])

    if not train or not test:
        raise ValueError("分组划分失败：训练集或测试集为空，请调整 test_ratio 或补充数据")
    return train, test


def save_meta(records, path):
    """把记录列表写成 json，便于复现某次划分。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"元数据已保存：{path}")


def load_meta(path):
    """读取 save_meta 写出的 json 记录列表。"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
