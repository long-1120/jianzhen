"""从 Lorem Picsum 拉取公开真实照片，补充「真实」类的场景多样性。

图源来自 Unsplash，遵循 Unsplash License，可自由使用。默认下载到 ai/data/raw_phone，
该目录属数据，不入库。用法（在 ai 目录下）：

    python tools/fetch_phone.py --n 400
"""
import argparse
import concurrent.futures as cf
import os
import urllib.request


def fetch(args):
    i, out, w, h = args
    path = os.path.join(out, f"web_{i:04d}.jpg")
    if os.path.exists(path) and os.path.getsize(path) > 20000:
        return True
    url = f"https://picsum.photos/seed/jz{i:04d}/{w}/{h}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r, open(path, "wb") as f:
            f.write(r.read())
        return True
    except Exception as e:
        print(f"失败 {i}: {e}")
        return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/raw_phone")
    p.add_argument("--n", type=int, default=400)
    p.add_argument("--width", type=int, default=1600)
    p.add_argument("--height", type=int, default=1200)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tasks = [(i, a.out, a.width, a.height) for i in range(1, a.n + 1)]
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        ok = sum(1 for r in ex.map(fetch, tasks) if r)
    print(f"完成：成功 {ok}/{a.n}，目录 {a.out}")


if __name__ == "__main__":
    main()
