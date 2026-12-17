"""抽出済みの手書き線と赤い基準線から、各辺の最大のずれと合計を求める。

採点規則は「各辺について赤い基準線から最も離れた手書き線までの距離を取り、
8辺分を足す」。基準線は8個のマーカーを結ぶ8本の直線 (合計 1036 mm) で、
辺の切れ目はマーカーの位置で決まる。1 px = 25.4/600 mm で mm に直す。
"""

from __future__ import annotations

import argparse
import csv
import itertools
import re
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class ScoreConfig:
    hsv_lower: list[int]
    hsv_upper: list[int]
    marker_min_area: int
    erase_px: int
    blob_area: int
    blob_long: int
    blob_ratio: float
    dpi: int
    body_long: int
    max_dev_mm: float
    edge_near_mm: float


def split_hsv(img):
    return cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))


def ellipse(ksize: int):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))


def line_ratio(ys, xs) -> float:
    """画素の広がりの 短軸/長軸。直線なら 0 に近く、丸い塊なら 1 に近い。

    外接矩形の縦横比は斜めの線でも 1 になってしまうので使えない。
    """
    c = np.stack([xs - xs.mean(), ys - ys.mean()])
    w = np.linalg.eigvalsh(np.cov(c))
    return float(np.sqrt(max(w[0], 0.0) / w[1])) if w[1] > 0 else 1.0


def find_markers(ref, cfg: ScoreConfig):
    """基準画像から8個のマーカー (黄7個 + 赤1個) の重心を求める。

    返り値は (重心の座標, 印刷された赤い始点マーカーのマスク)。
    この赤は記入前から紙にあるので、手書きの赤い基準線とは区別して消す。
    """
    h, s, v = split_hsv(ref)
    lo, hi = cfg.hsv_lower, cfg.hsv_upper
    yellow = (h >= lo[0]) & (h <= hi[0]) & (s >= lo[1]) & (s <= hi[1]) & (v >= lo[2])
    red = ((h <= 10) | (h >= 170)) & (s >= 80)
    pts = []
    printed_red = np.zeros(red.shape, bool)
    for mask, is_red in ((red, True), (yellow, False)):
        n, lab, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        big = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > cfg.marker_min_area]
        pts += [(float(cen[i][0]), float(cen[i][1])) for i in big]
        if is_red:
            printed_red = np.isin(lab, big)
    if len(pts) != 8:
        raise RuntimeError(f"マーカーが 8 個ではなく {len(pts)} 個検出されました")
    return np.array(pts), printed_red


def clean_guide(guide, printed_red_d, cfg: ScoreConfig):
    """赤い基準線から 印刷された始点マーカー と 手書きの赤い丸数字 を除く。

    丸数字は 小さくない / 長辺が短い / 丸い の3条件で判定する。
    """
    out = guide & ~printed_red_d
    n, lab, st, _ = cv2.connectedComponentsWithStats(out.astype(np.uint8), 8)
    keep = np.ones(n, bool)
    keep[0] = False
    for i in range(1, n):
        w = int(st[i, cv2.CC_STAT_WIDTH])
        h = int(st[i, cv2.CC_STAT_HEIGHT])
        if st[i, cv2.CC_STAT_AREA] >= cfg.blob_area and max(w, h) < cfg.blob_long:
            ys, xs = np.nonzero(lab == i)
            if line_ratio(ys, xs) > cfg.blob_ratio:
                keep[i] = False
    return keep[lab]


def marker_cycle(pts, guide, cfg: ScoreConfig, mm: float) -> list[int]:
    """8個のマーカーを基準線に沿った一周の順番に並べる。

    2点を結ぶ線分が赤い基準線にどれだけ重なるかを測り、重なりの大きい順に
    「各点の次数は2まで」「閉路を作らない」という条件で8本選ぶ。
    実測では本物の辺が 0.89〜1.00、それ以外は 0.12 以下で、間は十分に広い。
    """
    near = cv2.dilate(
        guide.astype(np.uint8), ellipse(2 * int(round(cfg.edge_near_mm / mm)) + 1)
    ).astype(bool)
    t = np.linspace(0.15, 0.85, 200)[:, None]
    cand = []
    for a, b in itertools.combinations(range(len(pts)), 2):
        q = pts[a] + t * (pts[b] - pts[a])
        xs = np.clip(q[:, 0].astype(int), 0, near.shape[1] - 1)
        ys = np.clip(q[:, 1].astype(int), 0, near.shape[0] - 1)
        cand.append((float(near[ys, xs].mean()), a, b))
    cand.sort(reverse=True)
    deg = [0] * len(pts)
    parent = list(range(len(pts)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    edges = []
    for _, a, b in cand:
        if len(edges) == len(pts) - 1:
            break
        if deg[a] < 2 and deg[b] < 2 and root(a) != root(b):
            parent[root(a)] = root(b)
            deg[a] += 1
            deg[b] += 1
            edges.append((a, b))
    ends = [i for i in range(len(pts)) if deg[i] < 2]
    if len(ends) != 2:
        raise RuntimeError(f"辺の選び方が一周になりません (端点 {len(ends)} 個)")
    edges.append((ends[0], ends[1]))
    adj = {i: [] for i in range(len(pts))}
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    order, prev, cur = [0], -1, 0
    while len(order) < len(pts):
        nxt = [x for x in adj[cur] if x != prev][0]
        order.append(nxt)
        prev, cur = cur, nxt
    return order


def select_body(line, dist, cfg: ScoreConfig):
    """線の画素から コース外の成分 と 孤立した汚れ を除く。

    返り値は (線の本体だけの画素, コース内に残った画素)。
    成分ごとに基準線までの距離の中央値を見て、max_dev_mm より遠ければ
    コース外の混入 (紙の枠や綴じ穴) として捨てる。
    さらに長辺が body_long 未満の成分は点や汚れなので、最大値を汚さないよう除く。
    """
    n, lab, st, _ = cv2.connectedComponentsWithStats(line.astype(np.uint8), 8)
    ys, xs = np.nonzero(line)
    lb, dv = lab[ys, xs], dist[ys, xs]
    srt = np.argsort(lb, kind="stable")
    lb_s, dv_s = lb[srt], dv[srt]
    bounds = np.searchsorted(lb_s, np.arange(n + 1))
    med = np.zeros(n, np.float32)
    for i in range(1, n):
        part = dv_s[bounds[i]:bounds[i + 1]]
        if len(part):
            med[i] = np.median(part)
    keep = med <= cfg.max_dev_mm
    keep[0] = False
    long_side = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT])
    return (keep & (long_side >= cfg.body_long))[lab], keep[lab]


def segment_of(ys, xs, pts, order):
    """各画素が8辺のどれに属するかを、線分への最短距離で決める。"""
    q = np.stack([xs, ys], 1).astype(np.float32)
    best = np.full(len(q), np.inf, np.float32)
    seg = np.zeros(len(q), np.int8)
    for k in range(len(order)):
        p0 = pts[order[k]]
        p1 = pts[order[(k + 1) % len(order)]]
        d = p1 - p0
        t = np.clip(((q - p0) @ d) / float(d @ d), 0.0, 1.0)
        dd = np.hypot(*(q - (p0 + t[:, None] * d)).T)
        u = dd < best
        best[u] = dd[u]
        seg[u] = k
    return seg


def score_page(line, guide, pts, order, cfg: ScoreConfig, mm: float) -> dict:
    """1枚を採点する。各辺について基準線から最も離れた画素までの距離を取る。

    body は線の本体だけ、all はコース内に残った全画素。
    線の本体が無く測れない辺は None にする。0 にすると何も描かなかった人を
    有利にしてしまうので、合計からは外して missing_segments として数える。
    """
    dist = cv2.distanceTransform((~guide).astype(np.uint8), cv2.DIST_L2, 5) * mm
    body_m, keep_m = select_body(line, dist, cfg)
    ys, xs = np.nonzero(line)
    dv = dist[ys, xs]
    res: dict = {"dropped_px": int((~keep_m[ys, xs]).sum()),
                 "body_px": int(body_m.sum())}
    for tag, pick in (("body", body_m), ("all", keep_m)):
        sel = pick[ys, xs]
        if not sel.any():
            res[tag] = [None] * len(order)
            continue
        seg = segment_of(ys[sel], xs[sel], pts, order)
        d = dv[sel]
        res[tag] = [
            round(float(d[seg == k].max()), 2) if (seg == k).any() else None
            for k in range(len(order))
        ]
    sel = body_m[ys, xs]
    dev = np.zeros(line.shape, np.uint8)
    if sel.any():
        dev[ys[sel], xs[sel]] = np.clip(np.rint(dv[sel] * 10) + 1, 1, 255)
    res["deviation"] = dev
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description="理想経路からのずれで採点する")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()

    conf = tomllib.load(open(args.config, "rb"))
    root, p = args.root, conf["paths"]
    cfg = ScoreConfig(**conf["marker"], **conf["guide"], **conf["score"])
    mm = 25.4 / cfg.dpi
    out_dir = root / p["output"]
    (out_dir / "deviation").mkdir(parents=True, exist_ok=True)

    ref = cv2.imread(str(root / p["reference"]))
    if ref is None:
        print(f"基準画像を読み込めません: {p['reference']}", file=sys.stderr)
        return 1
    pts, printed_red = find_markers(ref, cfg)
    printed_red_d = cv2.dilate(
        printed_red.astype(np.uint8), ellipse(2 * cfg.erase_px + 1)).astype(bool)
    print(f"[基準] マーカー 8 個, 印刷された赤 {int(printed_red.sum()):,} px")

    targets = sorted(
        (root / p["line_dir"]).glob(p["targets"]),
        key=lambda q: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", q.stem)],
    )
    if not targets:
        print(f"対象画像が見つかりません: {p['line_dir']}", file=sys.stderr)
        return 1

    order = None
    rows, n_fail = [], 0
    for path in targets:
        line = cv2.imread(str(path), 0)
        graw = cv2.imread(str(root / p["guide_dir"] / path.name), 0)
        if line is None or graw is None:
            print(f"[skip] 読み込めません: {path.name}", file=sys.stderr)
            n_fail += 1
            continue
        guide = clean_guide(graw > 0, printed_red_d, cfg)
        if order is None:
            order = marker_cycle(pts, guide, cfg, mm)
            print("[辺] " + " → ".join(
                f"({int(pts[i][0])},{int(pts[i][1])})" for i in order) + " → 先頭へ")
        r = score_page(line > 0, guide, pts, order, cfg, mm)
        cv2.imwrite(str(out_dir / "deviation" / path.name), r["deviation"])
        tot = sum(x for x in r["body"] if x is not None)
        miss = sum(x is None for x in r["body"])
        rows.append([path.name, *r["body"], round(tot, 2), miss,
                     *r["all"], round(sum(x for x in r["all"] if x is not None), 2),
                     r["body_px"], r["dropped_px"]])
        print(f"[ok]   {path.name}: 合計 {tot:5.1f} mm"
              + (f"  (測れない辺 {miss} 本)" if miss else "")
              + "  辺ごと " + " ".join(
                  "  - " if x is None else f"{x:5.1f}" for x in r["body"]))

    head = [f"seg{i}" for i in range(1, 9)]
    with open(out_dir / "scores.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["file", *head, "total_mm", "missing_segments",
                     *[h + "_all" for h in head], "total_all_mm",
                     "body_px", "dropped_px"])
        wr.writerows(rows)

    print(f"完了: {len(rows)} 枚成功, {n_fail} 枚失敗 → {out_dir}")
    return 0 if n_fail == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
