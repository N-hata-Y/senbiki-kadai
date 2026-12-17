"""赤い基準線の画素ごとに、そこを最寄りとされた手書き線までの距離を
全ページ分足し上げ、用紙と同じ座標でヒートマップにする。"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from score_line import (ScoreConfig, clean_guide, ellipse, find_markers,  # noqa: E402
                        select_body)

SEQ = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced",
       "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
INK, INK2 = "#191919", "#666666"


def use_japanese_font() -> None:
    names = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
    for f in ("Hiragino Sans", "Hiragino Kaku Gothic Pro", "Yu Gothic",
              "Noto Sans CJK JP", "IPAexGothic"):
        if f in names:
            plt.rcParams["font.family"] = f
            return
    print("日本語フォントが見つかりません。", file=sys.stderr)


def accumulate(line, guide, acc, cnt, cfg: ScoreConfig, mm: float, scale: float):
    dist, labels = cv2.distanceTransformWithLabels(
        (~guide).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    dist = dist * mm
    gy, gx = np.nonzero(guide)
    lut_y = np.zeros(labels.max() + 1, np.int32)
    lut_x = np.zeros_like(lut_y)
    gl = labels[gy, gx]
    lut_y[gl], lut_x[gl] = gy, gx

    body, _ = select_body(line, dist, cfg)
    ys, xs = np.nonzero(body)
    if not len(ys):
        return 0, 0.0
    lb = labels[ys, xs]
    ty = np.clip((lut_y[lb] * scale).astype(np.int32), 0, acc.shape[0] - 1)
    tx = np.clip((lut_x[lb] * scale).astype(np.int32), 0, acc.shape[1] - 1)
    d = dist[ys, xs]
    np.add.at(acc, (ty, tx), d)
    np.add.at(cnt, (ty, tx), 1.0)
    return len(ys), float(d.sum())


def draw(ref, acc, cnt, thicken: int, out: Path) -> None:
    cmap = LinearSegmentedColormap.from_list("blue", SEQ)
    bg = cv2.resize(ref, (acc.shape[1], acc.shape[0]), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    g = 1.0 - (1.0 - g) * 0.30
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thicken, thicken))

    def layer(val, vmax):
        vis = cv2.dilate(val.astype(np.float32), k)
        rgb = cmap(np.clip(vis / vmax, 0, 1))[:, :, :3]
        a = (vis > 0).astype(np.float32)[:, :, None]
        return np.dstack([g, g, g]) * (1 - a) + rgb * a

    mean = np.divide(acc, cnt, out=np.zeros_like(acc), where=cnt > 0)
    panels = [
        (acc, float(np.percentile(acc[acc > 0], 99)),
         "赤線の画素ごとに、そこを最寄りとされた距離を足したもの"),
        (mean, float(np.percentile(mean[cnt > 0], 99)),
         "同じ値を参照回数で割ったもの。線の太さや本数の影響を除いた「ずれの大きさ」"),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(10.4, 14.4), dpi=170)
    for ax, (val, vmax, sub) in zip(axes, panels):
        ax.imshow(layer(val, vmax))
        ax.set_axis_off()
        ax.set_title(sub, color=INK, loc="left", pad=10, fontsize=12)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, vmax))
        cb = fig.colorbar(sm, ax=ax, fraction=0.030, pad=0.012)
        cb.outline.set_visible(False)
        cb.ax.tick_params(colors=INK2, length=0)
        cb.ax.set_title("mm", color=INK2, fontsize=9, pad=8)
        ax.text(0.0, -0.015,
                f"色の上限 {vmax:.1f} は99パーセンタイル (最大 {val.max():.1f})。",
                transform=ax.transAxes, ha="left", va="top",
                color=INK2, fontsize=9.5)
    fig.suptitle("赤い基準線に集めた手書き線のずれ", color=INK, x=0.06,
                 ha="left", fontsize=14, y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(out, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="ずれを用紙の上に集計して描く")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()

    conf = tomllib.load(open(args.config, "rb"))
    root, p, m = args.root, conf["paths"], conf["map"]
    cfg = ScoreConfig(**conf["marker"], **conf["guide"], **conf["score"])
    mm, scale = 25.4 / cfg.dpi, float(m["scale"])
    out_dir = root / p["output"]
    out_dir.mkdir(parents=True, exist_ok=True)

    ref = cv2.imread(str(root / p["reference"]))
    if ref is None:
        print(f"基準画像を読み込めません: {p['reference']}", file=sys.stderr)
        return 1
    _, printed_red = find_markers(ref, cfg)
    printed_red_d = cv2.dilate(
        printed_red.astype(np.uint8), ellipse(2 * cfg.erase_px + 1)).astype(bool)

    h, w = ref.shape[:2]
    shape = (int(round(h * scale)), int(round(w * scale)))
    acc = np.zeros(shape, np.float64)
    cnt = np.zeros(shape, np.float64)

    targets = sorted(
        (root / p["line_dir"]).glob(p["targets"]),
        key=lambda q: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", q.stem)],
    )
    n_ok = 0
    for path in targets:
        line = cv2.imread(str(path), 0)
        graw = cv2.imread(str(root / p["guide_dir"] / path.name), 0)
        if line is None or graw is None:
            print(f"[skip] 読み込めません: {path.name}", file=sys.stderr)
            continue
        guide = clean_guide(graw > 0, printed_red_d, cfg)
        npx, total = accumulate(line > 0, guide, acc, cnt, cfg, mm, scale)
        n_ok += 1
        print(f"[ok]   {path.name}: 黒画素 {npx:,} → 距離の合計 {total:,.0f} mm")
    if not n_ok:
        print("集計できる画像がありません", file=sys.stderr)
        return 1

    np.save(out_dir / "map_sum.npy", acc)
    np.save(out_dir / "map_mean.npy",
            np.divide(acc, cnt, out=np.zeros_like(acc), where=cnt > 0))
    use_japanese_font()
    draw(ref, acc, cnt, int(m["thicken"]), out_dir / "fig_map.png")
    print(f"完了: {n_ok} 枚を集計 → {out_dir}/fig_map.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
