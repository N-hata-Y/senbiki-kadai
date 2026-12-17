"""採点結果 (scores.csv) を図にする。

出力:
    fig_box.png   8辺の最大のずれの合計の分布 (線の本体のみ / 全画素)
    fig_heat.png  ページ x 辺 の最大のずれ と 辺ごとの集計
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# 連続量なので単一色相の明->暗。虹色は大小の順序が読めないので使わない。
SEQ = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced",
       "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]

INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
BLUE, ORANGE, FILL = "#257de0", "#f47230", "#f2f6fd"
NSEG = 8


def use_japanese_font() -> None:
    names = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
    for f in ("Hiragino Sans", "Hiragino Kaku Gothic Pro", "Yu Gothic",
              "Noto Sans CJK JP", "IPAexGothic"):
        if f in names:
            plt.rcParams["font.family"] = f
            return
    print("日本語フォントが見つかりません。ラベルが豆腐になります。", file=sys.stderr)


def load(path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """scores.csv を ページ名, 本体のみの行列, 全画素の行列 に分ける。

    測れない辺は空欄なので nan にする。合計には nan を無視して足す。
    """
    rows = list(csv.DictReader(open(path)))
    if not rows:
        raise RuntimeError(f"中身がありません: {path}")

    def mat(suffix: str) -> np.ndarray:
        return np.array([[float(r[f"seg{k}{suffix}"]) if r[f"seg{k}{suffix}"] else np.nan
                          for k in range(1, NSEG + 1)] for r in rows])

    return [r["file"].replace(".png", "") for r in rows], mat(""), mat("_all")


def tidy(ax) -> None:
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)


def plot_box(body: np.ndarray, allpx: np.ndarray, out: Path) -> None:
    """8辺の合計の分布。n が 16 と少ないので箱に実測点を重ねる。"""
    data = [np.nansum(body, 1), np.nansum(allpx, 1)]
    fig, ax = plt.subplots(figsize=(5.8, 4.6), dpi=200)
    ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
               medianprops=dict(color=INK, lw=2),
               boxprops=dict(facecolor=FILL, edgecolor=INK2, lw=1.2),
               whiskerprops=dict(color=INK2, lw=1.2),
               capprops=dict(color=INK2, lw=1.2))
    rng = np.random.default_rng(0)
    for i, (d, c) in enumerate(zip(data, [BLUE, ORANGE]), start=1):
        ax.scatter(i + rng.uniform(-0.10, 0.10, len(d)), d, s=26, color=c,
                   edgecolor="white", linewidth=1.2, zorder=3)
        ax.annotate(f"中央値\n{np.median(d):.1f}", (i - 0.28, np.median(d)),
                    xytext=(-4, 0), textcoords="offset points",
                    color=INK, fontsize=9.5, ha="right", va="center")
    n = len(data[0])
    ax.set_xticks([1, 2])
    ax.set_xticklabels([f"線の本体のみ\n(n={n})", f"全画素\n(n={n})"])
    ax.set_ylabel(f"{NSEG}辺の最大のずれの合計 [mm]", color=INK)
    ax.set_xlim(0.30, 2.55)
    ax.set_ylim(0, float(np.max(data[1])) * 1.14)
    ax.set_title("採点値の分布", color=INK, loc="left", pad=12)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    tidy(ax)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def plot_heat(pages: list[str], body: np.ndarray, out: Path, vmax: float) -> None:
    """ページ x 辺 の最大のずれ。下段は辺ごとの集計。

    測れない辺があるので n を必ず出す。n が揃わない列は合計を比べられない。
    """
    cmap = LinearSegmentedColormap.from_list("blue", SEQ)
    cmap.set_bad("#f0f0f0")
    fig = plt.figure(figsize=(7.4, 6.6), dpi=200)
    gs = fig.add_gridspec(2, 1, height_ratios=[len(pages), 3.2], hspace=0.09)
    ax, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    im = ax.imshow(np.ma.masked_invalid(body), cmap=cmap, vmin=0, vmax=vmax,
                   aspect="auto")
    for i in range(body.shape[0]):
        for j in range(body.shape[1]):
            val = body[i, j]
            if np.isnan(val):
                ax.text(j, i, "\u2013", ha="center", va="center",
                        color="#9c9c9c", fontsize=9)
            else:
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=8.5,
                        color="white" if val > vmax * 0.55 else INK)
    ax.set_xticks(range(NSEG))
    ax.set_yticks(range(len(pages)))
    ax.set_yticklabels(pages, fontsize=9)
    ax.set_xticks(np.arange(-.5, NSEG, 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(pages), 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.6)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(colors=INK2, length=0, labelbottom=False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("辺ごとの最大のずれ [mm]  (\u2013 は線の本体が無く測定できない辺)",
                 color=INK, loc="left", pad=12, fontsize=11)
    cb = fig.colorbar(im, ax=ax, pad=0.015, fraction=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK2, length=0)
    cb.ax.set_title("mm", color=INK2, fontsize=9, pad=8)

    total, cnt = np.nansum(body, 0), np.sum(~np.isnan(body), 0)
    ax2.bar(range(NSEG), total, width=0.72, color=BLUE)
    for j, (s, c) in enumerate(zip(total, cnt)):
        ax2.text(j, s, f"{s:.1f}", ha="center", va="bottom", fontsize=8.5, color=INK)
        ax2.text(j, total.max() * 0.04, f"n={c}", ha="center", va="bottom",
                 fontsize=8, color="white")
    ax2.set_xticks(range(NSEG))
    ax2.set_xticklabels([f"\u8fba{k}" for k in range(1, NSEG + 1)])
    ax2.set_ylabel(f"{len(pages)}\u679a\u306e\u5408\u8a08\n[mm]", color=INK, fontsize=9)
    ax2.set_ylim(0, float(total.max()) * 1.25)
    ax2.yaxis.grid(True, color=GRID, lw=0.8)
    tidy(ax2)
    fig.savefig(out, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="採点結果を図にする")
    parser.add_argument("--scores", type=Path, default=Path("output/score/scores.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("output/score"))
    parser.add_argument("--vmax", type=float, default=8.0,
                        help="ヒートマップの色の上限 [mm]")
    args = parser.parse_args()

    use_japanese_font()
    try:
        pages, body, allpx = load(args.scores)
    except (OSError, RuntimeError, KeyError) as e:
        print(f"採点結果を読めません: {e}", file=sys.stderr)
        return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_box(body, allpx, args.out_dir / "fig_box.png")
    plot_heat(pages, body, args.out_dir / "fig_heat.png", args.vmax)
    print(f"合計 本体  : 中央値 {np.median(np.nansum(body, 1)):.1f} mm")
    print(f"合計 全画素: 中央値 {np.median(np.nansum(allpx, 1)):.1f} mm")
    print(f"完了 → {args.out_dir}/fig_box.png, {args.out_dir}/fig_heat.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
