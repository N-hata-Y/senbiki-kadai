"""位置合わせ済みの記入画像から手書きの線を抽出する。
V（明度）のブラックハット処理で「周囲よりも暗い画素」を抽出し、S（彩度）で緑の背景と赤い基準線を除外して基準画像から作った印刷物のマスクで印刷の線を除外する。

"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class ExtractConfig:
    # ---基準画像のマスク　ーーー
    white_s_max: int
    white_v_min: int
    green_v_min: int
    residual_scale: float
    dilate_min: int
    dilate_max: int
    # ---ブラックハット処理のパラメータ---
    ksize: int
    # 閾値（0なら大津法で自動決定する）
    s_max: int
    hi: int
    lo_ratio: float
    # ーーー後処理　ーーー
    min_area: int
    close_ksize: int
    # ---形状フィルタ---
    shape_enabled: bool
    blob_min_area: int
    blob_max_long: int
    blob_min_aspect: float
    # ---赤い基準線の掃除---
    guide_blob_area: int
    guide_blob_long: int
    guide_blob_ratio: float


# summary.csv
SUMMARY_COLUMNS = [
    "dilate_px",
    "s_threshold",
    "hi",
    "lo",
    "line_px",
    "components",
    "max_component_px",
    "removed_by_shape",
    "unknown_px",
    "guide_px",
    "guide_removed",
]


@dataclass
class ReferenceMasks:
    white: np.ndarray
    green: np.ndarray
    inside: np.ndarray
    printed: np.ndarray
    printed_red: np.ndarray


def split_hsv(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """H (0-179), S (0-255), V (0-255) に分解する。"""
    return cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))


def otsu(values: np.ndarray) -> int:
    """指定した画素集合だけで大津法のしきい値を求める。

    画像全体に掛けると白と緑の二峰に支配されるため、必ず対象を絞って渡す。
    """
    t, _ = cv2.threshold(
        values.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
    )
    return int(round(t))


def ellipse(ksize: int) -> np.ndarray:
    """円形の構造要素。矩形だと斜め方向に 1.4 倍届き、線の向きで結果が変わる。"""
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))


def build_reference_masks(ref: np.ndarray, cfg: ExtractConfig) -> ReferenceMasks:
    """基準画像 (記入前) から5つのマスクを作る。16枚で共通なので1回だけ呼ぶ。"""
    h, s, v = split_hsv(ref)
    white = (s < cfg.white_s_max) & (v > cfg.white_v_min)
    green = (s >= cfg.white_s_max) & (v >= cfg.green_v_min)
    cnts, _ = cv2.findContours(
        green.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not cnts:
        raise RuntimeError("基準画像から緑の領域を検出できません")
    inside = np.zeros(green.shape, np.uint8)
    cv2.drawContours(inside, [max(cnts, key=cv2.contourArea)], -1, 1, -1)
    printed = (~white) & (~green)
    # 記入前の画像で赤い場所は印刷された始点マーカーである。この赤は S=151 / V=238
    # なので green の条件 (S>=40 かつ V>=200) を満たしてしまい、printed には 5.5%
    # しか入らない。基準線を掃除するために別のマスクとして持つ。
    red = extract_guide(h, s) & inside.astype(bool)
    n, lab, st, _ = cv2.connectedComponentsWithStats(red.astype(np.uint8), 8)
    printed_red = np.isin(
        lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 5000]
    )
    return ReferenceMasks(white, green, inside.astype(bool), printed, printed_red)


def dilate_printed(
    printed: np.ndarray, max_px: float, cfg: ExtractConfig
) -> tuple[np.ndarray, int]:
    """印刷物マスクを位置合わせ残差に応じて膨張させる。"""
    r = int(np.clip(round(max_px * cfg.residual_scale), cfg.dilate_min, cfg.dilate_max))
    return cv2.dilate(printed.astype(np.uint8), ellipse(2 * r + 1)).astype(bool), r


def blackhat(v: np.ndarray, ksize: int) -> np.ndarray:
    c = cv2.morphologyEx(v, cv2.MORPH_CLOSE, ellipse(ksize))
    return cv2.subtract(c, v)


def hysteresis(response: np.ndarray, hi: int, lo: int, valid: np.ndarray) -> np.ndarray:
    """2つのしきい値で2値化する。弱い画素は強い画素と繋がっていれば残す。"""
    strong = valid & (response >= hi)
    weak = (valid & (response >= lo)).astype(np.uint8)
    n, lab = cv2.connectedComponents(weak, connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[strong])] = True
    keep[0] = False
    return keep[lab]


def postprocess(mask: np.ndarray, cfg: ExtractConfig) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    keep = stats[:, cv2.CC_STAT_AREA] >= cfg.min_area
    keep[0] = False
    out = keep[lab]
    if cfg.close_ksize > 1:
        out = cv2.morphologyEx(
            out.astype(np.uint8), cv2.MORPH_CLOSE, ellipse(cfg.close_ksize)
        ).astype(bool)
    return out


def shape_filter(mask: np.ndarray, cfg: ExtractConfig) -> tuple[np.ndarray, int]:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    keep = np.ones(n, bool)
    keep[0] = False
    removed = 0
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        long_side, short_side = max(w, h), min(w, h)
        if (
            area >= cfg.blob_min_area
            and long_side < cfg.blob_max_long
            and short_side / long_side > cfg.blob_min_aspect
        ):
            keep[i] = False
            removed += 1
    return keep[lab], removed


def extract_guide(h: np.ndarray, s: np.ndarray) -> np.ndarray:
    return ((h <= 10) | (h >= 170)) & (s >= 80)


def line_ratio(ys: np.ndarray, xs: np.ndarray) -> float:
    """画素の広がりの 短軸/長軸。直線なら 0 に近く、丸い塊なら 1 に近い。

    外接矩形の縦横比は斜めの線でも 1 になってしまうので使えない。
    実測では経路の直線が 0.002〜0.014、赤い丸数字が 0.379〜0.968 で、
    最大の空きは 0.271→0.379 のところにある。
    """
    c = np.stack([xs - xs.mean(), ys - ys.mean()])
    w = np.linalg.eigvalsh(np.cov(c))
    return float(np.sqrt(max(w[0], 0.0) / w[1])) if w[1] > 0 else 1.0


def clean_guide(
    guide: np.ndarray, printed_red_d: np.ndarray, cfg: ExtractConfig
) -> tuple[np.ndarray, int]:
    """赤い基準線から 印刷された始点マーカー と 手書きの赤い丸数字 を除く。

    丸数字は 小さくない / 長辺が短い / 丸い の3条件で判定する。
    """
    out = guide & ~printed_red_d
    n, lab, stats, _ = cv2.connectedComponentsWithStats(out.astype(np.uint8), 8)
    keep = np.ones(n, bool)
    keep[0] = False
    removed = 0
    for i in range(1, n):
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        if (
            stats[i, cv2.CC_STAT_AREA] >= cfg.guide_blob_area
            and max(w, h) < cfg.guide_blob_long
        ):
            ys, xs = np.nonzero(lab == i)
            if line_ratio(ys, xs) > cfg.guide_blob_ratio:
                keep[i] = False
                removed += 1
    return keep[lab], removed


def _shrink(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return (
        cv2.resize(mask.astype(np.uint8) * 255, size, interpolation=cv2.INTER_AREA) > 0
    )


def make_mask_overlay(
    m: ReferenceMasks, printed_d: np.ndarray, scale: float
) -> np.ndarray:
    """白=コース, 緑=背景, 赤=印刷物マスク, 黒=枠外"""
    out = np.zeros((*m.white.shape, 3), np.uint8)
    out[m.green] = (0, 150, 0)
    out[m.white] = (230, 230, 230)
    out[printed_d] = (0, 0, 255)
    out[~m.inside] = (0, 0, 0)
    return cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def make_hyst_overlay(
    response: np.ndarray, hi: int, lo: int, valid: np.ndarray, scale: float
) -> np.ndarray:
    """赤=強い画素, 黄=救済された弱い画素"""
    strong = valid & (response >= hi)
    kept = hysteresis(response, hi, lo, valid)
    size = (int(response.shape[1] * scale), int(response.shape[0] * scale))
    out = np.zeros((size[1], size[0], 3), np.uint8)
    out[_shrink(kept & ~strong, size)] = (0, 255, 255)
    out[_shrink(strong, size)] = (0, 0, 255)
    return out


def make_result_overlay(
    img: np.ndarray, line: np.ndarray, guide: np.ndarray, scale: float
) -> np.ndarray:
    """元画像に 赤=抽出した線, 青=基準線 を重ねる"""
    out = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    size = (out.shape[1], out.shape[0])
    out[_shrink(guide, size)] = (255, 0, 0)
    out[_shrink(line, size)] = (0, 0, 255)
    return out


def process_one(
    img: np.ndarray,
    m: ReferenceMasks,
    max_px: float,
    cfg: ExtractConfig,
) -> dict:
    h, s, v = split_hsv(img)
    printed_d, dilate_px = dilate_printed(m.printed, max_px, cfg)
    s_max = cfg.s_max if cfg.s_max else otsu(s[m.inside])
    achromatic = s < s_max

    printed_red_d = cv2.dilate(
        m.printed_red.astype(np.uint8), ellipse(2 * dilate_px + 1)
    ).astype(bool)
    guide, guide_removed = clean_guide(
        extract_guide(h, s) & m.inside, printed_red_d, cfg
    )
    del h

    response = blackhat(v, cfg.ksize)
    valid = m.inside & achromatic & ~printed_d
    hi = cfg.hi if cfg.hi else otsu(response[valid])
    lo = int(round(hi * cfg.lo_ratio))

    line = postprocess(hysteresis(response, hi, lo, valid), cfg)
    removed = 0
    if cfg.shape_enabled:
        line, removed = shape_filter(line, cfg)

    unknown = m.inside & (printed_d | ~achromatic)

    n, _, stats, _ = cv2.connectedComponentsWithStats(line.astype(np.uint8), 8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    return {
        "response": np.where(valid, response, 0),
        "line": line,
        "unknown": unknown,
        "guide": guide,
        "printed_d": printed_d,
        "valid": valid,
        "v": v,
        "stats": {
            "dilate_px": dilate_px,
            "s_threshold": s_max,
            "hi": hi,
            "lo": lo,
            "line_px": int(line.sum()),
            "components": n - 1,
            "max_component_px": int(areas.max()) if len(areas) else 0,
            "removed_by_shape": removed,
            "unknown_px": int(unknown.sum()),
            "guide_px": int(guide.sum()),
            "guide_removed": guide_removed,
        },
    }


def load_config(path: Path) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def load_residuals(path: Path) -> dict[str, float]:
    """transforms.csv から各ページの最大残差 [px] を読む。"""
    with open(path, newline="") as f:
        return {r["file"]: float(r["max_px"]) for r in csv.DictReader(f)}


def main() -> int:
    parser = argparse.ArgumentParser(description="ブラックハット応答による線抽出")
    parser.add_argument(
        "--config", type=Path, required=True, help="設定ファイル (toml)"
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="設定ファイル内の相対パスの基準ディレクトリ",
    )
    args = parser.parse_args()

    conf = load_config(args.config)
    root = args.root
    p = conf["paths"]
    aligned_dir = root / p["aligned_dir"]
    out_dir = root / p["output_dir"]
    cfg = ExtractConfig(
        **conf["mask"],
        **conf["blackhat"],
        **conf["threshold"],
        **conf["postprocess"],
        **conf["shape_filter"],
        **conf["guide"],
    )
    o = conf["output"]

    sub = {k: out_dir / k for k in ("response", "line", "unknown", "guide", "debug")}
    for d in sub.values():
        d.mkdir(parents=True, exist_ok=True)

    ref_path = root / p["reference"]
    ref = cv2.imread(str(ref_path))
    if ref is None:
        print(f"基準画像を読み込めません: {ref_path}", file=sys.stderr)
        return 1
    masks = build_reference_masks(ref, cfg)
    print(
        f"[基準] {ref_path.name}: 枠内 {masks.inside.mean() * 100:.1f}%, "
        f"印刷物 {int(masks.printed.sum()):,} px, "
        f"印刷された赤 {int(masks.printed_red.sum()):,} px"
    )

    residuals = load_residuals(root / p["transforms"])

    targets = sorted(
        aligned_dir.glob(p["targets"]),
        key=lambda q: [
            int(t) if t.isdigit() else t for t in re.split(r"(\d+)", q.stem)
        ],
    )
    if not targets:
        print(
            f"対象画像が見つかりません: {aligned_dir / p['targets']}", file=sys.stderr
        )
        return 1

    rows, n_fail = [], 0
    for path in targets:
        img = cv2.imread(str(path))
        if img is None:
            print(f"[skip] 読み込めません: {path.name}", file=sys.stderr)
            n_fail += 1
            continue
        max_px = residuals.get(path.name, cfg.dilate_max / cfg.residual_scale)
        r = process_one(img, masks, max_px, cfg)
        st = r["stats"]

        cv2.imwrite(str(sub["response"] / path.name), r["response"])
        cv2.imwrite(str(sub["line"] / path.name), r["line"].astype(np.uint8) * 255)
        cv2.imwrite(
            str(sub["unknown"] / path.name), r["unknown"].astype(np.uint8) * 255
        )
        cv2.imwrite(str(sub["guide"] / path.name), r["guide"].astype(np.uint8) * 255)
        if o["save_debug"]:
            sc = o["debug_scale"]
            dbg = {
                "01_V": cv2.resize(
                    r["v"], None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA
                ),
                "02_masks": make_mask_overlay(masks, r["printed_d"], sc),
                "03_response": cv2.resize(
                    r["response"], None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA
                ),
                "04_hysteresis": make_hyst_overlay(
                    r["response"], st["hi"], st["lo"], r["valid"], sc
                ),
                "05_result": make_result_overlay(img, r["line"], r["guide"], sc),
            }
            for k, im in dbg.items():
                cv2.imwrite(str(sub["debug"] / f"{path.stem}_{k}.png"), im)

        print(
            f"[ok]   {path.name}: S<{st['s_threshold']} 応答>={st['hi']}/{st['lo']} "
            f"膨張{st['dilate_px']}px → 線 {st['line_px']:,} px, 成分 {st['components']:,} 個"
        )
        rows.append([path.name, f"{max_px:.3f}", *(st[c] for c in SUMMARY_COLUMNS)])

    with open(out_dir / "summary.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["file", "max_px", *SUMMARY_COLUMNS])
        wr.writerows(rows)

    print(f"完了: {len(rows)} 枚成功, {n_fail} 枚失敗 → {out_dir}")
    return 0 if n_fail == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
