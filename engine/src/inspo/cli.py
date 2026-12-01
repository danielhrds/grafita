import argparse
import csv
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .color.dng_matrix import camera_to_xyz
from .compare import compare, samsung_linear, samsung_thumbnail
from .dng.reader import read_dng, read_preview
from .output import orient, save, to_uint8
from .render.params import RenderParams
from .render.reference import render
from .sheet import contact_sheet

DEFAULT_PRESET = Path(__file__).resolve().parents[2] / "presets" / "neutral.toml"


def dataset_root() -> Path:
    env = os.environ.get("INSPO_DATASET")
    return Path(env) if env else Path(__file__).resolve().parents[4] / "dataset"


def _load_params(path: str | None) -> RenderParams:
    if path:
        return RenderParams.from_toml(path)
    return RenderParams.from_toml(DEFAULT_PRESET) if DEFAULT_PRESET.exists() else RenderParams()


def cmd_info(args) -> int:
    for f in args.files:
        img = read_dng(f)
        md = img.metadata
        cam = camera_to_xyz(md)
        print(f"{Path(f).name}")
        print(
            f"  {md.width}x{md.height}  {md.bits_per_sample} bit  compression {md.compression}"
            f"  DNG {'.'.join(map(str, md.dng_version))}  orientation {md.orientation}"
        )
        print(
            f"  ISO {md.iso}  t {md.exposure_time:.4g} s  f/{md.f_number}"
            f"  BaselineExposure {md.baseline_exposure:+.2f} EV"
        )
        print(
            f"  AsShotNeutral {np.round(md.as_shot_neutral, 4)}  ->  {cam.cct:.0f} K,"
            f" Duv {cam.duv * 1000:+.1f}e-3, weight(ill1) {cam.weight:.3f}"
        )
        print(
            f"  raw max {img.raw.max(axis=(0, 1))} / white {md.white_level.astype(int)}"
            f"  ProfileGainTableMap {'yes (ignored)' if md.has_profile_gain_table_map else 'no'}"
            f"  preview {'yes' if md.has_preview else 'no'}"
        )
        ops = {k: [o.name for o in v] for k, v in md.opcodes.items()}
        print(f"  opcodes {ops}")
    return 0


def cmd_render(args) -> int:
    params = _load_params(args.preset)
    t0 = time.perf_counter()
    img = read_dng(args.file)
    t_read = time.perf_counter() - t0
    res = render(img, params, bin_factor=args.bin)
    out = orient(res.image, img.metadata.orientation)
    path = save(out, args.output)
    if params.output_space != "srgb":
        print("note: file is untagged; viewers will assume sRGB", file=sys.stderr)
    timings = {"read": t_read, **res.timings}
    print(f"{path}  {out.shape[1]}x{out.shape[0]}")
    print("  " + "  ".join(f"{k} {v:.2f}s" for k, v in timings.items()))
    print("  " + "  ".join(f"{k} {v:.3g}" for k, v in res.stats.items()))
    return 0


def _rel(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.name


def exposure_matched_metrics(img, params, bin_factor, sam_lin, tol_ev=0.05, max_iter=4) -> dict:
    """Colour distance to Samsung with tone/gamut differences factored out as far as possible:
    rendered in Display P3 (Samsung's space) with exposure adjusted until median luminance
    matches. Reports the exposure offset that was needed."""
    p = replace(params, output_space="display-p3")
    ev = params.exposure_ev
    stats = {}
    for _ in range(max_iter):
        r = render(img, replace(p, exposure_ev=float(np.clip(ev, -6.0, 6.0))), bin_factor)
        stats = compare(r.image, "display-p3", sam_lin)
        if abs(stats["exposure_diff_ev"]) < tol_ev:
            break
        ev -= stats["exposure_diff_ev"]
    stats["exposure_offset_ev"] = ev - params.exposure_ev
    return stats


def cmd_batch(args) -> int:
    params = _load_params(args.preset)
    root = Path(args.input) if args.input else dataset_root()
    files = sorted(root.rglob("*.dng")) if root.is_dir() else [root]
    if not files:
        print(f"no DNG files under {root}", file=sys.stderr)
        return 1
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, cells = [], []
    for f in files:
        name = _rel(f, root)
        t0 = time.perf_counter()
        img = read_dng(f)
        t_read = time.perf_counter() - t0
        md = img.metadata
        bin_factor = max(1, md.width // args.width)
        res = render(img, params, bin_factor=bin_factor)
        ours = orient(res.image, md.orientation)
        save(ours, out_dir / f"{f.stem}.jpg")

        samsung = read_preview(f)
        cmp, matched, sam_thumb = {}, {}, None
        if samsung is not None:
            sam_lin = samsung_linear(samsung, res.image.shape[:2])
            cmp = compare(res.image, params.output_space, sam_lin)
            matched = exposure_matched_metrics(img, params, bin_factor, sam_lin)
            thumb = samsung_thumbnail(samsung, max(1, samsung.shape[1] // args.width))
            sam_thumb = to_uint8(orient(thumb, md.orientation))

        row = {
            "file": name,
            "size": f"{md.width}x{md.height}",
            "iso": md.iso,
            "baseline_ev": md.baseline_exposure,
            "cct": round(res.camera.cct),
            "duv_e3": round(res.camera.duv * 1000, 1),
            "read_s": round(t_read, 2),
            "render_s": round(res.timings["total"], 2),
            **{k: round(v, 3) for k, v in res.stats.items()},
            **{
                k: (json.dumps([round(x, 2) for x in v]) if isinstance(v, tuple) else round(v, 3))
                for k, v in cmp.items()
            },
            **{
                f"matched_{k}": (
                    json.dumps([round(x, 2) for x in v]) if isinstance(v, tuple) else round(v, 3)
                )
                for k, v in matched.items()
            },
        }
        rows.append(row)
        print(
            f"{name}: {row['cct']} K, render {row['render_s']} s, "
            f"dEV {cmp.get('exposure_diff_ev', float('nan')):+.2f}, "
            f"dab {cmp.get('mean_dab', float('nan')):.1f} "
            f"(P3, matched: {matched.get('mean_dab', float('nan')):.1f}), "
            f"clip raw {res.stats['raw_clipped_pct']:.2f}% / out "
            f"{res.stats['display_white_pct']:.2f}%"
        )
        subtitle = (
            f"{md.width}x{md.height}  ISO {md.iso}  {row['cct']} K  "
            f"ΔEV {cmp.get('exposure_diff_ev', 0):+.2f}  "
            f"Δab {matched.get('mean_dab', 0):.1f} (P3, exp. casada)"
        )
        cells.append((f.stem, subtitle, to_uint8(ours), sam_thumb))

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out_dir / "report.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    sheet = contact_sheet(cells, columns=args.columns)
    sheet.save(out_dir / "contact-sheet.jpg", quality=90)
    print(f"wrote {len(rows)} renders, report.csv and contact-sheet.jpg to {out_dir}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="inspo")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("info", help="print DNG metadata and the solved colour model")
    pi.add_argument("files", nargs="+")
    pi.set_defaults(func=cmd_info)

    pr = sub.add_parser("render", help="render one DNG with the reference pipeline")
    pr.add_argument("file")
    pr.add_argument("-o", "--output", required=True, help=".jpg, .png or .tif (16 bit)")
    pr.add_argument("--preset", help="TOML parameter file (default: presets/neutral.toml)")
    pr.add_argument("--bin", type=int, default=1, help="box-average NxN pixels before rendering")
    pr.set_defaults(func=cmd_render)

    pb = sub.add_parser("batch", help="render a folder, compare with Samsung, build contact sheet")
    pb.add_argument("input", nargs="?", help="folder or file (default: $INSPO_DATASET)")
    pb.add_argument("-o", "--output", default="out/batch")
    pb.add_argument("--preset")
    pb.add_argument("--width", type=int, default=1000, help="approximate render width")
    pb.add_argument("--columns", type=int, default=3)
    pb.set_defaults(func=cmd_batch)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
