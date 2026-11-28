#!/usr/bin/env python3
"""Teammate-friendly 1-command launcher for the 5-piece BSOD -> AI Code exhibition sequence.

Examples:
  python3 render.py photo.jpg --piece 4
  python3 render.py photo.jpg --piece 3 --preset structure --fps 6 12 --gif
  python3 render.py photo.jpg --piece 5 --fast --warp-style pixel-stretch
"""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2

from src.sequence_render import render_full_sequence


EXHIBITION_PIECES: dict[int, dict[str, str]] = {
    1: {
        "ai_code_preset": "genesis",
        "finale_layout": "stream-tear",
        "label": "Piece 1 — Genesis (1943-1957 McCulloch-Pitts & Perceptron) [stream-tear]",
    },
    2: {
        "ai_code_preset": "backprop",
        "finale_layout": "edge-cascade",
        "label": "Piece 2 — Backprop (1986 Rumelhart-Hinton-Williams) [edge-cascade]",
    },
    3: {
        "ai_code_preset": "cnn_resnet",
        "finale_layout": "block-patch",
        "label": "Piece 3 — CNN & ResNet (1998-2015 LeNet-5 & He et al.) [block-patch]",
    },
    4: {
        "ai_code_preset": "transformer",
        "finale_layout": "diagonal-matrix",
        "label": "Piece 4 — Transformer (2017 Attention Is All You Need) [diagonal-matrix]",
    },
    5: {
        "ai_code_preset": "diffusion",
        "finale_layout": "radial-dissolve",
        "label": "Piece 5 — Diffusion DDPM (2020 Ho-Jain-Abbeel) [radial-dissolve]",
    },
}


def resolve_piece_config(piece: int, layout_override: str = "auto") -> tuple[str, str, str]:
    """Return (ai_code_preset, finale_layout, human_label) for exhibition piece 1..5."""
    if piece not in EXHIBITION_PIECES:
        raise ValueError(f"--piece must be 1..5 (got {piece})")
    cfg = EXHIBITION_PIECES[piece]
    lay = cfg["finale_layout"] if layout_override == "auto" else layout_override
    return cfg["ai_code_preset"], lay, cfg["label"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="One-command renderer for BSOD -> Pixel-ASCII -> AI Code Finale MP4/GIF/PNG sequences",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(f"  --piece {k}: {v['label']}" for k, v in EXHIBITION_PIECES.items()),
    )
    parser.add_argument("input", help="Input image path (.jpg / .png)")
    parser.add_argument(
        "--piece",
        type=int,
        choices=[1, 2, 3, 4, 5],
        default=4,
        help="Exhibition piece variation 1..5 (default: 4 = Transformer diagonal-matrix)",
    )
    parser.add_argument(
        "--preset",
        choices=["shadow", "structure", "wireframe"],
        default="shadow",
        help="Image tone extraction preset (shadow=bright sky/wires, structure=forest/dark subjects)",
    )
    parser.add_argument(
        "--warp-style",
        choices=["auto", "combo", "wave-shear", "pixel-stretch", "vortex-buckle", "slit-shatter"],
        default="auto",
        help="Override distortion spike style (default: auto mixes all styles across jolts)",
    )
    parser.add_argument(
        "--layout",
        choices=["auto", "stream-tear", "edge-cascade", "block-patch", "diagonal-matrix", "radial-dissolve"],
        default="auto",
        help="Optional override for finale spatial layout (default: auto per piece)",
    )
    parser.add_argument(
        "--code-color",
        choices=["mono", "syntax"],
        default="mono",
        help="Finale code text color (mono=1-bit white+chroma, syntax=subtle per-era tint)",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=96,
        help="Total frames to render (default: 96)",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Quick 32-frame preview mode (~3x faster)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        nargs="+",
        default=[6, 12],
        help="Playback FPS values to export (default: 6 12 -> 16s & 8s for 96 frames)",
    )
    parser.add_argument(
        "--no-gif",
        action="store_true",
        help="Skip GIF generation (export MP4 + PNG only)",
    )
    parser.add_argument(
        "--no-pngs",
        action="store_true",
        help="Skip saving individual lossless PNG frames",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base deterministic RNG seed")
    parser.add_argument(
        "--output",
        default=None,
        help="Output folder (default: outputs/<image_stem>_piece<N>_<frames>f)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    in_path = Path(args.input)
    bgr = cv2.imread(str(in_path))
    if bgr is None:
        raise FileNotFoundError(f"Could not read input image: {in_path}")

    ai_preset, layout, label = resolve_piece_config(args.piece, layout_override=args.layout)
    num_frames = 32 if args.fast else max(8, int(args.frames))
    ascii_cell = 7 if bgr.shape[0] < 500 else 9
    out_dir = Path(args.output) if args.output else Path("outputs") / f"{in_path.stem}_piece{args.piece}_{num_frames}f"
    seq_name = f"{in_path.stem}_piece{args.piece}_{ai_preset}"

    print(f"Rendering {label}")
    print(f"  Input:  {in_path} ({bgr.shape[1]}x{bgr.shape[0]})")
    print(f"  Frames: {num_frames} | Preset: {args.preset} | Warp: {args.warp_style} | FPS: {args.fps}")
    print(f"  Output: {out_dir}")

    manifest = render_full_sequence(
        bgr=bgr,
        output_dir=out_dir,
        name=seq_name,
        num_frames=num_frames,
        preset=args.preset,
        ai_code_preset=ai_preset,
        finale_layout=layout,
        warp_style_override=args.warp_style,
        code_color=args.code_color,
        ascii_cell=ascii_cell,
        void_fill=0.75,
        base_seed=args.seed,
        fps_list=tuple(int(f) for f in args.fps),
        export_gif=not args.no_gif,
        export_pngs=not args.no_pngs,
        verbose=True,
    )

    print("\nDone!")
    for m in manifest["mp4_files"]:  # type: ignore[union-attr]
        print(f"  MP4 ({m['fps']}fps, {m['duration_sec']}s): {m['path']}")
    for g in manifest["gif_files"]:  # type: ignore[union-attr]
        print(f"  GIF ({g['fps']}fps, {g['duration_sec']}s): {g['path']}")
    print(f"  Contact sheet: {manifest['contact_sheet']}")
    if manifest["frames_dir"]:
        print(f"  Lossless PNGs: {manifest['frames_dir']}")


if __name__ == "__main__":
    main()
