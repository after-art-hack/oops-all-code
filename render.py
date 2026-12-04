#!/usr/bin/env python3
"""Teammate-friendly 1-command launcher for BSOD 1-Bit VFX & AI Code sequences (v12).

Examples:
  # v12 Video 2.0s overlap @ 24fps (Candidate A: 3-layer flying code particles, Datamosh ON)
  python3 render.py footage.mp4 --ending particle --finale stream-tear --datamosh

  # v12 Video 2.0s overlap @ 24fps (Candidate B: live cursor newline push + blue-void spikes)
  python3 render.py footage.mp4 --ending cursor-push --finale radial-dissolve --datamosh

  # A/B comparison without Optical-Flow Datamoshing (clean B/D geometric warp)
  python3 render.py footage.mp4 --ending particle --no-datamosh

  # Still photo works seamlessly with v12 too!
  python3 render.py photo.jpg --preset shadow --ending particle --finale stream-tear
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from src.scene_anchors import PROGRESSION_ORDERS
from src.sequence_render import render_full_sequence
from src.video_pipeline import (
    VIDEO_EXTENSIONS,
    V12_ENDINGS,
    V12_FINALE_LAYOUTS,
    V13_BREATH_MODES,
    render_video_vfx_sequence,
)


EXHIBITION_PIECES: dict[int, dict[str, str]] = {
    1: {
        "ai_code_preset": "genesis",
        "finale_layout": "stream-tear",
        "label": "Finale #1 — Genesis (1943-1957 McCulloch-Pitts & Perceptron) [stream-tear]",
    },
    2: {
        "ai_code_preset": "backprop",
        "finale_layout": "edge-cascade",
        "label": "Legacy Piece 2 — Backprop (archived on archive/v11-all-variations)",
    },
    3: {
        "ai_code_preset": "cnn_resnet",
        "finale_layout": "block-patch",
        "label": "Legacy Piece 3 — CNN & ResNet (archived on archive/v11-all-variations)",
    },
    4: {
        "ai_code_preset": "transformer",
        "finale_layout": "diagonal-matrix",
        "label": "Legacy Piece 4 — Transformer (archived on archive/v11-all-variations)",
    },
    5: {
        "ai_code_preset": "diffusion",
        "finale_layout": "radial-dissolve",
        "label": "Finale #5 — Diffusion DDPM (2020 Ho-Jain-Abbeel) [radial-dissolve]",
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
        description="One-command v12 renderer for 24fps 2.0s Video Overlap -> BSOD Datamosh -> AI Code Finale",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input", help="Input video (.mp4/.mov/.avi/.mkv) or image (.jpg/.png)")
    parser.add_argument(
        "--ending",
        choices=list(V12_ENDINGS),
        default="particle",
        help="Final climax candidate: 'particle' (A: flying code -> blue) or 'cursor-push' (B: live cursor Enter push + blue spikes)",
    )
    parser.add_argument(
        "--finale",
        choices=list(V12_FINALE_LAYOUTS),
        default="stream-tear",
        help="Approved v12 finale layout: 'stream-tear' (#1) or 'radial-dissolve' (#5)",
    )
    parser.add_argument(
        "--ai-era",
        choices=["genesis", "backprop", "cnn_resnet", "transformer", "diffusion", "lineage"],
        default=None,
        help="AI code corpus era (default: genesis for #1 stream-tear, diffusion for #5 radial-dissolve)",
    )
    parser.add_argument(
        "--datamosh",
        dest="use_datamosh",
        action="store_true",
        default=True,
        help="Enable Farneback optical-flow P-frame datamoshing on B/D shock spikes (default: ON)",
    )
    parser.add_argument(
        "--no-datamosh",
        dest="use_datamosh",
        action="store_false",
        help="Disable optical-flow datamoshing (use clean B/D geometric warp for A/B comparison)",
    )
    parser.add_argument(
        "--overlap",
        type=float,
        default=2.0,
        help="Seconds before video end to begin live code-ification overlap (default: 2.0s)",
    )
    parser.add_argument(
        "--preset",
        choices=["shadow", "structure", "wireframe"],
        default="structure",
        help="Tone extraction preset (structure=warm indoor/house/forest/people, shadow=bright sky/wires)",
    )
    parser.add_argument(
        "--progression-order",
        choices=list(PROGRESSION_ORDERS),
        default="arch-first",
        help="Semantic invasion order: 'arch-first' (순서 1: doorway/windows/frames first -> boy/cat last) or 'subject-first' (순서 2)",
    )
    parser.add_argument(
        "--pre-finale-breath",
        choices=list(V13_BREATH_MODES),
        default="calm",
        help="Transition breath right after full AI code takeover: 'calm' (0.6s stillness) or 'spike' (final B/D tremor)",
    )
    parser.add_argument(
        "--duration-scale",
        type=float,
        default=1.0,
        help="Pacing multiplier for Act 2-4 duration (default: 1.0 -> ~11s @ 24fps)",
    )
    parser.add_argument(
        "--preview-pre-sec",
        type=float,
        default=None,
        help="Limit pre-overlap clean video tail to N seconds for faster review exports (default: full video)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        nargs="+",
        default=[0],
        help="Target FPS (default: 0 = auto-match source video FPS, e.g. 24fps)",
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=1440,
        help="Resize input width to at most this many pixels (default: 1440 for 3:1 ultra-wide; 0 = native resolution)",
    )
    parser.add_argument(
        "--save-frames",
        action="store_true",
        help="Also export individual lossless PNG frames under frames/",
    )
    parser.add_argument(
        "--legacy-v11",
        action="store_true",
        help="Use legacy v11 96-frame still-image sequence renderer",
    )
    parser.add_argument("--piece", type=int, choices=[1, 2, 3, 4, 5], default=1, help="Piece ID (for --legacy-v11 or shortcut)")
    parser.add_argument("--layout", default="auto", help="Optional layout override (legacy v11)")
    parser.add_argument("--warp-style", default="auto", help="Warp override (legacy v11)")
    parser.add_argument("--code-color", choices=["mono", "syntax"], default="mono")
    parser.add_argument("--frames", type=int, default=96)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--no-pngs", action="store_true")
    parser.add_argument("--seed", type=int, default=42, help="Base deterministic RNG seed")
    parser.add_argument("--output", default=None, help="Output folder path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"Input file not found: {in_path}")

    if args.legacy_v11 and in_path.suffix.lower() not in VIDEO_EXTENSIONS:
        bgr = cv2.imread(str(in_path))
        if bgr is None:
            raise FileNotFoundError(f"Could not read input image: {in_path}")
        ai_preset, layout, label = resolve_piece_config(args.piece, layout_override=args.layout)
        num_frames = 32 if args.fast else max(8, int(args.frames))
        ascii_cell = 7 if bgr.shape[0] < 500 else 9
        out_dir = Path(args.output) if args.output else Path("outputs") / f"{in_path.stem}_v11_piece{args.piece}_{num_frames}f"
        seq_name = f"{in_path.stem}_piece{args.piece}_{ai_preset}"
        print(f"Rendering Legacy v11: {label}")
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
            fps_list=tuple(args.fps),
            export_gif=not args.no_gif,
            save_png_frames=not args.no_pngs,
            seed=args.seed,
        )
        print(f"Done! Output: {out_dir} | Contact sheet: {manifest.get('contact_sheet')}")
        return

    # v13 Default Workflow (Single-Take Continuous 24fps + 4-Layer Ash Peel / 0-Particle Cursor Push)
    ai_era = args.ai_era or ("diffusion" if args.finale == "radial-dissolve" else "genesis")
    dm_tag = "dmON" if args.use_datamosh else "dmOFF"
    target_fps = int(args.fps[0]) if args.fps else 0
    max_w = None if args.max_width <= 0 else int(args.max_width)
    out_dir = (
        Path(args.output)
        if args.output
        else Path("outputs") / f"{in_path.stem}_v13_{args.ending}_{args.pre_finale_breath}_{args.finale}_{dm_tag}"
    )

    print(f"Rendering v13 Single-Take VFX Sequence -> {out_dir}")
    print(
        f"  Input: {in_path} | FPS: {'auto' if target_fps == 0 else target_fps} | Overlap: {args.overlap:.1f}s | "
        f"Preset: {args.preset} | Finale: {args.finale} ({ai_era}) | Ending: {args.ending} | "
        f"Breath: {args.pre_finale_breath} | Datamosh: {'ON' if args.use_datamosh else 'OFF'}"
    )
    res = render_video_vfx_sequence(
        input_path=in_path,
        out_dir=out_dir,
        preset=args.preset,
        overlap_sec=args.overlap,
        fps=target_fps,
        finale_layout=args.finale,
        ending=args.ending,
        ai_era=ai_era,
        use_datamosh=args.use_datamosh,
        progression_order=args.progression_order,
        pre_finale_breath=args.pre_finale_breath,
        duration_scale=args.duration_scale,
        preview_pre_sec=args.preview_pre_sec,
        max_width=max_w,
        seed=args.seed,
        save_frames=args.save_frames,
    )
    print("\nDone! Outputs:")
    print(f"  Full Stitched MP4: {res.full_mp4_path}")
    print(f"  VFX Tail MP4:      {res.vfx_tail_mp4_path}")
    print(f"  Preview GIF:       {res.preview_gif_path}")
    print(f"  Contact Sheet 24:  {res.contact_sheet_path}")
    print(f"  Timeline JSON:     {res.timeline_json_path}")
    print(f"  Final Pure #0132D5: {res.final_pure_blue}")


if __name__ == "__main__":
    main()
