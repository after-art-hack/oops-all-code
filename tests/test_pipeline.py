"""Automated verification tests for the 1-bit BSOD & Edge-Glitch pipeline."""

from __future__ import annotations

import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from run_bsod_vfx import (
    build_ascii_compare_grid,
    build_bridge_compare_grid,
    build_code_sequence_grid,
    build_compare_grid,
    build_exhibition_5_grid,
    build_finale_compare_grid,
    build_glitch_compare_grid,
    build_master_storyboard_grid,
    build_pixel_ascii_sequence_grid,
    build_warp_sequence_grid,
    build_warp_styles_grid,
    process_image,
)
from src.ai_code_corpus import (
    EXHIBITION_5_PRESETS,
    PRESETS as AI_CODE_PRESETS,
    build_raw_code_stream,
    load_ai_code,
)
from src.pixel_warp import WARP_STYLES
from src.sequence_render import build_seizure_timeline, render_full_sequence
from src.vscode_finale import FINALE_LAYOUTS


class TestBsodPipeline(unittest.TestCase):
    def setUp(self) -> None:
        # Synthetic test scene: bright blue sky top, dark textured foliage bottom, thin dark wire
        h, w = 160, 240
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:95, :] = (225, 165, 110)
        rng = np.random.default_rng(7)
        foliage = rng.integers(15, 70, size=(h - 95, w, 3), dtype=np.uint8)
        img[95:, :] = foliage
        for x in range(w):
            y = int(20 + 0.25 * x)
            if 0 <= y < h:
                img[y, x] = (30, 30, 30)
        self.sample = img

    def test_all_dither_and_text_modes(self) -> None:
        dithers = ["atkinson", "floyd", "bayer4", "bayer8", "threshold"]
        text_modes = ["none", "bg-only", "screen", "xor"]
        for d in dithers:
            for tm in text_modes:
                out = process_image(self.sample, preset="structure", dither=d, text_mode=tm, seed=12)
                self.assertEqual(out.shape, self.sample.shape)
                self.assertEqual(out.dtype, np.uint8)

    def test_all_presets_and_pixel_scale(self) -> None:
        for preset in ("structure", "shadow", "wireframe"):
            for scale in (1, 2):
                out = process_image(self.sample, preset=preset, pixel_scale=scale, seed=99)
                self.assertEqual(out.shape, self.sample.shape)
                self.assertEqual(out.dtype, np.uint8)

    def test_edge_glitch_mutates_output_and_is_deterministic(self) -> None:
        clean = process_image(self.sample, preset="shadow", text_mode="none", edge_glitch=0.0, seed=42)
        g1 = process_image(self.sample, preset="shadow", text_mode="none", edge_glitch=0.8, seed=42)
        g2 = process_image(self.sample, preset="shadow", text_mode="none", edge_glitch=0.8, seed=42)
        self.assertFalse(np.array_equal(clean, g1))
        self.assertTrue(np.array_equal(g1, g2))

    def test_color_glitch_and_edge_chroma_modes(self) -> None:
        cg1 = process_image(self.sample, mode="color-glitch", preset="shadow", edge_glitch=0.8, seed=77)
        cg2 = process_image(self.sample, mode="color-glitch", preset="shadow", edge_glitch=0.8, seed=77)
        self.assertEqual(cg1.shape, self.sample.shape)
        self.assertEqual(cg1.dtype, np.uint8)
        self.assertFalse(np.array_equal(self.sample, cg1))
        self.assertTrue(np.array_equal(cg1, cg2))

        chroma_bsod = process_image(
            self.sample, mode="bsod", preset="shadow", edge_glitch=0.8, edge_chroma=0.8, seed=77
        )
        self.assertEqual(chroma_bsod.shape, self.sample.shape)
        self.assertEqual(chroma_bsod.dtype, np.uint8)

    def test_ascii_edge_and_bsod_ascii_modes(self) -> None:
        for mode in ("ascii-edge", "bsod-ascii"):
            for charset in ("directional", "density", "glitch"):
                out, rows = process_image(
                    self.sample,
                    mode=mode,
                    preset="shadow",
                    edge_glitch=0.8,
                    edge_chroma=0.85,
                    ascii_cell=8,
                    ascii_charset=charset,
                    seed=42,
                    return_ascii_text=True,
                )
                self.assertEqual(out.shape, self.sample.shape)
                self.assertEqual(out.dtype, np.uint8)
                self.assertGreater(len(rows), 5)
                self.assertTrue(any(line.strip() for line in rows))

        # Determinism check
        a1 = process_image(self.sample, mode="ascii-edge", preset="shadow", edge_chroma=0.85, seed=55)
        a2 = process_image(self.sample, mode="ascii-edge", preset="shadow", edge_chroma=0.85, seed=55)
        self.assertTrue(np.array_equal(a1, a2))

    def test_code_ascii_progression_and_sequence(self) -> None:
        outs = []
        for lvl in (0.35, 0.75, 1.0):
            out, rows = process_image(
                self.sample,
                mode="code-ascii",
                preset="shadow",
                code_level=lvl,
                edge_glitch=0.85,
                edge_chroma=0.85,
                ascii_cell=9,
                seed=42,
                return_ascii_text=True,
            )
            self.assertEqual(out.shape, self.sample.shape)
            self.assertEqual(out.dtype, np.uint8)
            joined = "".join(rows)
            # Ensure rich alphanumeric variety (letters + digits) is actually emitted
            self.assertTrue(any(c.isalpha() for c in joined))
            self.assertTrue(any(c.isdigit() for c in joined))
            outs.append(out)

        self.assertFalse(np.array_equal(outs[0], outs[2]))
        seq_grid = build_code_sequence_grid(self.sample, preset="shadow", seed=42)
        self.assertEqual(seq_grid.shape[1], self.sample.shape[1] * 2)
        self.assertGreater(seq_grid.shape[0], self.sample.shape[0] * 2)

    def test_pixel_driven_bsod_ascii_and_from_rendered(self) -> None:
        stage1 = process_image(
            self.sample,
            mode="bsod",
            preset="shadow",
            text_mode="none",
            edge_glitch=0.85,
            edge_chroma=0.85,
            seed=42,
        )
        # Running directly from rendered Stage 1 pixels must match running 2-stage from raw photo
        p_direct, rows = process_image(
            stage1,
            mode="bsod-pixel-ascii",
            from_rendered=True,
            code_level=0.72,
            ascii_cell=8,
            seed=42,
            return_ascii_text=True,
        )
        p_auto = process_image(
            self.sample,
            mode="bsod-pixel-ascii",
            preset="shadow",
            edge_glitch=0.85,
            edge_chroma=0.85,
            code_level=0.72,
            ascii_cell=8,
            seed=42,
        )
        self.assertTrue(np.array_equal(p_direct, p_auto))
        self.assertEqual(p_direct.shape, self.sample.shape)
        joined = "".join(rows)
        self.assertTrue(any(c.isalpha() for c in joined))
        self.assertTrue(any(c.isdigit() for c in joined))

        pgrid = build_pixel_ascii_sequence_grid(stage1, from_rendered=True, cell_size=8, seed=42)
        self.assertEqual(pgrid.shape[1], self.sample.shape[1] * 2)
        self.assertGreater(pgrid.shape[0], self.sample.shape[0] * 3)

    def test_color_to_bsod_bridge_endpoints_and_transition(self) -> None:
        stage2 = process_image(self.sample, mode="color-glitch", preset="shadow", edge_glitch=0.85, seed=42)
        stage3 = process_image(
            self.sample,
            mode="bsod",
            preset="shadow",
            text_mode="none",
            edge_glitch=0.85,
            edge_chroma=0.85,
            seed=42,
        )
        b0 = process_image(
            self.sample,
            mode="color-bsod-bridge",
            preset="shadow",
            bridge_level=0.0,
            edge_glitch=0.85,
            edge_chroma=0.85,
            seed=42,
        )
        b1 = process_image(
            self.sample,
            mode="color-bsod-bridge",
            preset="shadow",
            bridge_level=1.0,
            edge_glitch=0.85,
            edge_chroma=0.85,
            seed=42,
        )
        b_low = process_image(
            self.sample,
            mode="color-bsod-bridge",
            preset="shadow",
            bridge_level=0.15,
            edge_glitch=0.85,
            edge_chroma=0.85,
            seed=42,
        )
        b_mid1 = process_image(
            self.sample,
            mode="color-bsod-bridge",
            preset="shadow",
            bridge_level=0.30,
            edge_glitch=0.85,
            edge_chroma=0.85,
            seed=42,
        )
        b_mid2 = process_image(
            self.sample,
            mode="color-bsod-bridge",
            preset="shadow",
            bridge_level=0.30,
            edge_glitch=0.85,
            edge_chroma=0.85,
            seed=42,
        )
        b_hi = process_image(
            self.sample,
            mode="color-bsod-bridge",
            preset="shadow",
            bridge_level=0.65,
            edge_glitch=0.85,
            edge_chroma=0.85,
            seed=42,
        )
        self.assertTrue(np.array_equal(stage2, b0))
        self.assertTrue(np.array_equal(stage3, b1))
        self.assertTrue(np.array_equal(b_mid1, b_mid2))
        self.assertFalse(np.array_equal(b0, b_mid1))
        self.assertFalse(np.array_equal(b1, b_mid1))
        self.assertFalse(np.array_equal(b_mid1, b_hi))
        # Verify gentle reality preservation: t=0.15 must remain much closer to Stage 2 than t=0.65
        diff_low = float(np.mean(np.abs(b_low.astype(np.float32) - stage2.astype(np.float32))))
        diff_hi = float(np.mean(np.abs(b_hi.astype(np.float32) - stage2.astype(np.float32))))
        self.assertLess(diff_low, diff_hi * 0.45)

        bgrid = build_bridge_compare_grid(self.sample, preset="shadow", seed=42)
        self.assertEqual(bgrid.shape[1], self.sample.shape[1] * 2)
        self.assertGreater(bgrid.shape[0], self.sample.shape[0] * 3)

    def test_ai_code_corpus_valid_python_ast(self) -> None:
        self.assertEqual(len(EXHIBITION_5_PRESETS), 5)
        for preset_name in AI_CODE_PRESETS:
            doc = load_ai_code(preset_name)
            ast.parse(doc.left_code)
            if doc.right_code:
                ast.parse(doc.right_code)
            stream, heroes, layout = build_raw_code_stream(preset_name, seed=42)
            self.assertGreater(len(stream), 80)
            self.assertGreaterEqual(len(heroes), 3)
            self.assertIn(layout, FINALE_LAYOUTS)

    def test_void_fill_and_exhibition_5_distinct_layouts(self) -> None:
        stage1 = process_image(
            self.sample,
            mode="bsod",
            preset="shadow",
            text_mode="none",
            edge_glitch=0.80,
            edge_chroma=0.85,
            seed=42,
        )
        c_nofill = process_image(
            stage1, mode="bsod-pixel-ascii", from_rendered=True, code_level=1.0, void_fill=0.0, ascii_cell=8, seed=42
        )
        c_filled = process_image(
            stage1, mode="bsod-pixel-ascii", from_rendered=True, code_level=1.0, void_fill=0.75, ascii_cell=8, seed=42
        )
        # Void fill must add ambient code glyphs into open BSOD blue regions
        self.assertFalse(np.array_equal(c_nofill, c_filled))

        outputs = []
        for ai_p, lay in zip(EXHIBITION_5_PRESETS, FINALE_LAYOUTS):
            out = process_image(
                c_filled,
                mode="bsod-code-finale",
                from_rendered=True,
                ai_code_preset=ai_p,
                finale_layout=lay,
                code_color="mono",
                ghost_strength=0.90,
                glitch_strength=0.65,
                seed=42,
            )
            self.assertEqual(out.shape, self.sample.shape)
            self.assertEqual(out.dtype, np.uint8)
            self.assertFalse(np.array_equal(out, c_filled))
            outputs.append(out)

        # Every single one of the 5 exhibition layouts must produce a distinct visual output
        for i in range(len(outputs)):
            for j in range(i + 1, len(outputs)):
                self.assertFalse(np.array_equal(outputs[i], outputs[j]))

        # Determinism check
        f1 = process_image(
            c_filled, mode="bsod-code-finale", from_rendered=True, ai_code_preset="diffusion", finale_layout="auto", seed=99
        )
        f2 = process_image(
            c_filled, mode="bsod-code-finale", from_rendered=True, ai_code_preset="diffusion", finale_layout="auto", seed=99
        )
        self.assertTrue(np.array_equal(f1, f2))

        ex5 = build_exhibition_5_grid(c_filled, from_rendered=True, seed=42)
        self.assertEqual(ex5.shape[1], self.sample.shape[1] * 2)
        self.assertGreater(ex5.shape[0], self.sample.shape[0] * 3)

        fgrid = build_finale_compare_grid(c_filled, from_rendered=True, seed=42)
        self.assertEqual(fgrid.shape[1], self.sample.shape[1] * 2)
        self.assertGreater(fgrid.shape[0], self.sample.shape[0] * 2)

        master = build_master_storyboard_grid(self.sample, preset="shadow", ai_code_preset="diffusion", seed=42)
        self.assertEqual(master.shape[1], self.sample.shape[1] * 3)
        self.assertGreater(master.shape[0], self.sample.shape[0] * 3)

    def test_pixel_warp_styles_zero_noop_and_sequences(self) -> None:
        stage1 = process_image(
            self.sample,
            mode="bsod",
            preset="shadow",
            text_mode="none",
            edge_glitch=0.80,
            edge_chroma=0.85,
            seed=42,
        )
        base = process_image(
            stage1, mode="bsod-pixel-ascii", from_rendered=True, code_level=0.55, ascii_cell=8, warp_strength=0.0, seed=42
        )
        base_default = process_image(
            stage1, mode="bsod-pixel-ascii", from_rendered=True, code_level=0.55, ascii_cell=8, seed=42
        )
        self.assertTrue(np.array_equal(base, base_default))

        warped_outs = []
        for ws in WARP_STYLES:
            w1 = process_image(
                stage1,
                mode="bsod-pixel-ascii",
                from_rendered=True,
                code_level=0.55,
                ascii_cell=8,
                warp_strength=0.85,
                warp_style=ws,
                seed=42,
            )
            w2 = process_image(
                stage1,
                mode="bsod-pixel-ascii",
                from_rendered=True,
                code_level=0.55,
                ascii_cell=8,
                warp_strength=0.85,
                warp_style=ws,
                seed=42,
            )
            self.assertEqual(w1.shape, self.sample.shape)
            self.assertEqual(w1.dtype, np.uint8)
            self.assertTrue(np.array_equal(w1, w2))
            self.assertFalse(np.array_equal(base, w1))
            warped_outs.append(w1)

        # Every warp style must produce a distinct spatial distortion
        for i in range(len(warped_outs)):
            for j in range(i + 1, len(warped_outs)):
                self.assertFalse(np.array_equal(warped_outs[i], warped_outs[j]))

        wseq = build_warp_sequence_grid(stage1, from_rendered=True, cell_size=8, warp_style="combo", seed=42)
        self.assertEqual(wseq.shape[1], self.sample.shape[1] * 2)
        self.assertGreater(wseq.shape[0], self.sample.shape[0] * 3)

        wstyles = build_warp_styles_grid(stage1, from_rendered=True, cell_size=8, seed=42)
        self.assertEqual(wstyles.shape[1], self.sample.shape[1] * 2)
        self.assertGreater(wstyles.shape[0], self.sample.shape[0] * 2)

    def test_sequence_timeline_and_mini_render(self) -> None:
        tl96 = build_seizure_timeline(num_frames=96, base_seed=42)
        self.assertEqual(len(tl96), 96)
        self.assertEqual(tl96[0].stage, "original")
        self.assertEqual(tl96[-1].stage, "finale")
        self.assertGreaterEqual(sum(1 for sp in tl96 if sp.is_jolt), 12)
        self.assertTrue(any(sp.invert_strobe for sp in tl96))

        # Mini 12-frame end-to-end production test in temporary directory
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = render_full_sequence(
                bgr=self.sample,
                output_dir=tmpdir,
                name="mini_seq",
                num_frames=12,
                preset="shadow",
                ai_code_preset="transformer",
                finale_layout="diagonal-matrix",
                ascii_cell=8,
                fps_list=(12,),
                verbose=False,
            )
            self.assertEqual(manifest["num_frames"], 12)
            frames_dir = Path(str(manifest["frames_dir"]))
            self.assertEqual(len(list(frames_dir.glob("frame_*.png"))), 12)
            self.assertTrue(Path(str(manifest["contact_sheet"])).exists())
            self.assertTrue((Path(tmpdir) / "timeline.json").exists())
            parsed = json.loads((Path(tmpdir) / "timeline.json").read_text(encoding="utf-8"))
            self.assertEqual(len(parsed["timeline"]), 12)
            mp4s = manifest["mp4_files"]
            self.assertEqual(len(mp4s), 1)  # type: ignore[arg-type]
            self.assertTrue(Path(str(mp4s[0]["path"])).exists())  # type: ignore[index]
            gifs = manifest["gif_files"]
            self.assertEqual(len(gifs), 1)  # type: ignore[arg-type]
            self.assertTrue(Path(str(gifs[0]["path"])).exists())  # type: ignore[index]

    def test_cross_platform_fonts_render_cli_and_studio_health(self) -> None:
        import threading
        import urllib.request
        from app import create_server
        from render import EXHIBITION_PIECES, resolve_piece_config
        from src.fonts import load_monospace_font

        font = load_monospace_font(14)
        self.assertIsNotNone(font)
        self.assertEqual(len(EXHIBITION_PIECES), 5)
        for p in range(1, 6):
            ai_p, lay, lbl = resolve_piece_config(p)
            self.assertTrue(ai_p)
            self.assertIn(lay, FINALE_LAYOUTS)
            self.assertTrue(lbl)

        # Smoke-test local browser studio HTTP health endpoint on an ephemeral port
        srv = create_server("127.0.0.1", 0)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(data["ok"])
                self.assertEqual(data["pieces"], 5)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_compare_grids(self) -> None:
        for grid in (
            build_compare_grid(self.sample, seed=42),
            build_glitch_compare_grid(self.sample, preset="shadow", seed=42),
            build_ascii_compare_grid(self.sample, preset="shadow", seed=42),
        ):
            self.assertEqual(grid.ndim, 3)
            self.assertEqual(grid.shape[2], 3)
            self.assertEqual(grid.shape[1], self.sample.shape[1] * 2)
            self.assertGreater(grid.shape[0], self.sample.shape[0] * 3)


if __name__ == "__main__":
    unittest.main()
