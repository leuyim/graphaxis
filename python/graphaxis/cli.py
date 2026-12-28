"""GraphAxis command-line interface (`devices`, `demo`, `render`, `bench`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from .demos import DEMO_SCENES
from .edit import EditOp, HybridImageEditor
from .engine.router import GraphAxisEngine, probe_devices
from .img2graph import image_to_graph
from .ir.parser import load_scene, scene_to_gax
from .understand import DualVerifier, RefinementSession, analyze_image, analyze_render, summarize_for_llm


def cmd_devices(_args: argparse.Namespace) -> int:
    hw = probe_devices()
    print(json.dumps(hw, indent=2))
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = GraphAxisEngine(device=args.device, gpu_index=args.gpu_index, threads=args.threads)

    print(f"Rendering {len(DEMO_SCENES)} GraphAxis demos into {out_dir} (device={args.device})...")
    for name, gax in DEMO_SCENES.items():
        scene_file = out_dir / f"{name}.gax"
        scene_file.write_text(gax.strip() + "\n", encoding="utf-8")

        res = engine.render(gax, include_svg=True)
        out_png = out_dir / f"{name}.png"
        written = res.save_outputs(
            out_png,
            save_channels=(name in ("01_cyber_sunset", "05_sdf_sculpture")),
            save_svg=(name in ("02_marketing_poster", "03_tech_diagram")),
            save_audit=True,
        )
        if name == "05_sdf_sculpture":
            gif_path = engine.save_timelapse_gif(gax, out_dir / f"{name}_timelapse.gif", width=420, frame_ms=260)
            written["timelapse"] = gif_path

        a = res.audit
        print(
            f"  [OK] {name}: {a.width}x{a.height} | {a.render_ms:.2f} ms | "
            f"{a.render_device} | visible={a.nodes_visible}/{a.nodes_total} "
            f"| entropy={a.image_entropy:.2f}"
            + (f" | min_wcag={a.contrast_min:.2f}" if a.contrast_min is not None else "")
        )
        if a.warnings:
            for w in a.warnings:
                print(f"       warn: {w}")

    # Phase 2 showcase
    p2_dir = out_dir / "phase2"
    p2_dir.mkdir(parents=True, exist_ok=True)
    sunset_arr = np.asarray(Image.open(out_dir / "01_cyber_sunset.png").convert("RGBA"))
    dec = image_to_graph(sunset_arr, mode="hybrid", n_primitives=56, width=512, height=512, verify=True, device=args.device)
    (p2_dir / "sunset_img2graph.gax").write_text(scene_to_gax(dec.scene), encoding="utf-8")
    if dec.preview_rgba is not None:
        Image.fromarray(dec.preview_rgba, mode="RGBA").save(p2_dir / "sunset_img2graph.png")
    print(
        f"  [OK] phase2/img2graph (hybrid, 56 prims): {dec.decompose_ms:.1f} ms | "
        f"SSIM={dec.ssim:.3f} | PSNR={dec.psnr:.2f} dB | DeltaE={dec.delta_e:.2f}"
    )

    sprite_arr = np.asarray(Image.open(out_dir / "04_pixel_sprite.png").convert("RGBA"))
    editor = HybridImageEditor(sprite_arr, n_regions=10)
    ov_gax = """
    META width=512 height=512
    N badge z=0.8 type=sdf_rbox tx=0.0 ty=0.82 w=1.05 h=0.16 corner=0.05 fill=#0f172a
    N badge_txt z=0.9 type=text center_in=badge content="RECOLORED + BOKEH" size=0.06 bold=true color=#f8fafc box_w=0.95
    """
    ed = editor.apply(
        [
            EditOp(op="recolor", position="center", color="#ec4899", strength=0.9),
            EditOp(op="bokeh", position="foreground", blur_radius=8.0),
            EditOp(op="overlay", overlay_scene=ov_gax),
        ],
        device=args.device,
    )
    Image.fromarray(ed.rgba, mode="RGBA").save(p2_dir / "sprite_edited.png")
    print(
        f"  [OK] phase2/edit (recolor+bokeh+overlay): {ed.edit_ms:.1f} ms | "
        f"untouched_preserved={ed.untouched_preserved_ratio:.4f}"
    )

    # Understand + Rollback demo
    poster_res = engine.render(DEMO_SCENES["02_marketing_poster"])
    audit_full = analyze_render(poster_res)
    (p2_dir / "poster_summary.txt").write_text(summarize_for_llm(audit_full) + "\n", encoding="utf-8")
    sess = RefinementSession(engine, load_scene(DEMO_SCENES["02_marketing_poster"]), verifier=DualVerifier())
    bad_step = sess.propose_patch("SET headline color=#162447")
    print(
        f"  [OK] phase2/verifier rollback demo: bad_patch accepted={bad_step.accepted} "
        f"rolled_back={bad_step.rolled_back} best_score={bad_step.best_score_after:.3f}"
    )
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    scene = load_scene(args.input)
    engine = GraphAxisEngine(
        device=args.device,
        render_device=args.render_device,
        aux_ml_device=args.aux_ml_device,
        gpu_index=args.gpu_index,
        threads=args.threads,
    )
    res = engine.render(
        scene,
        width=args.width,
        height=args.height,
        include_svg=args.svg,
    )
    written = res.save_outputs(
        args.output,
        save_channels=args.channels,
        save_svg=args.svg,
        save_webp=args.webp,
        save_audit=True,
    )
    if args.timelapse:
        written["timelapse"] = engine.save_timelapse_gif(
            scene,
            Path(args.output).with_name(Path(args.output).stem + "_timelapse.gif"),
        )
    print(f"Rendered {res.width}x{res.height} in {res.audit.render_ms:.2f} ms via {res.audit.render_device}")
    for k, p in written.items():
        print(f"  {k}: {p}")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    sizes = [int(s.strip()) for s in args.sizes.split(",") if s.strip()]
    gax = DEMO_SCENES["01_cyber_sunset"]
    hw = probe_devices()
    print(f"Hardware: cpu_cores={hw['cpu_cores']}, native={hw['native_available']}, gpus={hw['gpus']}")
    engine = GraphAxisEngine()

    for sz in sizes:
        print(f"\n=== Benchmark {sz}x{sz} (01_cyber_sunset) ===")
        for label, kwargs in [
            ("rust-wgpu", {"device": "gpu", "force_numpy": False}),
            ("rust-cpu", {"device": "cpu", "force_numpy": False}),
            ("python-numpy", {"device": "cpu", "force_numpy": True}),
        ]:
            if sz >= 1024 and label == "python-numpy" and not args.include_slow_numpy:
                print(f"  {label:14s}: skipped at {sz} (use --include-slow-numpy)")
                continue
            try:
                # Warmup 1 pass for accurate steady-state
                _ = engine.render(gax, width=sz, height=sz, **kwargs)
                r = engine.render(gax, width=sz, height=sz, **kwargs)
                print(f"  {label:14s}: {r.audit.render_ms:8.2f} ms  ({r.audit.render_device})")
            except Exception as exc:
                print(f"  {label:14s}: unavailable ({exc})")
    return 0


def cmd_img2graph(args: argparse.Namespace) -> int:
    arr = np.asarray(Image.open(args.input).convert("RGBA"))
    dec = image_to_graph(
        arr,
        mode=args.mode,
        n_primitives=args.n_primitives,
        width=args.width,
        height=args.height,
        verify=True,
        device=args.device,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".json":
        out.write_text(dec.scene.model_dump_json(indent=2), encoding="utf-8")
    else:
        out.write_text(scene_to_gax(dec.scene), encoding="utf-8")
    if args.preview and dec.preview_rgba is not None:
        Image.fromarray(dec.preview_rgba, mode="RGBA").save(args.preview)
    print(
        f"Decomposed {args.input} -> {out} ({args.mode}, {len(dec.scene.nodes)} nodes) in {dec.decompose_ms:.1f} ms | "
        f"SSIM={dec.ssim:.3f} | PSNR={dec.psnr:.2f} dB | DeltaE={dec.delta_e:.2f}"
    )
    return 0


def cmd_understand(args: argparse.Namespace) -> int:
    p = Path(args.input)
    if p.suffix.lower() in (".gax", ".json"):
        engine = GraphAxisEngine(device=args.device)
        res = engine.render(load_scene(p))
        audit = analyze_render(res)
        if args.json:
            print(audit.model_dump_json(indent=2))
        else:
            print(summarize_for_llm(audit))
    else:
        arr = np.asarray(Image.open(p).convert("RGBA"))
        info = analyze_image(arr, n_regions=args.n_regions)
        print(json.dumps(info, indent=2))
    return 0


def cmd_edit(args: argparse.Namespace) -> int:
    arr = np.asarray(Image.open(args.input).convert("RGBA"))
    ops: list[EditOp] = []
    if args.ops:
        raw_ops = json.loads(Path(args.ops).read_text(encoding="utf-8"))
        for ro in raw_ops:
            ops.append(EditOp(**ro))
    for spec in args.recolor or []:
        target, col = spec.split(":", 1)
        if target.isdigit() or "," in target:
            ops.append(EditOp(op="recolor", regions=[int(x) for x in target.split(",")], color=col))
        else:
            ops.append(EditOp(op="recolor", position=target, color=col))
    for target in args.bokeh or []:
        if target.isdigit() or "," in target:
            ops.append(EditOp(op="bokeh", regions=[int(x) for x in target.split(",")]))
        else:
            ops.append(EditOp(op="bokeh", position=target))
    for target in args.inpaint or []:
        if target.isdigit() or "," in target:
            ops.append(EditOp(op="inpaint", regions=[int(x) for x in target.split(",")]))
        else:
            ops.append(EditOp(op="inpaint", position=target))
    if args.overlay:
        ops.append(EditOp(op="overlay", overlay_scene=Path(args.overlay).read_text(encoding="utf-8")))

    editor = HybridImageEditor(arr, n_regions=args.n_regions)
    res = editor.apply(ops, device=args.device)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(res.rgba, mode="RGBA").save(out)
    print(
        f"Edited {args.input} -> {out} in {res.edit_ms:.1f} ms | "
        f"untouched_preserved={res.untouched_preserved_ratio:.4f}"
    )
    for w in res.warnings:
        print(f"  warn: {w}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="graphaxis", description="Zero-diffusion Cartesian graphics engine for LLMs")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_dev = sub.add_parser("devices", help="Detect CPU, Vulkan/WebGPU GPUs, and ONNX/NPU providers")
    p_dev.set_defaults(func=cmd_devices)

    p_demo = sub.add_parser("demo", help="Render 5 built-in showcase scenes")
    p_demo.add_argument("--out-dir", default="demo_out")
    p_demo.add_argument("--device", default="auto", choices=["auto", "gpu", "cpu", "npu"])
    p_demo.add_argument("--gpu-index", type=int, default=None)
    p_demo.add_argument("--threads", type=int, default=None)
    p_demo.set_defaults(func=cmd_demo)

    p_ren = sub.add_parser("render", help="Render a .gax or .json scene graph")
    p_ren.add_argument("input")
    p_ren.add_argument("-o", "--output", required=True)
    p_ren.add_argument("--width", type=int, default=None)
    p_ren.add_argument("--height", type=int, default=None)
    p_ren.add_argument("--device", default="auto", choices=["auto", "gpu", "cpu", "npu"])
    p_ren.add_argument("--render-device", default=None, choices=["auto", "gpu", "cpu", "numpy"])
    p_ren.add_argument("--aux-ml-device", default=None, choices=["auto", "npu", "gpu", "cpu"])
    p_ren.add_argument("--gpu-index", type=int, default=None)
    p_ren.add_argument("--threads", type=int, default=None)
    p_ren.add_argument("--channels", action="store_true")
    p_ren.add_argument("--svg", action="store_true")
    p_ren.add_argument("--webp", action="store_true")
    p_ren.add_argument("--timelapse", action="store_true")
    p_ren.set_defaults(func=cmd_render)

    p_b = sub.add_parser("bench", help="Benchmark rust-wgpu vs rust-cpu vs python-numpy")
    p_b.add_argument("--sizes", default="512,1024")
    p_b.add_argument("--include-slow-numpy", action="store_true")
    p_b.set_defaults(func=cmd_bench)

    p_i2g = sub.add_parser("img2graph", help="Decompose an image into a Cartesian .gax/.json SceneGraph")
    p_i2g.add_argument("input")
    p_i2g.add_argument("-o", "--output", required=True)
    p_i2g.add_argument("--mode", default="hybrid", choices=["gaussians", "regions", "hybrid"])
    p_i2g.add_argument("--n-primitives", type=int, default=48)
    p_i2g.add_argument("--width", type=int, default=None)
    p_i2g.add_argument("--height", type=int, default=None)
    p_i2g.add_argument("--preview", default=None)
    p_i2g.add_argument("--device", default="auto", choices=["auto", "gpu", "cpu", "npu"])
    p_i2g.set_defaults(func=cmd_img2graph)

    p_und = sub.add_parser("understand", help="Deterministically analyze spatial topology of a scene or image")
    p_und.add_argument("input")
    p_und.add_argument("--n-regions", type=int, default=12)
    p_und.add_argument("--device", default="auto", choices=["auto", "gpu", "cpu", "npu"])
    p_und.add_argument("--json", action="store_true")
    p_und.set_defaults(func=cmd_understand)

    p_ed = sub.add_parser("edit", help="Non-destructive hybrid image edit (recolor/bokeh/inpaint/overlay)")
    p_ed.add_argument("input")
    p_ed.add_argument("-o", "--output", required=True)
    p_ed.add_argument("--n-regions", type=int, default=16)
    p_ed.add_argument("--recolor", action="append", help="TARGET:#HEX (e.g. center:#ec4899 or 2,3:#00ffaa)")
    p_ed.add_argument("--bokeh", action="append", help="Foreground target to keep sharp")
    p_ed.add_argument("--inpaint", action="append", help="Region target to erase via harmonic fill")
    p_ed.add_argument("--overlay", default=None, help="Overlay .gax scene file")
    p_ed.add_argument("--ops", default=None, help="JSON file with EditOp list")
    p_ed.add_argument("--device", default="auto", choices=["auto", "gpu", "cpu", "npu"])
    p_ed.set_defaults(func=cmd_edit)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
