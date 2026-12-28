"""GraphAxis command-line interface (`devices`, `demo`, `render`, `bench`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .demos import DEMO_SCENES
from .engine.router import GraphAxisEngine, probe_devices
from .ir.parser import load_scene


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
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
