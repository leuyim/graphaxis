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
from .engine.svg_import import import_svg_file, svg_to_macro_gax
from .experts import ExpertRegistry, create_expert_from_images, create_expert_from_svgs, stack_experts
from .img2graph import image_to_graph
from .ir.parser import load_scene, scene_to_gax
from .llm import AgenticGraphGenerator, LLMClient, LLMConfig
from .memory import GraphMemoryStore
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

    # Phase 3 showcase: Qdrant Visual Graph-RAG + Expert Stacking + create-expert
    p3_dir = out_dir / "phase3"
    p3_dir.mkdir(parents=True, exist_ok=True)
    mem_dir = p3_dir / "memory"
    store = GraphMemoryStore(path=mem_dir)
    reg = ExpertRegistry()
    indexed = 0
    for exp in reg.list_experts():
        for ex_ref in exp.manifest.exemplars:
            gax_txt = exp.exemplars.get(ex_ref.id, "")
            if not gax_txt:
                continue
            sc = load_scene(gax_txt)
            res_ex = engine.render(sc)
            ver = DualVerifier().verify(res_ex)
            if store.index_scene(
                sc,
                point_id=f"{exp.manifest.id}:{ex_ref.id}",
                prompt=" ".join(ex_ref.tags) + " " + exp.manifest.description,
                tags=ex_ref.tags,
                expert_id=exp.manifest.id,
                verified=ver.passed,
                rgba=res_ex.rgba,
            ):
                indexed += 1
    hits = store.search_by_prompt("atardecer sobre montañas con reflejo", limit=2, min_score=0.35)
    top_hit = f"{hits[0].point_id} (score={hits[0].score:.3f})" if hits else "none"
    print(f"  [OK] phase3/qdrant ({store.backend_mode}): indexed={indexed} | es_query_top={top_hit}")

    stacked = stack_experts(["marketing_ui:1.0", "illustration_landscape:0.5"], reg)
    ctx_txt = stacked.build_llm_context("anuncio de lanzamiento con atardecer", memory_store=store, max_exemplars=2)
    (p3_dir / "stacked_context.txt").write_text(ctx_txt + "\n", encoding="utf-8")

    custom_pack = create_expert_from_images(
        "sunset_sculpture_style",
        "Sunset Sculpture Style",
        [out_dir / "01_cyber_sunset.png", out_dir / "05_sdf_sculpture.png"],
        p3_dir / "custom_pack",
        n_primitives=32,
        device=args.device,
        memory_store=store,
    )
    store.close()
    print(
        f"  [OK] phase3/create-expert: '{custom_pack.manifest.id}' -> "
        f"{len(custom_pack.exemplars)} exemplars, palette={custom_pack.manifest.style_dna.get('palette_hints', [])[:4]}"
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
        ops_path = Path(args.ops)
        if ops_path.stat().st_size > 1_048_576:
            raise ValueError("Edit ops JSON file exceeds 1 MiB limit.")
        raw_ops = json.loads(ops_path.read_text(encoding="utf-8"))
        if not isinstance(raw_ops, list) or len(raw_ops) > 32:
            raise ValueError("Edit ops JSON must be an array with at most 32 operations.")
        for ro in raw_ops:
            ops.append(EditOp.from_dict(ro))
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
        ov_path = Path(args.overlay)
        if ov_path.stat().st_size > 1_048_576:
            raise ValueError("Overlay .gax file exceeds 1 MiB limit.")
        ops.append(EditOp(op="overlay", overlay_scene=ov_path.read_text(encoding="utf-8")))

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


def cmd_experts(args: argparse.Namespace) -> int:
    extra = [args.experts_dir] if args.experts_dir else None
    reg = ExpertRegistry(extra_dirs=extra)
    if args.experts_action == "list":
        for ex in reg.list_experts():
            m = ex.manifest
            print(
                f"{m.id:24s} v{m.version} | macros={len(ex.macros)} exemplars={len(ex.exemplars)} | {m.name}"
            )
        return 0
    if args.experts_action == "show":
        stacked = stack_experts(args.specs, reg)
        store = GraphMemoryStore(path=args.memory_path) if args.memory_path else None
        print(stacked.build_llm_context(args.prompt or "", memory_store=store))
        if store is not None:
            store.close()
        return 0
    return 1


def cmd_create_expert(args: argparse.Namespace) -> int:
    src = Path(args.from_dir)
    svgs = sorted(p for p in src.iterdir() if p.suffix.lower() == ".svg")
    imgs = sorted(p for p in src.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
    if not svgs and not imgs:
        print(f"No images or SVG files found in {src}", file=sys.stderr)
        return 1
    store = GraphMemoryStore(path=args.memory_path) if args.memory_path else None
    if svgs and not imgs:
        pack = create_expert_from_svgs(
            args.id,
            args.name,
            svgs,
            args.output,
            description=args.description,
            device=args.device,
            memory_store=store,
        )
    else:
        pack = create_expert_from_images(
            args.id,
            args.name,
            imgs,
            args.output,
            mode=args.mode,
            n_primitives=args.n_primitives,
            description=args.description,
            device=args.device,
            memory_store=store,
        )
    if store is not None:
        store.close()
    print(f"Created Expert Pack '{pack.manifest.id}' at {pack.root_dir} ({len(pack.exemplars)} exemplars, {len(pack.macros)} macros)")
    return 0


def cmd_svg2gax(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.macro:
        macro = svg_to_macro_gax(in_path.read_text(encoding="utf-8"), prefix=in_path.stem)
        out.write_text(macro, encoding="utf-8")
        print(f"Imported SVG macro {in_path} -> {out}")
        return 0
    imp = import_svg_file(in_path, width=args.width, height=args.height)
    if out.suffix.lower() == ".json":
        out.write_text(imp.scene.model_dump_json(indent=2), encoding="utf-8")
    else:
        out.write_text(imp.gax, encoding="utf-8")
    if args.preview:
        eng = GraphAxisEngine(device=args.device)
        res = eng.render(imp.scene, width=args.width, height=args.height)
        res.save_outputs(args.preview, save_audit=False)
    print(
        f"Imported {in_path} -> {out} ({imp.imported_nodes} nodes from {imp.source_elements} SVG elements) in {imp.import_ms:.1f} ms"
    )
    for w in imp.warnings:
        print(f"  warn: {w}")
    return 0


def cmd_bench_ir(args: argparse.Namespace) -> int:
    from .benchmarks import format_markdown_report, report_to_json, run_svg_vs_gax_benchmark

    llm_cfg = None
    if args.provider and args.model:
        llm_cfg = LLMConfig(
            provider=args.provider,
            base_url=args.base_url or ("http://127.0.0.1:11434" if args.provider == "ollama" else "http://127.0.0.1:11434/v1"),
            model=args.model,
            api_key=args.api_key,
        )
    rep = run_svg_vs_gax_benchmark(llm_config=llm_cfg)
    md = format_markdown_report(rep)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(md, encoding="utf-8")
        print(f"Wrote benchmark report to {out_p}")
    else:
        print(md)
    if args.json_out:
        jp = Path(args.json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(report_to_json(rep), encoding="utf-8")
    return 0


def cmd_memory(args: argparse.Namespace) -> int:
    store = GraphMemoryStore(path=args.memory_path, url=args.qdrant_url)
    try:
        if args.memory_action == "index":
            reg = ExpertRegistry(extra_dirs=[args.experts_dir] if args.experts_dir else None)
            engine = GraphAxisEngine(device=args.device)
            count = 0
            for exp in reg.list_experts():
                for ex_ref in exp.manifest.exemplars:
                    gax = exp.exemplars.get(ex_ref.id, "")
                    if not gax:
                        continue
                    sc = load_scene(gax)
                    res = engine.render(sc)
                    ver = DualVerifier().verify(res)
                    ok = store.index_scene(
                        sc,
                        point_id=f"{exp.manifest.id}:{ex_ref.id}",
                        prompt=" ".join(ex_ref.tags) + " " + exp.manifest.description,
                        tags=ex_ref.tags,
                        expert_id=exp.manifest.id,
                        verified=ver.passed,
                        rgba=res.rgba,
                    )
                    if ok:
                        count += 1
            print(f"Indexed {count} verified exemplar(s) into {store.backend_mode} (total={store.count()})")
            return 0
        if args.memory_action == "search":
            hits = store.search_by_prompt(
                args.query,
                limit=args.limit,
                min_score=args.min_score,
                expert_ids=args.expert or None,
            )
            print(json.dumps([h.model_dump() for h in hits], indent=2))
            return 0
    finally:
        store.close()
    return 1


def cmd_gen(args: argparse.Namespace) -> int:
    cfg = LLMConfig(
        provider=args.provider,
        base_url=args.base_url or ("http://127.0.0.1:11434" if args.provider == "ollama" else "http://127.0.0.1:11434/v1"),
        model=args.model,
        api_key=args.api_key,
    )
    store = GraphMemoryStore(path=args.memory_path, url=args.qdrant_url)
    try:
        gen = AgenticGraphGenerator(
            LLMClient(cfg),
            engine=GraphAxisEngine(device=args.device),
            memory_store=store,
        )
        out = gen.generate(
            args.prompt,
            experts=args.expert or None,
            width=args.width,
            height=args.height,
            max_refine_rounds=args.refine,
        )
        written = out.result.save_outputs(
            args.output,
            save_channels=args.channels,
            save_svg=args.svg,
            save_audit=True,
        )
        gax_out = Path(args.output).with_suffix(".gax")
        gax_out.write_text(scene_to_gax(out.scene), encoding="utf-8")
        print(
            f"Generated {args.output} | {out.result.audit.render_ms:.2f} ms ({out.result.audit.render_device}) | "
            f"passed={out.verdict.passed} score={out.verdict.score:.3f} cache_hit={out.cache_hit} indexed={out.indexed_in_memory}"
        )
        print(f"  gax: {gax_out}")
        for k, p in written.items():
            print(f"  {k}: {p}")
        return 0
    finally:
        store.close()


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn
    from .server import create_app

    app = create_app(
        device=args.device,
        memory_path=args.memory_path,
        qdrant_url=args.qdrant_url,
        experts_dir=args.experts_dir,
        api_key=args.api_key,
    )
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    from .mcp import GraphAxisMCPServer

    srv = GraphAxisMCPServer(
        device=args.device,
        memory_path=args.memory_path,
        qdrant_url=args.qdrant_url,
        experts_dir=args.experts_dir,
    )
    srv.serve_stdio()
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

    p_exp = sub.add_parser("experts", help="List or inspect/stack Expert Packs (.gpack)")
    p_exp.add_argument("--experts-dir", default=None)
    exp_sub = p_exp.add_subparsers(dest="experts_action", required=True)
    p_exp_ls = exp_sub.add_parser("list", help="List discovered Expert Packs")
    p_exp_ls.set_defaults(func=cmd_experts)
    p_exp_sh = exp_sub.add_parser("show", help="Show stacked LLM context for experts")
    p_exp_sh.add_argument("specs", nargs="+", help="Expert specs like marketing_ui:1.0 pixel_art:0.5")
    p_exp_sh.add_argument("--prompt", default="")
    p_exp_sh.add_argument("--memory-path", default=None)
    p_exp_sh.set_defaults(func=cmd_experts)

    p_ce = sub.add_parser("create-expert", help="Create a training-free .gpack Expert Pack from images")
    p_ce.add_argument("id")
    p_ce.add_argument("--name", required=True)
    p_ce.add_argument("--from-dir", required=True)
    p_ce.add_argument("-o", "--output", required=True)
    p_ce.add_argument("--mode", default="hybrid", choices=["gaussians", "regions", "hybrid"])
    p_ce.add_argument("--n-primitives", type=int, default=40)
    p_ce.add_argument("--description", default="")
    p_ce.add_argument("--memory-path", default=None)
    p_ce.add_argument("--device", default="auto", choices=["auto", "gpu", "cpu", "npu"])
    p_ce.set_defaults(func=cmd_create_expert)

    p_mem = sub.add_parser("memory", help="Manage Qdrant Visual Graph-RAG memory")
    p_mem.add_argument("--memory-path", default=".memory")
    p_mem.add_argument("--qdrant-url", default=None)
    mem_sub = p_mem.add_subparsers(dest="memory_action", required=True)
    p_mi = mem_sub.add_parser("index", help="Index verified Expert Pack exemplars into Qdrant")
    p_mi.add_argument("--experts-dir", default=None)
    p_mi.add_argument("--device", default="auto", choices=["auto", "gpu", "cpu", "npu"])
    p_mi.set_defaults(func=cmd_memory)
    p_ms = mem_sub.add_parser("search", help="Semantic bilingual search over verified graphs")
    p_ms.add_argument("query")
    p_ms.add_argument("--expert", action="append")
    p_ms.add_argument("--limit", type=int, default=3)
    p_ms.add_argument("--min-score", type=float, default=0.35)
    p_ms.set_defaults(func=cmd_memory)

    p_gen = sub.add_parser("gen", help="Generate a Cartesian image from a prompt using any LLM")
    p_gen.add_argument("prompt")
    p_gen.add_argument("-o", "--output", required=True)
    p_gen.add_argument("--provider", default="openai-compatible", choices=["openai-compatible", "ollama"])
    p_gen.add_argument("--base-url", default=None)
    p_gen.add_argument("--model", required=True)
    p_gen.add_argument("--api-key", default=None)
    p_gen.add_argument("--expert", action="append", help="Expert pack spec (repeatable, e.g. marketing_ui:1.0)")
    p_gen.add_argument("--width", type=int, default=1024)
    p_gen.add_argument("--height", type=int, default=1024)
    p_gen.add_argument("--refine", type=int, default=1)
    p_gen.add_argument("--device", default="auto", choices=["auto", "gpu", "cpu", "npu"])
    p_gen.add_argument("--memory-path", default=".memory")
    p_gen.add_argument("--qdrant-url", default=None)
    p_gen.add_argument("--channels", action="store_true")
    p_gen.add_argument("--svg", action="store_true")
    p_gen.set_defaults(func=cmd_gen)

    p_srv = sub.add_parser("serve", help="Launch FastAPI + OpenAI Drop-In API + Live Web Studio")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8787)
    p_srv.add_argument("--device", default="auto", choices=["auto", "gpu", "cpu", "npu"])
    p_srv.add_argument("--memory-path", default=".memory")
    p_srv.add_argument("--qdrant-url", default=None)
    p_srv.add_argument("--experts-dir", default=None)
    p_srv.add_argument("--api-key", default=None)
    p_srv.set_defaults(func=cmd_serve)

    p_mcp = sub.add_parser("mcp", help="Run stdio JSON-RPC 2.0 MCP Server")
    p_mcp.add_argument("--device", default="auto", choices=["auto", "gpu", "cpu", "npu"])
    p_mcp.add_argument("--memory-path", default=".memory")
    p_mcp.add_argument("--qdrant-url", default=None)
    p_mcp.add_argument("--experts-dir", default=None)
    p_mcp.set_defaults(func=cmd_mcp)

    p_svg = sub.add_parser("svg2gax", help="Import an external SVG file into GraphAxis .gax IR or macro")
    p_svg.add_argument("input")
    p_svg.add_argument("-o", "--output", required=True)
    p_svg.add_argument("--width", type=int, default=None)
    p_svg.add_argument("--height", type=int, default=None)
    p_svg.add_argument("--preview", default=None)
    p_svg.add_argument("--macro", action="store_true", help="Emit a reusable .gpack macro snippet")
    p_svg.add_argument("--device", default="auto", choices=["auto", "gpu", "cpu", "npu"])
    p_svg.set_defaults(func=cmd_svg2gax)

    p_bir = sub.add_parser("bench-ir", help="Run reproducible benchmark: Raw SVG vs GraphAxis .gax IR")
    p_bir.add_argument("--out", default=None, help="Output Markdown report path")
    p_bir.add_argument("--json-out", default=None, help="Optional JSON metrics path")
    p_bir.add_argument("--provider", default=None, choices=["openai-compatible", "ollama"])
    p_bir.add_argument("--base-url", default=None)
    p_bir.add_argument("--model", default=None)
    p_bir.add_argument("--api-key", default=None)
    p_bir.set_defaults(func=cmd_bench_ir)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
