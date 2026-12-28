"""Built-in showcase scenes proving GraphAxis Phase 1 capabilities."""

from __future__ import annotations

DEMO_SCENES: dict[str, str] = {
    "01_cyber_sunset": """
META title="Cyber Sunset" width=1024 height=1024 style=cinematic_3d seed=17 ambient=0.28 vignette=0.22 grain=0.015 bloom=0.8 background=#080c1a
P 0:#090d24 1:#2a1746 2:#ff4d6d 3:#ff9e00 4:#ffd166 5:#0f172a 6:#1e293b 7:#38bdf8 8:#f8fafc
M 0:rough=0.9,elev=0.0 1:rough=0.25,metal=0.1,elev=0.25,emissive=0.95 2:rough=0.6,elev=0.18 3:rough=0.15,metal=0.35,elev=0.1,emissive=0.25 4:rough=0.4,elev=0.0,opacity=0.65
L 0:x=0.0,y=0.24,z=0.85,color=4,intensity=1.5,radius=1.8,kind=point 1:x=-0.5,y=0.6,z=0.9,color=7,intensity=0.45,radius=2.0,kind=directional
N sky z=0.0 type=bg_grad fill=0 fill2=2 angle=-90 mat=0
N glow_haze z=0.05 type=gaussian2d tx=0.0 ty=0.18 sx=0.72 sy=0.32 amplitude=0.55 fill=3 mat=1
N star_a z=0.08 type=gaussian2d tx=-0.62 ty=0.68 sx=0.018 sy=0.018 amplitude=0.95 fill=8 mat=1
N star_b z=0.08 type=gaussian2d tx=0.54 ty=0.74 sx=0.015 sy=0.015 amplitude=0.9 fill=8 mat=1
N star_c z=0.08 type=gaussian2d tx=-0.22 ty=0.82 sx=0.012 sy=0.012 amplitude=0.85 fill=7 mat=1
N star_d z=0.08 type=gaussian2d tx=0.28 ty=0.62 sx=0.014 sy=0.014 amplitude=0.8 fill=4 mat=1
N sun z=0.12 type=sdf_circle tx=0.0 ty=0.22 r=0.29 fill=4 fill2=2 angle=-90 mat=1
N mtn_far z=0.25 type=fbm_ridge base_y=-0.05 amp=0.34 freq=2.2 octaves=5 seed=7 ridge=true bottom_y=-1.2 fill=1 mat=2
N mtn_near z=0.35 type=fbm_ridge base_y=-0.22 amp=0.26 freq=3.1 octaves=6 seed=21 ridge=true bottom_y=-1.2 fill=5 mat=2
N water z=0.45 type=sdf_box tx=0.0 ty=-0.62 w=2.4 h=0.76 fill=0 fill2=6 angle=90 mat=3
N reflection z=0.48 type=gaussian2d tx=0.0 ty=-0.42 sx=0.42 sy=0.16 amplitude=0.55 fill=3 mat=1
N ripples z=0.52 type=noise_field freq=5.5 octaves=3 seed=9 threshold=0.50 scale_alpha=0.55 mode=ripple y_min=-1.0 y_max=-0.24 fill=7 mat=4
""",
    "02_marketing_poster": """
META title="GraphAxis Launch Poster" width=864 height=1080 style=swiss_vector seed=42 ambient=0.35 vignette=0.12 grain=0.008 background=#0b1120
P 0:#0b1120 1:#162447 2:#38bdf8 3:#f59e0b 4:#f8fafc 5:#cbd5e1 6:#0f172a
M 0:rough=0.9,elev=0.0 1:rough=0.28,metal=0.25,elev=0.55,bevel=0.06 2:rough=0.2,metal=0.4,elev=0.35,emissive=0.45 3:rough=0.5,elev=0.0,opacity=0.32
L 0:x=-0.5,y=0.75,z=1.1,color=2,intensity=1.2,radius=2.2,kind=point 1:x=0.65,y=-0.4,z=0.9,color=3,intensity=0.75,radius=1.8,kind=point
N bg z=0.0 type=bg_grad fill=0 fill2=1 angle=-55 mat=0
N orb_a z=0.08 type=gaussian2d tx=-0.52 ty=0.58 sx=0.55 sy=0.45 amplitude=0.65 fill=2 mat=3
N orb_b z=0.1 type=gaussian2d tx=0.58 ty=-0.55 sx=0.5 sy=0.42 amplitude=0.55 fill=3 mat=3
N card z=0.25 type=sdf_rbox tx=0.0 ty=0.0 w=1.28 h=1.42 corner=0.08 fill=6 fill2=1 angle=-60 mat=1
N emblem z=0.4 type=sdf_star tx=0.0 ty=0.40 r=0.14 inner=0.48 points=6 fill=2 fill2=3 angle=45 mat=2
N cta_btn z=0.42 type=sdf_rbox tx=0.0 ty=-0.46 w=0.86 h=0.16 corner=0.08 fill=3 mat=2
N headline z=0.6 type=text tx=0.0 ty=0.10 content="GRAPHAXIS" size=0.135 bold=true align=center box_w=1.12 color=4
N subtitle z=0.62 type=text below=headline gap=0.05 content="Zero-Diffusion Cartesian Engine" size=0.055 align=center box_w=1.10 color=5
N cta_label z=0.65 type=text center_in=cta_btn content="BUILD WITH MATH" size=0.058 bold=true align=center box_w=0.78 color=0
N footer z=0.68 type=text tx=0.0 ty=-0.82 content="GPU Vulkan  •  CPU SIMD  •  RGB + Depth + Normals" size=0.04 align=center box_w=1.4 color=5
""",
    "03_tech_diagram": """
META title="GraphAxis Architecture" width=1024 height=640 style=swiss_vector seed=7 ambient=0.38 background=#0f172a
P 0:#0f172a 1:#1e293b 2:#38bdf8 3:#22c55e 4:#f59e0b 5:#a855f7 6:#f8fafc 7:#94a3b8
M 0:rough=0.9,elev=0.0 1:rough=0.32,metal=0.15,elev=0.35,bevel=0.04 2:rough=0.25,metal=0.2,elev=0.15,emissive=0.3
L 0:x=0.0,y=0.9,z=1.3,color=6,intensity=1.0,radius=2.6,kind=directional
N bg z=0.0 type=bg_grad fill=0 fill2=1 angle=-90 mat=0
N title z=0.7 type=text tx=0.0 ty=0.78 content="GraphAxis Pipeline" size=0.105 bold=true color=6
N link_1 z=0.15 type=sdf_capsule ax=-0.95 ay=0.08 bx=-0.38 by=0.08 r=0.014 fill=2 mat=2
N link_2 z=0.15 type=sdf_capsule ax=0.05 ay=0.08 bx=0.58 by=0.08 r=0.014 fill=3 mat=2
N link_3 z=0.15 type=bezier ax=0.0 ay=-0.12 bx=0.0 by=-0.32 cx=0.0 cy=-0.52 width=0.018 fill=5 mat=2
N box_llm z=0.3 type=sdf_rbox tx=-1.02 ty=0.08 w=0.68 h=0.42 corner=0.05 fill=1 fill2=2 angle=-90 mat=1
N box_ir z=0.3 type=sdf_rbox tx=0.0 ty=0.08 w=0.72 h=0.42 corner=0.05 fill=1 fill2=3 angle=-90 mat=1
N box_out z=0.3 type=sdf_rbox tx=1.02 ty=0.08 w=0.68 h=0.42 corner=0.05 fill=1 fill2=4 angle=-90 mat=1
N box_mem z=0.3 type=sdf_rbox tx=0.0 ty=-0.56 w=1.08 h=0.30 corner=0.05 fill=1 fill2=5 angle=-90 mat=1
N lbl_llm z=0.72 type=text center_in=box_llm content="Any LLM\\n(Ollama/API)" size=0.058 bold=true color=6 box_w=0.62
N lbl_ir z=0.72 type=text center_in=box_ir content="Cartesian IR\\n+ Layout" size=0.058 bold=true color=6 box_w=0.66
N lbl_out z=0.72 type=text center_in=box_out content="RGB + Depth\\nNormals + Masks" size=0.055 bold=true color=6 box_w=0.62
N lbl_mem z=0.72 type=text center_in=box_mem content="Understand  •  Verify  •  Qdrant RAG" size=0.054 bold=true color=6 box_w=1.0
""",
    "04_pixel_sprite": """
META title="Symmetric Cartesian Sprite" width=512 height=512 style=pixel_crisp seed=11 ambient=0.42 background=#131a2b
P 0:#131a2b 1:#1f2a44 2:#38bdf8 3:#0ea5e9 4:#fbbf24 5:#f8fafc 6:#0f172a
M 0:rough=0.9,elev=0.0 1:rough=0.35,elev=0.25,bevel=0.02 2:rough=0.2,elev=0.1,emissive=0.5
L 0:x=0.3,y=0.6,z=1.2,color=5,intensity=0.95,radius=2.0,kind=directional
N bg z=0.0 type=bg_grad fill=0 fill2=1 angle=-90 mat=0
N body z=0.2 type=sdf_rbox tx=0.0 ty=-0.06 w=0.84 h=0.74 corner=0.12 fill=2 fill2=3 angle=-90 mat=1 softness=0.002
N ear_sym z=0.18 type=sdf_rbox tx=0.34 ty=0.34 w=0.20 h=0.26 corner=0.05 fill=4 mat=1 mirror_x=true softness=0.002
N visor z=0.35 type=sdf_rbox tx=0.0 ty=0.02 w=0.62 h=0.28 corner=0.06 fill=6 mat=1 softness=0.002
N eye_sym z=0.48 type=sdf_circle tx=0.15 ty=0.02 r=0.065 fill=5 mat=2 mirror_x=true softness=0.002
N antenna_s z=0.15 type=sdf_capsule ax=0.0 ay=0.30 bx=0.0 by=0.54 r=0.03 fill=4 mat=1 softness=0.002
N antenna_tip z=0.4 type=sdf_circle tx=0.0 ty=0.58 r=0.075 fill=4 mat=2 softness=0.002
N foot_sym z=0.16 type=sdf_rbox tx=0.22 ty=-0.50 w=0.22 h=0.16 corner=0.04 fill=4 mat=1 mirror_x=true softness=0.002
""",
    "05_sdf_sculpture": """
META title="CSG 2.5D Sculpture" width=1024 height=1024 style=cinematic_3d seed=99 ambient=0.22 vignette=0.25 grain=0.01 bloom=0.4 background=#090d16
P 0:#090d16 1:#1e293b 2:#f97316 3:#ec4899 4:#38bdf8 5:#f8fafc
M 0:rough=0.9,elev=0.0 1:rough=0.16,metal=0.65,elev=0.85,bevel=0.18 2:rough=0.22,metal=0.4,elev=0.65,bevel=0.14 3:rough=0.15,elev=0.2,emissive=0.75
L 0:x=-0.55,y=0.65,z=0.95,color=5,intensity=1.4,radius=1.8,kind=point 1:x=0.65,y=-0.35,z=0.75,color=4,intensity=1.1,radius=1.6,kind=point 2:x=-0.2,y=-0.7,z=0.8,color=2,intensity=0.8,radius=1.4,kind=point
N bg z=0.0 type=bg_grad fill=0 fill2=1 angle=-45 mat=0
N aura z=0.08 type=gaussian2d tx=0.0 ty=0.0 sx=0.62 sy=0.62 amplitude=0.38 fill=3 mat=3
N core z=0.3 type=sdf_circle tx=-0.16 ty=0.0 r=0.40 fill=2 fill2=3 angle=35 mat=1
N blend_orb z=0.35 type=sdf_circle tx=0.28 ty=0.12 r=0.28 fill=4 fill2=3 angle=-45 mat=1 csg=smooth_union csg_target=core csg_k=0.26
N carve_base z=0.1 type=sdf_circle tx=0.0 ty=-0.34 r=0.18 fill=0 mat=0 visible=0.0
N pedestal z=0.45 type=sdf_rbox tx=0.0 ty=-0.46 w=1.05 h=0.22 corner=0.08 fill=4 fill2=1 angle=-90 mat=2 csg=subtract csg_target=carve_base
N ring_accent z=0.6 type=sdf_star tx=0.0 ty=0.58 r=0.12 inner=0.48 points=5 fill=5 mat=3
""",
}
