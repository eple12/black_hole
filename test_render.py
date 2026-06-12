"""Offscreen single-frame render for verification (no window needed).

Usage: python test_render.py [out.png] [pitch_deg] [dist] [time]
"""
import math
import sys
from pathlib import Path

import moderngl
import numpy as np
from PIL import Image

import assets
from camera import OrbitCamera

ROOT = Path(__file__).parent
W, H = 1280, 720


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "frame.png"
    pitch = float(sys.argv[2]) if len(sys.argv) > 2 else 8.0
    dist = float(sys.argv[3]) if len(sys.argv) > 3 else 16.0
    sim_time = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0

    ctx = moderngl.create_context(standalone=True, require=330)
    vs = (ROOT / "shaders/fullscreen.vert").read_text(encoding="utf-8")

    def prog(frag):
        frag_src = (ROOT / f"shaders/{frag}").read_text(encoding="utf-8")
        return ctx.program(vertex_shader=vs, fragment_shader=frag_src)

    scene_p = prog("blackhole.frag")
    comp_p = prog("composite.frag")

    img = assets.get_background()
    bg = ctx.texture(img.size, 3, img.tobytes(), alignment=1)
    bg.build_mipmaps()
    bg.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
    bg.repeat_x, bg.repeat_y = True, False

    cam = OrbitCamera()
    cam.pitch = cam.t_pitch = math.radians(pitch)
    cam.dist = cam.t_dist = dist

    hdr = ctx.texture((W, H), 4, dtype="f2")
    id_tex = ctx.texture((W, H), 1, dtype="f2")
    hdr_fbo = ctx.framebuffer([hdr, id_tex])
    ldr = ctx.texture((W, H), 4)
    ldr_fbo = ctx.framebuffer([ldr])
    black = ctx.texture((1, 1), 4, b"\x00" * 4)

    pos, basis = cam.basis()
    hdr_fbo.use()
    ctx.viewport = (0, 0, W, H)
    scene_p["u_resolution"].value = (float(W), float(H))
    scene_p["u_time"].value = sim_time
    scene_p["u_cam_pos"].value = tuple(map(float, pos))
    scene_p["u_cam_basis"].write(basis)
    scene_p["u_tan_half_fov"].value = cam.tan_half_fov()
    scene_p["u_bg_brightness"].value = 0.55
    scene_p["u_disk_brightness"].value = 1.0
    bg.use(0)
    scene_p["u_bg"].value = 0
    ctx.vertex_array(scene_p, []).render(mode=moderngl.TRIANGLES, vertices=3)

    ldr_fbo.use()
    hdr.use(0)
    black.use(1)
    comp_p["u_scene"].value = 0
    comp_p["u_bloom"].value = 1
    comp_p["u_exposure"].value = 1.0
    comp_p["u_bloom_strength"].value = 0.0
    ctx.vertex_array(comp_p, []).render(mode=moderngl.TRIANGLES, vertices=3)

    data = ldr_fbo.read(components=3)
    frame = Image.frombytes("RGB", (W, H), data).transpose(Image.FLIP_TOP_BOTTOM)
    frame.save(out)
    arr = np.asarray(frame, dtype=np.float32) / 255.0
    print(f"saved {out}  mean luminance={arr.mean():.4f}  max={arr.max():.3f}")

    # feature-ID map (explain mode debug): distinct gray per id + histogram
    ids = np.frombuffer(hdr_fbo.read(components=1, attachment=1, dtype="f2"),
                        "<f2").reshape(H, W)[::-1].round().astype(np.uint8)
    Image.fromarray(ids * 36, "L").save(Path(out).stem + "_ids.png")
    uniq, counts = np.unique(ids, return_counts=True)
    print("  feature ids:", {int(u): int(c) for u, c in zip(uniq, counts)})


if __name__ == "__main__":
    main()
