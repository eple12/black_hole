"""GPU benchmark of the geodesic scene pass (no window).

Renders the expensive pass repeatedly at 1280x720 for several camera
setups and reports ms/frame. Usage: python bench.py [n_frames]
"""
import math
import sys
import time
from pathlib import Path

import moderngl

import assets
from camera import OrbitCamera

ROOT = Path(__file__).parent
W, H = 1280, 720

CASES = [
    ("standard  (pitch 8,  dist 14)", 8.0, 14.0),
    ("edge-on   (pitch 2.5, dist 8.5)", 2.5, 8.5),
    ("far       (pitch 12, dist 30)", 12.0, 30.0),
    ("close-up  (pitch 7,  dist 4.4)", 7.0, 4.4),
]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    ctx = moderngl.create_context(standalone=True, require=330)
    vs = (ROOT / "shaders/fullscreen.vert").read_text(encoding="utf-8")
    fs = (ROOT / "shaders/blackhole.frag").read_text(encoding="utf-8")
    prog = ctx.program(vertex_shader=vs, fragment_shader=fs)
    vao = ctx.vertex_array(prog, [])

    img = assets.get_background()
    bg = ctx.texture(img.size, 3, img.tobytes(), alignment=1)
    bg.build_mipmaps()
    bg.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
    bg.repeat_x, bg.repeat_y = True, False

    hdr = ctx.texture((W, H), 4, dtype="f2")
    id_tex = ctx.texture((W, H), 1, dtype="f2")
    fbo = ctx.framebuffer([hdr, id_tex])
    fbo.use()
    ctx.viewport = (0, 0, W, H)

    prog["u_resolution"].value = (float(W), float(H))
    prog["u_bg_brightness"].value = 0.55
    prog["u_disk_brightness"].value = 1.0
    bg.use(0)
    prog["u_bg"].value = 0

    cam = OrbitCamera()
    total = 0.0
    for name, pitch, dist in CASES:
        cam.pitch = cam.t_pitch = math.radians(pitch)
        cam.dist = cam.t_dist = dist
        pos, basis = cam.basis()
        prog["u_cam_pos"].value = tuple(map(float, pos))
        prog["u_cam_basis"].write(basis)
        prog["u_tan_half_fov"].value = cam.tan_half_fov()

        # warmup
        for i in range(3):
            prog["u_time"].value = i * 0.3
            vao.render(mode=moderngl.TRIANGLES, vertices=3)
        ctx.finish()

        t0 = time.perf_counter()
        for i in range(n):
            prog["u_time"].value = 10.0 + i * 0.05
            vao.render(mode=moderngl.TRIANGLES, vertices=3)
        ctx.finish()
        ms = (time.perf_counter() - t0) / n * 1000.0
        total += ms
        print(f"{name}: {ms:7.2f} ms/frame  ({1000.0/ms:5.1f} fps)")
    print(f"average: {total/len(CASES):7.2f} ms/frame")


if __name__ == "__main__":
    main()
