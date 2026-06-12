"""Real-time Schwarzschild black hole renderer.

GPU geodesic ray-marching (GLSL) of a black hole in deep space:
gravitational lensing of the Milky Way, photon ring, accretion disk with
blackbody color, Doppler beaming and gravitational redshift, HDR bloom.

Controls
  drag          orbit camera          wheel        zoom
  H / button    hide or show all UI   Space        auto-orbit on/off
  Up / Down     exposure              Left / Right disk time scale
  B             bloom on/off          R            render scale 1.0/0.75/0.5
  F             fullscreen            Esc          quit
"""
from pathlib import Path

import moderngl
import moderngl_window as mglw

import assets
from camera import OrbitCamera
from hud import HUD


class BlackHoleApp(mglw.WindowConfig):
    title = "Black Hole — Schwarzschild Geodesic Renderer"
    gl_version = (3, 3)
    window_size = (1280, 720)
    aspect_ratio = None
    resizable = True
    resource_dir = Path(__file__).parent
    vsync = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        ctx = self.ctx

        # shader programs
        self.scene_prog = self.load_program(
            vertex_shader="shaders/fullscreen.vert",
            fragment_shader="shaders/blackhole.frag")
        self.bright_prog = self.load_program(
            vertex_shader="shaders/fullscreen.vert",
            fragment_shader="shaders/bright.frag")
        self.blur_prog = self.load_program(
            vertex_shader="shaders/fullscreen.vert",
            fragment_shader="shaders/blur.frag")
        self.comp_prog = self.load_program(
            vertex_shader="shaders/fullscreen.vert",
            fragment_shader="shaders/composite.frag")
        self.fs_scene = ctx.vertex_array(self.scene_prog, [])
        self.fs_bright = ctx.vertex_array(self.bright_prog, [])
        self.fs_blur = ctx.vertex_array(self.blur_prog, [])
        self.fs_comp = ctx.vertex_array(self.comp_prog, [])

        # background panorama
        img = assets.get_background()
        self.bg_tex = ctx.texture(img.size, 3, img.tobytes(), alignment=1)
        self.bg_tex.build_mipmaps()
        self.bg_tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.bg_tex.anisotropy = 8.0
        self.bg_tex.repeat_x = True
        self.bg_tex.repeat_y = False

        # state
        self.camera = OrbitCamera()
        self.hud = HUD(ctx)
        self.exposure = 1.0
        self.time_scale = 1.0
        self.sim_time = 0.0
        self.bloom_on = True
        self.auto_orbit = True
        self.render_scale = 1.0
        self._scales = [1.0, 0.75, 0.5]
        self.fps = 0.0
        self._fps_acc = 0.0
        self._fps_n = 0
        self._fps_timer = 0.0

        self._fbos = {}
        self._build_fbos()

    # ------------------------------------------------------------ FBOs ----
    def _build_fbos(self):
        for tex, fbo in self._fbos.values():
            fbo.release()
            tex.release()
        self._fbos = {}
        w, h = self.wnd.buffer_size
        sw = max(int(w * self.render_scale), 64)
        sh = max(int(h * self.render_scale), 36)
        bw, bh = max(sw // 2, 32), max(sh // 2, 18)

        def make(name, size):
            tex = self.ctx.texture(size, 4, dtype="f2")
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = tex.repeat_y = False
            self._fbos[name] = (tex, self.ctx.framebuffer([tex]))

        make("scene", (sw, sh))
        make("bloom_a", (bw, bh))
        make("bloom_b", (bw, bh))
        self._scene_size = (sw, sh)
        self._bloom_size = (bw, bh)

    def on_resize(self, width, height):
        self._build_fbos()

    # ----------------------------------------------------------- render ----
    def on_render(self, time, frame_time):
        dt = min(frame_time, 0.1)
        self.sim_time += dt * self.time_scale
        if self.auto_orbit:
            self.camera.auto_orbit(dt)
        self.camera.update(dt)

        # FPS (EMA over 0.5 s windows)
        self._fps_acc += frame_time
        self._fps_n += 1
        self._fps_timer += frame_time
        if self._fps_timer >= 0.5 and self._fps_acc > 0:
            self.fps = self._fps_n / self._fps_acc
            self._fps_acc = self._fps_n = 0
            self._fps_timer = 0.0

        # 1) geodesic scene -> HDR
        scene_tex, scene_fbo = self._fbos["scene"]
        scene_fbo.use()
        self.ctx.viewport = (0, 0, *self._scene_size)
        pos, basis = self.camera.basis()
        p = self.scene_prog
        p["u_resolution"].value = tuple(map(float, self._scene_size))
        p["u_time"].value = self.sim_time
        p["u_cam_pos"].value = tuple(map(float, pos))
        p["u_cam_basis"].write(basis)
        p["u_tan_half_fov"].value = self.camera.tan_half_fov()
        p["u_bg_brightness"].value = 0.55
        p["u_disk_brightness"].value = 1.0
        self.bg_tex.use(0)
        p["u_bg"].value = 0
        self.fs_scene.render(mode=moderngl.TRIANGLES, vertices=3)

        # 2) bloom: bright-pass -> 2x separable gaussian ping-pong
        bloom_a, fbo_a = self._fbos["bloom_a"]
        bloom_b, fbo_b = self._fbos["bloom_b"]
        if self.bloom_on:
            self.ctx.viewport = (0, 0, *self._bloom_size)
            fbo_a.use()
            scene_tex.use(0)
            self.bright_prog["u_scene"].value = 0
            self.bright_prog["u_threshold"].value = 1.0
            self.fs_bright.render(mode=moderngl.TRIANGLES, vertices=3)
            tx, ty = 1.0 / self._bloom_size[0], 1.0 / self._bloom_size[1]
            for _ in range(2):
                fbo_b.use()
                bloom_a.use(0)
                self.blur_prog["u_tex"].value = 0
                self.blur_prog["u_dir"].value = (tx, 0.0)
                self.fs_blur.render(mode=moderngl.TRIANGLES, vertices=3)
                fbo_a.use()
                bloom_b.use(0)
                self.blur_prog["u_dir"].value = (0.0, ty)
                self.fs_blur.render(mode=moderngl.TRIANGLES, vertices=3)
        else:
            fbo_a.use()
            self.ctx.clear(0.0, 0.0, 0.0, 1.0)

        # 3) composite -> screen
        self.wnd.use()
        self.ctx.viewport = (0, 0, *self.wnd.buffer_size)
        scene_tex.use(0)
        bloom_a.use(1)
        self.comp_prog["u_scene"].value = 0
        self.comp_prog["u_bloom"].value = 1
        self.comp_prog["u_exposure"].value = self.exposure
        self.comp_prog["u_bloom_strength"].value = 0.8 if self.bloom_on else 0.0
        self.fs_comp.render(mode=moderngl.TRIANGLES, vertices=3)

        # 4) HUD overlay
        if self.hud.visible:
            self.hud.update_panel([
                f"FPS {self.fps:5.1f}   scale {self.render_scale:.2f}",
                f"exposure   {self.exposure:.2f}   (Up/Down)",
                f"time scale {self.time_scale:.2f}   (Left/Right)",
                f"bloom {'on ' if self.bloom_on else 'off'} (B)   "
                f"orbit {'on' if self.auto_orbit else 'off'} (Space)",
                "drag rotate   wheel zoom",
                "R res scale   F fullscreen   Esc quit",
            ])
        w, h = self.wnd.size
        self.hud.render(w, h)

    # ------------------------------------------------------------ input ----
    def on_key_event(self, key, action, modifiers):
        keys = self.wnd.keys
        if action != keys.ACTION_PRESS:
            return
        if key == keys.H:
            self.hud.toggle()
        elif key == keys.SPACE:
            self.auto_orbit = not self.auto_orbit
        elif key == keys.UP:
            self.exposure = min(self.exposure * 1.25, 16.0)
        elif key == keys.DOWN:
            self.exposure = max(self.exposure / 1.25, 0.05)
        elif key == keys.RIGHT:
            self.time_scale = min(self.time_scale * 1.5, 32.0)
        elif key == keys.LEFT:
            self.time_scale = max(self.time_scale / 1.5, 0.05)
        elif key == keys.B:
            self.bloom_on = not self.bloom_on
        elif key == keys.R:
            i = self._scales.index(self.render_scale)
            self.render_scale = self._scales[(i + 1) % len(self._scales)]
            self._build_fbos()
        elif key == keys.F:
            try:
                self.wnd.fullscreen = not self.wnd.fullscreen
            except Exception:
                pass

    def on_mouse_drag_event(self, x, y, dx, dy):
        self.auto_orbit = False
        self.camera.rotate(dx, dy)

    def on_mouse_scroll_event(self, x_offset, y_offset):
        self.camera.zoom(y_offset)

    def on_mouse_press_event(self, x, y, button):
        if button == 1:
            self.hud.handle_click(x, y, self.wnd.size[0])


if __name__ == "__main__":
    mglw.run_window_config(BlackHoleApp, args=["--window", "pyglet"])
