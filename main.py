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
import math
import os
from pathlib import Path

import moderngl
import moderngl_window as mglw
import numpy as np

import assets
import cinema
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
        self.explain = True
        self.mouse = (0, 0)
        self.director = cinema.Director()
        self._bars = 0.0
        self._fade = 0.0
        if os.environ.get("BH_CINEMA"):     # start directly in cinematic mode
            self.auto_orbit = False
            self.director.start()

        # async hover-ID readback (PBO): collect last frame's result instead
        # of stalling the pipeline with a synchronous read
        self._id_buf = self.ctx.buffer(reserve=2)
        self._id_pending = False
        self._last_hover = 0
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
        if getattr(self, "id_tex", None) is not None:
            self.id_tex.release()
        self._fbos = {}
        w, h = self.wnd.buffer_size
        sw = max(int(w * self.render_scale), 64)
        sh = max(int(h * self.render_scale), 36)
        bw, bh = max(sw // 2, 32), max(sh // 2, 18)

        def make(name, size, extra=None):
            tex = self.ctx.texture(size, 4, dtype="f2")
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = tex.repeat_y = False
            attachments = [tex] + (extra or [])
            self._fbos[name] = (tex, self.ctx.framebuffer(attachments))

        # second attachment: per-pixel feature ID for explain mode
        self.id_tex = self.ctx.texture((sw, sh), 1, dtype="f2")
        self.id_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        make("scene", (sw, sh), extra=[self.id_tex])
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

        if self.director.active:
            yaw, pitch, dist, fov, fade = self.director.update(dt)
            c = self.camera
            c.yaw = c.t_yaw = yaw
            c.pitch = c.t_pitch = pitch
            c.dist = c.t_dist = dist
            c.fov = fov
            self._fade = fade
        else:
            self._fade = 0.0
            if self.auto_orbit:
                self.camera.auto_orbit(dt)
        self.camera.update(dt)
        target_bars = 1.0 if self.director.active else 0.0
        self._bars += (target_bars - self._bars) * min(dt * 4.0, 1.0)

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

        # 4) HUD overlay + explain-mode callout
        w, h = self.wnd.size
        if self.hud.visible:
            self.hud.update_panel([
                f"FPS {self.fps:5.1f}   scale {self.render_scale:.2f}",
                f"exposure   {self.exposure:.2f}   (Up/Down)",
                f"time scale {self.time_scale:.2f}   (Left/Right)",
                f"bloom {'on ' if self.bloom_on else 'off'} (B)   "
                f"orbit {'on' if self.auto_orbit else 'off'} (Space)",
                f"explain {'on ' if self.explain else 'off'} (E)   "
                f"cinema {'on ' if self.director.active else 'off'} (C)",
                "drag rotate   wheel zoom",
                "R res scale   F fullscreen   Esc quit",
            ])
            hover = (self._read_hover_id(scene_fbo)
                     if self.explain and not self.director.active else 0)
            self.hud.callout.update(dt, hover, self.mouse, w, h)
        self.hud.render(w, h)
        self.hud.render_cinema(w, h, self._bars, self._fade)

    def _read_hover_id(self, scene_fbo):
        """Feature ID under the cursor, read asynchronously via a PBO.
        Returns last frame's value (one frame of latency is invisible —
        the callout needs 0.18 s of hover stability anyway)."""
        if self._id_pending:
            self._last_hover = int(round(float(
                np.frombuffer(self._id_buf.read(), "<f2")[0])))
            self._id_pending = False
        mx, my = self.mouse
        w, h = self.wnd.size
        sw, sh = self._scene_size
        if w < 1 or h < 1:
            return 0
        px = min(max(int(mx / w * sw), 0), sw - 1)
        py = min(max(int(my / h * sh), 0), sh - 1)
        scene_fbo.read_into(self._id_buf, viewport=(px, sh - 1 - py, 1, 1),
                            components=1, attachment=1, dtype="f2")
        self._id_pending = True
        return self._last_hover

    # ------------------------------------------------------------ input ----
    def on_key_event(self, key, action, modifiers):
        keys = self.wnd.keys
        if action != keys.ACTION_PRESS:
            return
        if key == keys.H:
            self.hud.toggle()
        elif key == keys.E:
            self.explain = not self.explain
        elif key == keys.C:
            if self.director.active:
                self._exit_cinema()
            else:
                self.auto_orbit = False
                self.director.start()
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

    def on_mouse_position_event(self, x, y, dx, dy):
        self.mouse = (x, y)

    def _exit_cinema(self):
        """Hand control back to the user without a camera jump."""
        self.director.stop()
        c = self.camera
        c.t_yaw, c.t_pitch, c.t_dist = c.yaw, c.pitch, c.dist
        c.fov = math.radians(60.0)

    def on_mouse_drag_event(self, x, y, dx, dy):
        self.mouse = (x, y)
        if self.director.active:
            self._exit_cinema()
        self.auto_orbit = False
        self.camera.rotate(dx, dy)

    def on_mouse_scroll_event(self, x_offset, y_offset):
        if self.director.active:
            self._exit_cinema()
        self.camera.zoom(y_offset)

    def on_mouse_press_event(self, x, y, button):
        if button == 1:
            self.hud.handle_click(x, y, self.wnd.size[0])


if __name__ == "__main__":
    mglw.run_window_config(BlackHoleApp, args=["--window", "pyglet"])
