"""Minimal HUD rendered with PIL into textures (zero GUI dependencies).

Elements, all alpha-blended over the final frame:
  * an info panel (top-left): FPS, parameters, key help
  * a "Hide UI" button (top-right) -- clicking it (or pressing H) hides
    every overlay; clicking the same corner region (or H) brings it back
  * documentary-style hover callouts ("explain mode"): a dot locks onto
    the feature under the cursor, a leader line sweeps out, and the
    feature's name, description and equation are revealed.
"""
from PIL import Image, ImageDraw, ImageFont

_VERT = """
#version 330
uniform vec4 u_rect;   // x, y, w, h in pixels (origin top-left)
uniform vec2 u_screen;
out vec2 v_uv;
void main() {
    vec2 corner = vec2(float(gl_VertexID & 1), float((gl_VertexID >> 1) & 1));
    v_uv = corner;
    vec2 px = u_rect.xy + corner * u_rect.zw;
    vec2 ndc = vec2(px.x / u_screen.x * 2.0 - 1.0,
                    1.0 - px.y / u_screen.y * 2.0);
    gl_Position = vec4(ndc, 0.0, 1.0);
}
"""

_FRAG = """
#version 330
uniform sampler2D u_tex;
uniform float u_reveal;     // 1 = fully visible; wipe for callout animation
uniform float u_wipe_flip;  // 1 = wipe right-to-left
uniform float u_alpha;
in vec2 v_uv;
out vec4 fragColor;
void main() {
    vec4 c = texture(u_tex, v_uv);
    float t = u_wipe_flip > 0.5 ? 1.0 - v_uv.x : v_uv.x;
    c.a *= 1.0 - smoothstep(u_reveal - 0.06, u_reveal, t);
    c.a *= u_alpha;
    fragColor = c;
}
"""

BTN_W, BTN_H, MARGIN = 118, 34, 14

# explain-mode feature catalogue: id -> (title, description lines, equation)
FEATURES = {
    1: ("EVENT HORIZON",
        ["The boundary of no return. Inside it, every path",
         "leads inward - not even light can escape."],
        "r_s = 2GM/c²   (shadow ≈ 2.6 r_s wide)"),
    2: ("PHOTON RING",
        ["Light orbiting at the photon sphere, circling the",
         "black hole - often several times - before escaping."],
        "r_ph = 1.5 r_s ,   b_crit = (3√3/2) r_s"),
    3: ("ACCRETION DISK",
        ["Plasma spiraling inward, heated by friction.",
         "Its color traces the local blackbody temperature."],
        "T(r) ~ r^(-3/4)   (Shakura–Sunyaev)"),
    4: ("DOPPLER BEAMING",
        ["This side of the disk races toward you at half the",
         "speed of light - boosted brighter and bluer."],
        "I_obs = δ⁴ I_em ,   δ = 1/[γ(1−β cosθ)]"),
    5: ("LENSED DISK IMAGE",
        ["The far side of the disk, behind the black hole:",
         "its light is bent over the poles into view."],
        "α = 4GM/(c²b)"),
    6: ("GRAVITATIONAL LENSING",
        ["Curved spacetime deflects starlight, warping and",
         "duplicating the sky into an Einstein ring."],
        "α = 4GM/(c²b)"),
    7: ("MILKY WAY",
        ["The galactic plane - a real 360° panorama.",
         "Every streak near the hole is displaced starlight."],
        "Image: ESO / S. Brunier"),
}


def _load_font(size, names=("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf")):
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


class Callout:
    """Animated documentary annotation. Textures cached per (id, fx, fy)."""

    STABLE_TIME = 0.18      # hover must rest this long before locking on
    REVEAL_IN = 0.45        # seconds for the wipe-in
    REVEAL_OUT = 0.16       # seconds for the retract

    def __init__(self, ctx, to_texture):
        self.ctx = ctx
        self._to_texture = to_texture
        self.font_title = _load_font(17, ("segoeuib.ttf", "arialbd.ttf",
                                          "DejaVuSans-Bold.ttf"))
        self.font_desc = _load_font(14)
        self.font_eq = _load_font(14, ("segoeuii.ttf", "ariali.ttf",
                                       "DejaVuSans-Oblique.ttf",
                                       "DejaVuSans.ttf"))
        self._cache = {}    # (fid, fx, fy) -> (tex, (w,h), (dot_x,dot_y))
        self.shown_id = 0   # feature currently displayed
        self.hover_id = 0
        self._pend_id = 0
        self._pend_t = 0.0
        self.reveal = 0.0
        self.anchor = (0, 0)

    # ---- texture building --------------------------------------------------
    def _shadow_text(self, d, xy, text, font, fill):
        x, y = xy
        d.text((x + 1, y + 1), text, font=font, fill=(0, 0, 0, 170))
        d.text((x, y), text, font=font, fill=fill)

    def _tracked_text(self, d, xy, text, font, fill, tracking=2.0):
        x, y = xy
        for ch in text:
            self._shadow_text(d, (x, y), ch, font, fill)
            x += d.textlength(ch, font=font) + tracking

    def _build(self, fid, fx, fy):
        title, desc, eq = FEATURES[fid]
        meas = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
        title_w = sum(meas.textlength(c, font=self.font_title) + 2.0
                      for c in title)
        widths = [meas.textlength(t, font=self.font_desc) for t in desc]
        widths.append(meas.textlength(eq, font=self.font_eq))
        maxw = int(max(title_w, *widths))

        pad, title_h, diag, line_h = 8, 26, 32, 19
        n_lines = len(desc) + 1
        text_h = 8 + n_lines * line_h
        if fy > 0:   # callout extends upward: dot at the bottom
            y_line = pad + title_h
            dot_y = y_line + diag
            H = max(dot_y + 12, y_line + text_h + pad)
        else:        # extends downward: dot at the top
            dot_y = 8
            y_line = dot_y + diag
            H = y_line + text_h + pad
        W = 48 + maxw + 14

        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        line_col = (235, 242, 255, 225)
        accent = (140, 190, 255, 235)

        if fx > 0:
            dot = (10, dot_y)
            elbow = (42, y_line)
            line_end = (42 + 12 + maxw, y_line)
            tx = 50
        else:
            dot = (W - 10, dot_y)
            elbow = (W - 42, y_line)
            line_end = (W - 42 - 12 - maxw, y_line)
            tx = W - 50 - maxw

        # dot with halo ring
        d.ellipse([dot[0] - 8, dot[1] - 8, dot[0] + 8, dot[1] + 8],
                  outline=accent, width=2)
        d.ellipse([dot[0] - 3, dot[1] - 3, dot[0] + 3, dot[1] + 3],
                  fill=line_col)
        # leader: diagonal then horizontal underline
        d.line([dot, elbow], fill=line_col, width=2)
        d.line([elbow, line_end], fill=line_col, width=2)

        self._tracked_text(d, (tx, y_line - title_h + 2), title,
                           self.font_title, (245, 248, 255, 245))
        y = y_line + 8
        for t in desc:
            self._shadow_text(d, (tx, y), t, self.font_desc,
                              (205, 214, 230, 225))
            y += line_h
        self._shadow_text(d, (tx, y), eq, self.font_eq, accent)

        return self._to_texture(img), (W, H), dot

    def _get(self, fid, fx, fy):
        key = (fid, fx, fy)
        if key not in self._cache:
            self._cache[key] = self._build(fid, fx, fy)
        return self._cache[key]

    # ---- animation state ----------------------------------------------------
    def update(self, dt, hover_id, mouse, screen_w, screen_h):
        self.hover_id = hover_id

        if hover_id != self.shown_id:
            if hover_id != self._pend_id:
                self._pend_id = hover_id
                self._pend_t = 0.0
            self._pend_t += dt
            # retract the current callout, then switch
            self.reveal = max(0.0, self.reveal - dt / self.REVEAL_OUT)
            if self.reveal <= 0.0 and self._pend_t >= self.STABLE_TIME:
                self.shown_id = hover_id
                self.anchor = mouse
        else:
            self._pend_id = hover_id
            if self.shown_id:
                self.reveal = min(1.0, self.reveal + dt / self.REVEAL_IN)
            # re-lock if the cursor wandered far within the same feature
            ax, ay = self.anchor
            if (abs(mouse[0] - ax) ** 2 + abs(mouse[1] - ay) ** 2) > 140 ** 2:
                self.anchor = mouse
                self.reveal = 0.0

    def placement(self, screen_w, screen_h):
        """Returns (tex, rect, wipe_flip) for the current state, or None."""
        if not self.shown_id or self.reveal <= 0.0:
            return None
        ax, ay = self.anchor
        # try right+up first; flip near screen edges
        fx = 1 if ax + 420 < screen_w else -1
        fy = 1 if ay - 130 > 0 else -1
        tex, (w, h), (dx, dy) = self._get(self.shown_id, fx, fy)
        rect = (float(ax - dx), float(ay - dy), float(w), float(h))
        return tex, rect, (0.0 if fx > 0 else 1.0)


class HUD:
    def __init__(self, ctx):
        self.ctx = ctx
        self.visible = True
        self.prog = ctx.program(vertex_shader=_VERT, fragment_shader=_FRAG)
        self.vao = ctx.vertex_array(self.prog, [])
        self.font = _load_font(15)
        self.font_small = _load_font(13)
        self._panel_tex = None
        self._panel_size = (0, 0)
        self._panel_key = None
        self._btn_tex = self._make_button()
        self._black_tex = self._to_texture(Image.new("RGBA", (1, 1),
                                                     (0, 0, 0, 255)))
        self.callout = Callout(ctx, self._to_texture)

    # -- textures ------------------------------------------------------------
    def _to_texture(self, img):
        tex = self.ctx.texture(img.size, 4, img.tobytes(), alignment=1)
        tex.filter = (self.ctx.NEAREST, self.ctx.NEAREST)
        return tex

    def _make_button(self):
        img = Image.new("RGBA", (BTN_W, BTN_H), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([0, 0, BTN_W - 1, BTN_H - 1], radius=8,
                            fill=(18, 22, 30, 175), outline=(140, 160, 190, 120))
        d.text((BTN_W // 2, BTN_H // 2), "Hide UI  (H)", font=self.font,
               fill=(225, 232, 245, 230), anchor="mm")
        return self._to_texture(img)

    def update_panel(self, lines):
        """Rebuild the info panel texture only when its content changes."""
        key = tuple(lines)
        if key == self._panel_key:
            return
        self._panel_key = key
        pad, lh = 12, 21
        w = 250
        h = pad * 2 + lh * len(lines)
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([0, 0, w - 1, h - 1], radius=10,
                            fill=(10, 13, 20, 150), outline=(120, 140, 170, 80))
        y = pad
        for i, line in enumerate(lines):
            font = self.font if i == 0 else self.font_small
            color = (235, 240, 250, 235) if i == 0 else (185, 196, 214, 210)
            d.text((pad, y), line, font=font, fill=color)
            y += lh
        if self._panel_tex is not None:
            self._panel_tex.release()
        self._panel_tex = self._to_texture(img)
        self._panel_size = img.size

    # -- interaction ----------------------------------------------------------
    def button_rect(self, screen_w):
        return (screen_w - BTN_W - MARGIN, MARGIN, BTN_W, BTN_H)

    def handle_click(self, x, y, screen_w):
        """Toggle on button click; when hidden the corner region still works."""
        bx, by, bw, bh = self.button_rect(screen_w)
        if bx <= x <= bx + bw and by <= y <= by + bh:
            self.visible = not self.visible
            return True
        return False

    def toggle(self):
        self.visible = not self.visible

    # -- drawing ----------------------------------------------------------------
    def _draw(self, tex, rect, screen, reveal=1.0, wipe_flip=0.0, alpha=1.0):
        tex.use(0)
        self.prog["u_tex"].value = 0
        self.prog["u_rect"].value = rect
        self.prog["u_screen"].value = screen
        self.prog["u_reveal"].value = reveal
        self.prog["u_wipe_flip"].value = wipe_flip
        self.prog["u_alpha"].value = alpha
        self.vao.render(mode=self.ctx.TRIANGLE_STRIP, vertices=4)

    def render(self, screen_w, screen_h):
        if not self.visible:
            return
        self.ctx.enable(self.ctx.BLEND)
        self.ctx.blend_func = self.ctx.SRC_ALPHA, self.ctx.ONE_MINUS_SRC_ALPHA
        screen = (float(screen_w), float(screen_h))
        if self._panel_tex is not None:
            self._draw(self._panel_tex,
                       (float(MARGIN), float(MARGIN), *map(float, self._panel_size)),
                       screen)
        self._draw(self._btn_tex, tuple(map(float, self.button_rect(screen_w))),
                   screen)
        placed = self.callout.placement(screen_w, screen_h)
        if placed is not None:
            tex, rect, flip = placed
            self._draw(tex, rect, screen,
                       reveal=self.callout.reveal, wipe_flip=flip)
        self.ctx.disable(self.ctx.BLEND)

    def render_cinema(self, screen_w, screen_h, bars, fade):
        """Letterbox bars + dip-to-black overlay for cinematic mode.
        Drawn regardless of HUD visibility (it is part of the look)."""
        if bars <= 0.003 and fade <= 0.003:
            return
        self.ctx.enable(self.ctx.BLEND)
        self.ctx.blend_func = self.ctx.SRC_ALPHA, self.ctx.ONE_MINUS_SRC_ALPHA
        screen = (float(screen_w), float(screen_h))
        if bars > 0.003:
            bh = 0.105 * screen_h * bars
            self._draw(self._black_tex, (0.0, 0.0, float(screen_w), bh), screen)
            self._draw(self._black_tex,
                       (0.0, float(screen_h) - bh, float(screen_w), bh), screen)
        if fade > 0.003:
            self._draw(self._black_tex,
                       (0.0, 0.0, float(screen_w), float(screen_h)),
                       screen, alpha=fade)
        self.ctx.disable(self.ctx.BLEND)
