"""Minimal HUD rendered with PIL into textures (zero GUI dependencies).

Two elements, both alpha-blended over the final frame:
  * an info panel (top-left): FPS, parameters, key help
  * a "Hide UI" button (top-right) — clicking it (or pressing H) hides
    every overlay; clicking the same corner region (or H) brings it back.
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
in vec2 v_uv;
out vec4 fragColor;
void main() { fragColor = texture(u_tex, v_uv); }
"""

BTN_W, BTN_H, MARGIN = 118, 34, 14


def _load_font(size):
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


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
    def _draw(self, tex, rect, screen):
        tex.use(0)
        self.prog["u_tex"].value = 0
        self.prog["u_rect"].value = rect
        self.prog["u_screen"].value = screen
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
        self.ctx.disable(self.ctx.BLEND)
