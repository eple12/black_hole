#version 330

// Final pass: HDR scene + bloom -> exposure -> ACES tonemap -> sRGB + dither.
in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_scene;
uniform sampler2D u_bloom;
uniform float u_exposure;
uniform float u_bloom_strength;

vec3 aces(vec3 x) {
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

void main() {
    vec3 hdr = texture(u_scene, v_uv).rgb
             + texture(u_bloom, v_uv).rgb * u_bloom_strength;
    hdr *= u_exposure;

    vec3 c = aces(hdr);
    c = pow(c, vec3(1.0 / 2.2));

    // triangular dither to suppress banding in the dark sky
    c += (hash12(gl_FragCoord.xy) - 0.5) / 255.0;

    fragColor = vec4(c, 1.0);
}
