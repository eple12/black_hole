#version 330

// Bloom bright-pass: keep only HDR highlights (soft knee), sampled at half res.
in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_scene;
uniform float u_threshold;

void main() {
    vec3 c = texture(u_scene, v_uv).rgb;
    float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
    float w = smoothstep(u_threshold, u_threshold * 2.0, l);
    fragColor = vec4(c * w, 1.0);
}
