#version 330

// ============================================================================
// Schwarzschild black hole -- real-time geodesic renderer.
//
// Geometric units with the Schwarzschild radius Rs = 1 (so M = 1/2):
//   event horizon  r = 1
//   photon sphere  r = 1.5
//   ISCO           r = 3
//
// Each pixel integrates the null geodesic equation in its orbital plane,
// written as a 3D ODE (Binet form generalised to vectors):
//
//   d2x/dlambda2 = -(3/2) h^2 x / r^5      with  h = |x cross v|  conserved
//
// which reproduces exact Schwarzschild photon deflection. Rays that fall
// below r = 1 are captured (black); rays that escape sample the lensed
// background panorama; equatorial-plane crossings hit the accretion disk.
//
// A second output (fragId) tags each pixel with the physical feature it
// shows, used by the host for the hover "explain mode":
//   1 event horizon (shadow)   2 photon ring        3 accretion disk
//   4 Doppler-beamed side      5 lensed far-side disk image
//   6 strong gravitational lensing (sky)             7 background sky
// ============================================================================

in vec2 v_uv;
layout(location = 0) out vec4 fragColor;
layout(location = 1) out float fragId;

uniform vec2  u_resolution;
uniform float u_time;             // disk animation time (already time-scaled)
uniform vec3  u_cam_pos;
uniform mat3  u_cam_basis;        // columns: right, up, forward
uniform float u_tan_half_fov;
uniform sampler2D u_bg;           // equirectangular milky way panorama (sRGB)
uniform float u_bg_brightness;
uniform float u_disk_brightness;

const float PI     = 3.14159265358979;
const float TWO_PI = 6.28318530717959;
const float R_IN   = 3.0;         // disk inner edge = ISCO
const float R_OUT  = 14.0;        // disk outer edge
const float R_ESC  = 44.0;        // escape radius -> sample background
const int   MAX_STEPS = 256;
const float T_PEAK = 6200.0;      // peak disk temperature (Kelvin, visual scale)

// ---------------------------------------------------------------- noise ----
float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

// value noise periodic in x with period `per` (lattice wraps), so the disk
// pattern is seamless across the atan() branch cut at phi = +-pi.
float vnoiseP(vec2 p, float per) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float x0 = mod(i.x, per), x1 = mod(i.x + 1.0, per);
    float a = hash12(vec2(x0, i.y));
    float b = hash12(vec2(x1, i.y));
    float c = hash12(vec2(x0, i.y + 1.0));
    float d = hash12(vec2(x1, i.y + 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float fbmP(vec2 p, float per) {
    float v = 0.0, a = 0.5;
    for (int i = 0; i < 5; i++) {
        v += a * vnoiseP(p, per);
        p = vec2(p.x * 2.0, p.y * 2.03 + 17.17);   // x scale exactly 2 keeps period
        per *= 2.0;
        a *= 0.5;
    }
    return v;
}

// ------------------------------------------------------------- blackbody ---
// Planckian locus fit (Tanner Helland), returns linear RGB in [0,1].
vec3 blackbody(float T) {
    T = clamp(T, 1000.0, 40000.0);
    float t = T / 100.0;
    vec3 c;
    c.r = T < 6600.0 ? 1.0 : 1.292936 * pow(t - 60.0, -0.1332047);
    c.g = T < 6600.0 ? 0.3900816 * log(t) - 0.6318414
                     : 1.129891  * pow(t - 60.0, -0.0755148);
    c.b = T >= 6600.0 ? 1.0
        : (T < 1900.0 ? 0.0 : 0.5432068 * log(t - 10.0) - 1.19625408);
    c = clamp(c, 0.0, 1.0);
    return c * c;   // approx sRGB -> linear
}

// ------------------------------------------------------------ background ---
vec3 sampleBackground(vec3 d) {
    d = normalize(d);
    vec2 uv = vec2(atan(d.z, d.x) / TWO_PI + 0.5,
                   acos(clamp(d.y, -1.0, 1.0)) / PI);
    vec3 c = texture(u_bg, uv).rgb;
    return c * c * u_bg_brightness;   // sRGB -> linear, dimmed vs the disk
}

// ------------------------------------------------------------------ disk ---
// Emission + opacity where a geodesic crosses the equatorial plane.
// Includes: Shakura-Sunyaev temperature profile, Keplerian orbital motion,
// special-relativistic Doppler beaming, gravitational redshift, and
// differentially-rotating turbulence with trailing spiral arms, inward
// accretion drift and slow brightening "hot spots".
vec4 diskEmission(vec3 pos, vec3 photonDir, out float gOut) {
    gOut = 1.0;
    float r = length(pos);
    if (r < R_IN || r > R_OUT) return vec4(0.0);

    // --- relativistic factors -------------------------------------------
    // Local orbital speed of a circular Schwarzschild orbit (Rs = 1):
    //   v = 1 / sqrt(2 (r - 1)),  v = 0.5 at the ISCO.
    float v_orb = min(1.0 / sqrt(2.0 * max(r - 1.0, 0.05)), 0.99);
    vec3 tangent = normalize(vec3(-pos.z, 0.0, pos.x));   // orbit direction
    // Photon travels from the disk toward the camera along -photonDir.
    float mu    = dot(tangent, -normalize(photonDir));
    float gam   = 1.0 / sqrt(1.0 - v_orb * v_orb);
    float dopp  = 1.0 / (gam * (1.0 - v_orb * mu));        // Doppler factor
    float grav  = sqrt(max(1.0 - 1.0 / r, 0.0));           // grav. redshift
    float g     = dopp * grav;                             // total shift
    gOut = dopp;

    // --- temperature: Shakura-Sunyaev  T ~ r^(-3/4) (1 - sqrt(r_in/r))^(1/4)
    float x  = r / R_IN;
    float f  = pow(x, -0.75) * pow(max(1.0 - inversesqrt(x), 0.0), 0.25);
    float Tem = T_PEAK * f / 0.488;        // normalised so the peak = T_PEAK
    float Tobs = Tem * g;

    // --- turbulence -------------------------------------------------------
    // Pattern coordinate co-rotates with the (visually scaled) Keplerian
    // angular velocity; differential rotation shears it into trailing
    // spirals over time, seeded by a static logarithmic twist.
    float phi   = atan(pos.z, pos.x);
    float omega = 1.5 / pow(r, 1.5);
    float s     = phi - omega * u_time + 2.2 * log(r / R_IN);

    // periodic-in-phi fbm: no seam at the atan branch cut
    float n1  = fbmP(vec2(s / TWO_PI * 10.0,       r * 3.0),                10.0);
    float n2  = fbmP(vec2(s / TWO_PI * 26.0 + 7.3, r * 7.0 + 0.55 * u_time), 26.0);
    float hot = fbmP(vec2(s / TWO_PI * 6.0  + 3.1, r * 1.4 + 0.18 * u_time),  6.0);

    float turb = 0.45 + 1.0 * (n1 - 0.5) + 0.5 * (n2 - 0.5);
    turb *= 0.75 + 0.85 * smoothstep(0.5, 0.85, hot);   // slow-moving hot spots
    turb = max(turb, 0.03);

    // --- density / opacity profile ---------------------------------------
    float dens = pow(clamp((R_OUT - r) / (R_OUT - R_IN), 0.0, 1.0), 2.0);
    dens *= smoothstep(0.0, 0.45, r - R_IN);
    dens *= turb;

    // --- observed intensity ----------------------------------------------
    // I_obs / I_em = g^4 (bolometric); I_em ~ T_em^4. Mildly compressed
    // exponents keep the outer disk visible while preserving the asymmetry.
    float inten = pow(max(Tobs, 0.0) / T_PEAK, 2.5) * g * g;
    vec3 col = blackbody(Tobs) * inten * dens * u_disk_brightness * 1.5;

    float alpha = clamp(dens * 1.2, 0.0, 1.0);
    return vec4(col, alpha);
}

// -------------------------------------------------------------- geodesic ---
vec3 accel(vec3 p, float h2) {
    float r2 = dot(p, p);
    return -1.5 * h2 * p / (r2 * r2 * sqrt(r2));
}

void main() {
    // camera ray
    float aspect = u_resolution.x / u_resolution.y;
    vec2 ndc = v_uv * 2.0 - 1.0;
    vec3 dir = normalize(u_cam_basis * vec3(ndc.x * aspect * u_tan_half_fov,
                                            ndc.y * u_tan_half_fov,
                                            1.0));

    vec3 p = u_cam_pos;
    vec3 v = dir;
    vec3 Lv = cross(p, v);
    float h2 = dot(Lv, Lv);

    vec3 col = vec3(0.0);
    float T = 1.0;            // transmittance
    bool escaped = false;
    vec3 escDir = dir;

    // feature tracking for the explain-mode ID buffer
    int   nearSteps = 0;      // steps spent near the photon sphere
    bool  gotHit    = false;  // first significant disk contribution
    float hitDopp   = 0.0;
    bool  hitFar    = false;

    for (int i = 0; i < MAX_STEPS; i++) {
        float r = length(p);

        if (r < 1.0) break;                                // captured
        if (r > R_ESC && dot(p, v) > 0.0) {                // escaped
            escaped = true;
            escDir = v;
            break;
        }
        if (r < 2.2) nearSteps++;

        // adaptive step: fine near the photon sphere, coarse far away
        float dt = clamp(0.08 * (r - 1.0), 0.015, 1.2);

        // RK4 on the state (p, v)
        vec3 a1 = accel(p, h2);
        vec3 p2 = p + 0.5 * dt * v;
        vec3 v2 = v + 0.5 * dt * a1;
        vec3 a2 = accel(p2, h2);
        vec3 p3 = p + 0.5 * dt * v2;
        vec3 v3 = v + 0.5 * dt * a2;
        vec3 a3 = accel(p3, h2);
        vec3 p4 = p + dt * v3;
        vec3 v4 = v + dt * a3;
        vec3 a4 = accel(p4, h2);

        vec3 np = p + dt * (v + 2.0 * v2 + 2.0 * v3 + v4) / 6.0;
        vec3 nv = v + dt * (a1 + 2.0 * a2 + 2.0 * a3 + a4) / 6.0;

        // equatorial plane crossing -> accretion disk
        if (p.y * np.y < 0.0) {
            float s = p.y / (p.y - np.y);
            vec3 hit = mix(p, np, s);
            float gHit;
            vec4 e = diskEmission(hit, normalize(nv), gHit);
            col += T * e.rgb;
            if (!gotHit && T * e.a > 0.15) {
                gotHit  = true;
                hitDopp = gHit;
                hitFar  = dot(hit, u_cam_basis[2]) > 0.0;
            }
            T *= 1.0 - e.a;
            if (T < 0.02) break;
        }

        p = np;
        v = nv;
    }
    // rays still orbiting after MAX_STEPS are treated as captured (photon ring)

    if (escaped) col += T * sampleBackground(escDir);

    // ------- feature classification for explain mode ----------------------
    float id;
    float diskAcc = 1.0 - T;
    if (gotHit && diskAcc > 0.4) {
        if (hitFar)              id = 5.0;   // lensed far-side disk image
        else if (hitDopp > 1.16) id = 4.0;   // Doppler-beamed approaching side
        else                     id = 3.0;   // accretion disk
    } else if (!escaped) {
        id = (nearSteps > 45) ? 2.0 : 1.0;   // photon ring : event horizon
    } else {
        float defl = acos(clamp(dot(dir, normalize(escDir)), -1.0, 1.0));
        id = (defl > 0.30) ? 6.0 : 7.0;      // strong lensing : plain sky
    }

    fragColor = vec4(col, 1.0);
    fragId = id;
}
