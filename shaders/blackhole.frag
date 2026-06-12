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
const float R_ESC  = 28.0;        // escape radius -> sample background
const int   MAX_STEPS = 320;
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

float fbmP(vec2 p, float per, int octaves) {
    float v = 0.0, a = 0.5;
    for (int i = 0; i < octaves; i++) {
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
// Volumetric accretion disk: a flared slab around the equatorial plane.
// Includes: Shakura-Sunyaev temperature profile, Keplerian orbital motion,
// special-relativistic Doppler beaming, gravitational redshift, and
// differentially-rotating turbulence with trailing spiral arms, inward
// accretion drift and slow brightening "hot spots".

// scale height: thin at the ISCO, puffing up toward the outer edge
float diskHeight(float rc) {
    float t = clamp((rc - R_IN) / (R_OUT - R_IN), 0.0, 1.0);
    return 0.12 + 0.55 * pow(t, 1.6);
}
const float H_MAX = 0.7;   // bounding half-thickness for the fine-step zone

// One volumetric sample: returns rgb = source emission, a = optical depth
// of this step (source-function integration happens in the marcher).
vec4 diskVolume(vec3 pos, vec3 photonDir, float dt, out float gOut) {
    gOut = 1.0;
    float rc = length(pos.xz);          // cylindrical (orbit) radius
    if (rc < R_IN - 0.3 || rc > R_OUT) return vec4(0.0);

    float H = diskHeight(rc);
    float vert = exp(-3.0 * pos.y * pos.y / (H * H));
    if (vert < 0.004) return vec4(0.0);

    // radial density profile first: skip all noise evaluation where even
    // a maximal turbulence factor (~2.6) could not contribute visibly
    float prof = pow(clamp((R_OUT - rc) / (R_OUT - R_IN), 0.0, 1.0), 2.0);
    prof *= smoothstep(0.0, 0.45, rc - R_IN);
    if (prof * vert * 2.6 < 0.003) return vec4(0.0);

    // --- relativistic factors -------------------------------------------
    // Local orbital speed of a circular Schwarzschild orbit (Rs = 1):
    //   v = 1 / sqrt(2 (r - 1)),  v = 0.5 at the ISCO.
    float v_orb = min(1.0 / sqrt(2.0 * max(rc - 1.0, 0.05)), 0.99);
    vec3 tangent = normalize(vec3(-pos.z, 0.0, pos.x));   // orbit direction
    // Photon travels from the disk toward the camera along -photonDir.
    float mu    = dot(tangent, -normalize(photonDir));
    float gam   = 1.0 / sqrt(1.0 - v_orb * v_orb);
    float dopp  = 1.0 / (gam * (1.0 - v_orb * mu));        // Doppler factor
    float grav  = sqrt(max(1.0 - 1.0 / rc, 0.0));          // grav. redshift
    float g     = dopp * grav;                             // total shift
    gOut = dopp;

    // --- temperature: Shakura-Sunyaev  T ~ r^(-3/4) (1 - sqrt(r_in/r))^(1/4)
    float x  = rc / R_IN;
    float f  = pow(max(x, 0.9), -0.75)
             * pow(max(1.0 - inversesqrt(max(x, 0.9)), 0.0), 0.25);
    float Tem = T_PEAK * f / 0.488;        // normalised so the peak = T_PEAK
    float Tobs = Tem * g;

    // --- turbulence -------------------------------------------------------
    // Pattern coordinate co-rotates with the (visually scaled) Keplerian
    // angular velocity; differential rotation shears it into trailing
    // spirals over time, seeded by a static logarithmic twist.
    float phi   = atan(pos.z, pos.x);
    float omega = 1.5 / pow(rc, 1.5);
    float s     = phi - omega * u_time + 2.2 * log(rc / R_IN);

    // periodic-in-phi fbm: no seam at the atan branch cut. Octave counts
    // match each layer's visible scale (large structures need fewer).
    float n1  = fbmP(vec2(s / TWO_PI * 10.0,       rc * 3.0),                10.0, 5);
    float n2  = fbmP(vec2(s / TWO_PI * 26.0 + 7.3, rc * 7.0 + 0.55 * u_time), 26.0, 4);
    float hot = fbmP(vec2(s / TWO_PI * 6.0  + 3.1, rc * 1.4 + 0.18 * u_time),  6.0, 3);

    float turb = 0.45 + 1.0 * (n1 - 0.5) + 0.5 * (n2 - 0.5);
    turb *= 0.75 + 0.85 * smoothstep(0.5, 0.85, hot);   // slow-moving hot spots
    turb = max(turb, 0.03);

    // --- density ------------------------------------------------------------
    float dens = prof * turb;
    float rho = dens * vert;
    if (rho < 0.002) return vec4(0.0);

    // --- observed source intensity -----------------------------------------
    // I_obs / I_em = g^4 (bolometric); I_em ~ T_em^4. Mildly compressed
    // exponents keep the outer disk visible while preserving the asymmetry.
    // Emissivity tracks the local turbulent density and fades with height,
    // so structure survives even where the disk is optically thick.
    float inten = pow(max(Tobs, 0.0) / T_PEAK, 2.5) * g * g;
    vec3 src = blackbody(Tobs) * inten * u_disk_brightness
             * (0.30 + 1.25 * turb) * (0.35 + 0.65 * vert);

    // optical depth of this step (normalised so a vertical pass through the
    // mid-plane reaches a similar opacity to the old thin-disk look)
    float tau = 2.2 * rho * dt / H;
    return vec4(src, tau);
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

    // ---- fast path: rays that never come near the hole --------------------
    // Closest approach of the straight ray. Such rays cannot reach the disk
    // (b > R_OUT + margin) and bend only weakly: apply the exact total
    // weak-field deflection (2/b + 15pi/16 b^-2), apportioned to the part
    // of the path the camera actually sees using the geodesic ODE's r^-4
    // force profile (x measured along the ray from closest approach):
    //   F(x) = x / (2 b^2 (b^2+x^2)) + atan(x/b) / (2 b^3)
    //   P(x0) = (F(inf) - F(x0)) / (2 F(inf)),  x0 = -tca
    // Validated numerically: error <= ~4 px, continuous (no seam) against
    // the marched path at the b = 18 boundary with R_ESC = 28.
    float tca = -dot(p, dir);
    vec3 qv = p + max(tca, 0.0) * dir;
    float bimp = length(qv);
    if (bimp > 18.0) {
        float b2 = bimp * bimp;
        float x0 = -tca;
        float Finf = 0.7853981634 / (b2 * bimp);
        float Fx = x0 / (2.0 * b2 * (b2 + x0 * x0))
                 + atan(x0 / bimp) / (2.0 * b2 * bimp);
        float Pfrac = (Finf - Fx) / (2.0 * Finf);
        float alpha = (2.0 / bimp + 2.9452 / b2) * Pfrac;
        vec3 bd = normalize(dir * cos(alpha) - normalize(qv) * sin(alpha));
        fragColor = vec4(sampleBackground(bd), 1.0);
        fragId = 7.0;
        return;
    }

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
        // (growing further once outside the region where bending matters),
        // and capped inside the disk slab for the volumetric integration
        float dtMax = mix(1.2, 3.0, smoothstep(16.0, 30.0, r));
        float dt = clamp(0.08 * (r - 1.0), 0.015, dtMax);
        float rc = length(p.xz);
        bool inDisk = abs(p.y) < H_MAX + 0.15
                   && rc > R_IN - 0.5 && rc < R_OUT + 0.4;
        if (inDisk) dt = min(dt, 0.13);

        // volumetric disk sample at the current point
        if (inDisk) {
            float gV;
            vec4 dv = diskVolume(p, v, dt, gV);
            if (dv.a > 0.0) {
                float absorb = 1.0 - exp(-dv.a);
                col += T * dv.rgb * absorb;
                if (!gotHit && T * absorb > 0.05) {
                    gotHit  = true;
                    hitDopp = gV;
                    hitFar  = dot(p, u_cam_basis[2]) > 0.0;
                }
                T *= 1.0 - absorb;
                if (T < 0.02) break;
            }
        }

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

        p = p + dt * (v + 2.0 * v2 + 2.0 * v3 + v4) / 6.0;
        v = v + dt * (a1 + 2.0 * a2 + 2.0 * a3 + a4) / 6.0;
    }
    // rays still orbiting after MAX_STEPS are treated as captured (photon ring)

    if (escaped) col += T * sampleBackground(escDir);

    // ------- feature classification for explain mode ----------------------
    float id;
    float diskAcc = 1.0 - T;
    if (nearSteps > 90) {
        id = 2.0;                            // wrapped around: photon ring
    } else if (gotHit && diskAcc > 0.18) {
        if (hitFar)              id = 5.0;   // lensed far-side disk image
        else if (hitDopp > 1.12) id = 4.0;   // Doppler-beamed approaching side
        else                     id = 3.0;   // accretion disk
    } else if (!escaped) {
        id = 1.0;                            // event horizon (shadow)
    } else {
        float defl = acos(clamp(dot(dir, normalize(escDir)), -1.0, 1.0));
        id = (defl > 0.55) ? 6.0 : 7.0;      // strong lensing : plain sky
    }

    fragColor = vec4(col, 1.0);
    fragId = id;
}
