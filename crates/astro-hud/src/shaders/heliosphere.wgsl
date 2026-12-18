// ApexAstro-RS Heliosphere & Aurora Magnetosphere Live WGSL Shader
// Driven directly by live NOAA SWPC L1 (Bz, solar wind V, Kp), Nordic magnetometer |dB/dt|,
// Kongsberg seismic STA/LTA, and active NASA DSN link count.

struct HelioUniforms {
    time_solar: vec4<f32>, // (time_secs, bz_south_norm, wind_norm, kp_norm)
    earth_dsn:  vec4<f32>, // (dbdt_norm, seismo_norm, dsn_active_norm, alert_level_0_4)
    ui_state:   vec4<f32>, // (opacity, compact, pulse, hover)
    viewport:   vec4<f32>, // (width_px, height_px, 0, 0)
};

@group(0) @binding(0)
var<uniform> u: HelioUniforms;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>( 3.0,  1.0),
        vec2<f32>(-1.0,  1.0)
    );
    let p = positions[idx];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn hash21(p: vec2<f32>) -> f32 {
    var q = fract(p * vec2<f32>(123.34, 456.21));
    q += dot(q, q + 45.32);
    return fract(q.x * q.y);
}

fn noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let s = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, s.x), mix(c, d, s.x), s.y);
}

fn fbm(p_in: vec2<f32>) -> f32 {
    var p = p_in;
    var val = 0.0;
    var amp = 0.5;
    for (var i = 0; i < 4; i = i + 1) {
        val += amp * noise2(p);
        p = p * 2.05 + vec2<f32>(7.3, 13.1);
        amp *= 0.5;
    }
    return val;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let t = u.time_solar.x;
    let bz = u.time_solar.y;
    let wind = u.time_solar.z;
    let kp = u.time_solar.w;
    let dbdt = u.earth_dsn.x;
    let seismo = u.earth_dsn.y;
    let dsn = u.earth_dsn.z;
    let alert = u.earth_dsn.w;
    let opacity = u.ui_state.x;
    let pulse = u.ui_state.z;

    let aspect = u.viewport.x / max(u.viewport.y, 1.0);
    let p = vec2<f32>((in.uv.x - 0.5) * aspect, in.uv.y - 0.5);

    // Base cosmic obsidian gradient
    var col = mix(
        vec3<f32>(0.024, 0.036, 0.068),
        vec3<f32>(0.012, 0.018, 0.036),
        clamp(in.uv.y * 1.15, 0.0, 1.0)
    );

    // Subtle spacecraft telemetry coordinate grid
    let gx = abs(fract(in.uv.x * 16.0) - 0.5);
    let gy = abs(fract(in.uv.y * 8.0) - 0.5);
    let grid = smoothstep(0.475, 0.50, max(gx, gy));
    col += vec3<f32>(0.05, 0.14, 0.22) * grid * 0.22;

    // Fine background starfield
    let star_cell = floor(in.uv * vec2<f32>(90.0, 48.0));
    let star_rnd = hash21(star_cell);
    if (star_rnd > 0.972) {
        let cell_uv = fract(in.uv * vec2<f32>(90.0, 48.0)) - 0.5;
        let twink = 0.65 + 0.35 * sin(t * (1.8 + star_rnd * 4.0) + star_rnd * 60.0);
        let d_star = length(cell_uv);
        let star_glow = smoothstep(0.28, 0.02, d_star) * twink;
        col += vec3<f32>(0.72, 0.86, 1.0) * star_glow * 0.55;
    }

    // Flowing auroral magnetosphere curtains driven by solar wind & Bz/dBdt
    let activity = clamp(0.25 + bz * 0.65 + dbdt * 0.55 + kp * 0.25 + alert * 0.12, 0.15, 1.4);
    let drift_speed = 0.08 + wind * 0.22;
    let warp = fbm(vec2<f32>(in.uv.x * 3.4 - t * drift_speed, in.uv.y * 2.2 + t * 0.04));
    let ribbon_y = 0.34 + 0.14 * sin(in.uv.x * 5.2 + t * (0.35 + wind * 0.5) + warp * 3.6);
    let ribbon = exp(-pow((in.uv.y - ribbon_y) * (5.2 - min(activity, 1.0) * 1.4), 2.0));
    let curtain_stripes = 0.55 + 0.45 * sin(in.uv.x * 26.0 + warp * 10.0 - t * (0.8 + wind));

    let quiet_col = vec3<f32>(0.06, 0.52, 0.68);   // phosphor cyan
    let aurora_col = vec3<f32>(0.08, 0.92, 0.56);  // classic Nordic emerald aurora
    let storm_col = vec3<f32>(0.68, 0.22, 0.96);   // high-energy substorm violet
    let tint_a = mix(quiet_col, aurora_col, clamp(activity * 0.85, 0.0, 1.0));
    let tint_b = mix(tint_a, storm_col, clamp((bz * 0.8 + alert * 0.25) - 0.15, 0.0, 1.0));

    col += tint_b * ribbon * curtain_stripes * (0.28 + 0.48 * activity);

    // Dipolar magnetosphere / DSN radar arc centered lower-right
    let center = vec2<f32>(aspect * 0.34, 0.22);
    let dist = length(p - center);
    let ring1 = exp(-pow((dist - 0.34) * 32.0, 2.0));
    let ring2 = exp(-pow((dist - 0.54) * 26.0, 2.0));
    let sweep_ang = atan2(p.y - center.y, p.x - center.x);
    let sweep = smoothstep(0.85, 1.0, cos(sweep_ang - t * (0.55 + dsn * 0.8)));
    col += vec3<f32>(0.14, 0.72, 0.92) * (ring1 * 0.30 + ring2 * 0.18 + ring1 * sweep * 0.45);

    // Subtle seismic / alert shockwave pulse ring
    let shock = max(pulse, clamp((seismo - 0.45) * 1.5, 0.0, 0.7));
    if (shock > 0.01) {
        let wave_r = fract(t * 0.65) * 0.95;
        let wave_ring = exp(-pow((length(p) - wave_r) * 18.0, 2.0));
        let pulse_col = mix(vec3<f32>(0.98, 0.68, 0.14), vec3<f32>(0.98, 0.24, 0.36), clamp(alert / 3.0, 0.0, 1.0));
        col += pulse_col * wave_ring * shock * 0.75;
    }

    // Soft vignette for crisp monospace text legibility on top
    let vig = 1.0 - smoothstep(0.55, 1.35, length(p * vec2<f32>(0.85, 1.15)));
    col *= (0.72 + 0.28 * vig);

    let alpha = clamp(opacity, 0.35, 0.98);
    // Premultiplied alpha output matching PREMULTIPLIED_ALPHA_BLENDING
    return vec4<f32>(col * alpha, alpha);
}
