#pragma once
// GLSL 4.30 sources. Programs are assembled from chunks (see Simulation.hpp) so that the uniform
// blocks are declared once and stay in sync with the C++ structs that fill them.
#include <string_view>

namespace life::shaders {
    inline constexpr std::string_view version = "#version 430 core\n";

    // Simulation parameters; mirrors life::Params (std140, binding 0).
    inline constexpr std::string_view paramsBlock = R"GLSL(
layout(std140, binding = 0) uniform Params {
    int n, count, scene, frame;
    int brushMode, brushOn;
    float dt, sensorDistance;
    float decay, diffusion, speed, repulsion;
    vec3 brushPosition;
    float brushRadius;
};
)GLSL";

    // Camera and display parameters; mirrors life::ViewParams (std140, binding 1).
    inline constexpr std::string_view viewBlock = R"GLSL(
layout(std140, binding = 1) uniform View {
    mat4 view, projection;
    vec4 eye, forward, right, up;
    float aspect, tanHalfFov, opacity, cut;
    int viewMode;
};
)GLSL";

    // Storage, images and the sampler shared by every compute kernel.
    inline constexpr std::string_view computePrelude = R"GLSL(
layout(local_size_x = 128) in;

struct Agent { vec4 p; vec4 d; };   // p.xyz position, p.w species; d.xyz unit heading, d.w age
struct Metric { vec4 chemical; vec4 population; vec4 center; vec4 ranges; };

layout(std430, binding = 0) buffer Agents { Agent agents[]; };
layout(std430, binding = 1) buffer Deposits { uvec2 deposits[]; };       // per voxel: species A, B counters
layout(std430, binding = 2) buffer Environment { vec4 environment[]; };  // x: source strength, y: solid mask
layout(std430, binding = 3) buffer Metrics { Metric metrics[]; };        // [0] total, [1..] per workgroup

layout(binding = 0) uniform sampler3D field;                         // current chemistry: trail A, trail B, food, solid
layout(rgba32f, binding = 0) uniform image3D currentImage;          // the same volume, for in-place edits
layout(rgba32f, binding = 1) writeonly uniform image3D nextImage;   // next chemistry
)GLSL";

    inline constexpr std::string_view computeHelpers = R"GLSL(
int cells() { return n * n * n; }
ivec3 cell(int i) { return ivec3(i % n, (i / n) % n, i / (n * n)); }
int index(ivec3 c) { c = (c + ivec3(n)) % n; return c.x + n * (c.y + n * c.z); }
int at(vec3 p) { return index(ivec3(floor(fract(p) * float(n)))); }

uint hash(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }
float random(inout uint s) { s = hash(s + 0x9e3779b9u); return float(s >> 8) * (1. / 16777216.); }
vec3 direction(inout uint s) {
    float z = 2. * random(s) - 1., a = 6.28318530718 * random(s);
    return vec3(sqrt(max(0., 1. - z * z)) * vec2(cos(a), sin(a)), z);
}
vec3 periodicDelta(vec3 a, vec3 b) { vec3 d = a - b; return d - round(d); }
bool wall(vec3 p) { return environment[at(p)].y > .5; }
bool bad(vec3 v) { return any(isnan(v)) || any(isinf(v)); }
)GLSL";

    inline constexpr std::string_view resetField = R"GLSL(
void main() {
    int id = int(gl_GlobalInvocationID.x);
    if (id >= cells()) return;
    ivec3 c = cell(id);
    vec3 p = (vec3(c) + .5) / float(n);
    float source = 0., solid = 0.;
    // Scenes 2 and 3: six smooth food sources on the axes at 0.24 and 0.76.
    if (scene >= 2) {
        for (int axis = 0; axis < 3; ++axis)
            for (int side = 0; side < 2; ++side) {
                vec3 q = vec3(.5);
                q[axis] = side == 0 ? .24 : .76;
                vec3 d = periodicDelta(p, q);
                source = max(source, exp(-dot(d, d) / .002));
            }
    }
    // Scene 3: three perpendicular slabs, each perforated by one round hole.
    if (scene == 3) {
        for (int axis = 0; axis < 3; ++axis) {
            vec3 q = p - .5;
            float a = q[(axis + 1) % 3], b = q[(axis + 2) % 3];
            if (abs(q[axis]) < .018 && length(vec2(a, b) - vec2(.16 * (axis == 1 ? -1. : 1.), 0)) > .115)
                solid = 1.;
        }
    }
    if (solid > .5) source = 0.;
    environment[id] = vec4(source, solid, 0, 0);
    deposits[id] = uvec2(0);
    vec4 value = vec4(0, 0, 3. * source, solid);
    imageStore(currentImage, c, value);
    imageStore(nextImage, c, value);
}
)GLSL";

    inline constexpr std::string_view resetAgents = R"GLSL(
void main() {
    uint id = gl_GlobalInvocationID.x;
    if (id >= uint(count)) return;
    uint seed = hash(id + 1729u);
    float species = scene == 1 ? float(id % 2u) : 0.;
    vec3 p = vec3(.5);
    // Deterministic draws until the start position lies outside the solids.
    for (int trial = 0; trial < 64; ++trial) {
        if (scene == 1)        // two offset spheres, one per species
            p = vec3(.35 + .30 * species, .5, .4 + .2 * species) + direction(seed) * (.23 * pow(random(seed), 1. / 3.));
        else if (scene == 3)   // uniform inside the maze
            p = vec3(random(seed), random(seed), random(seed));
        else                   // one central sphere
            p = vec3(.5) + direction(seed) * (.32 * pow(random(seed), 1. / 3.));
        p = fract(p);
        if (!wall(p)) break;
    }
    agents[id].p = vec4(p, species);
    agents[id].d = vec4(direction(seed), 0);
}
)GLSL";

    inline constexpr std::string_view clearDeposits = R"GLSL(
void main() {
    uint id = gl_GlobalInvocationID.x;
    if (id < uint(cells())) deposits[id] = uvec2(0);
}
)GLSL";

    inline constexpr std::string_view paint = R"GLSL(
void main() {
    int id = int(gl_GlobalInvocationID.x);
    if (id >= cells() || brushOn == 0) return;
    ivec3 c = cell(id);
    vec3 p = (vec3(c) + .5) / float(n);
    if (length(periodicDelta(p, brushPosition)) > brushRadius) return;
    vec4 e = environment[id], v = imageLoad(currentImage, c);
    if (brushMode == 0) { e = vec4(1, 0, 0, 0); v.z = max(v.z, 2.); v.w = 0.; }   // persistent food source
    if (brushMode == 1) { e = vec4(0, 1, 0, 0); v = vec4(0, 0, 0, 1); }            // solid obstacle
    if (brushMode == 2) { e = vec4(0); v = vec4(0); }                               // erase everything
    environment[id] = e;
    imageStore(currentImage, c, v);
}
)GLSL";

    inline constexpr std::string_view move = R"GLSL(
// Sensor score at a probe position: own trail, competing trail (repelling) and food.
float sense(vec3 p, int species) {
    if (wall(p)) return -1e6;
    vec3 f = textureLod(field, fract(p), 0).xyz;
    return f[species] - repulsion * f[1 - species] + 2. * f.z;
}

// The supported step is shorter than a voxel, so at most one face is crossed per axis.
// Walk the crossed cells in order so a diagonal step cannot slip through a thin solid corner.
bool blockedMove(vec3 p, vec3 delta) {
    ivec3 c = ivec3(floor(p * float(n))), advance = ivec3(sign(delta));
    vec3 spacing = 1. / max(abs(delta) * float(n), vec3(1e-20));
    vec3 edge = (vec3(c) + step(vec3(0), delta)) / float(n);
    vec3 safeDelta = vec3(abs(delta.x) < 1e-20 ? 1e-20 : delta.x,
                          abs(delta.y) < 1e-20 ? 1e-20 : delta.y,
                          abs(delta.z) < 1e-20 ? 1e-20 : delta.z);
    vec3 nextT = (edge - p) / safeDelta;
    for (int a = 0; a < 3; ++a)
        if (advance[a] == 0) nextT[a] = 1e30;
    for (int k = 0; k < 4; ++k) {
        int axis = nextT.x <= nextT.y && nextT.x <= nextT.z ? 0 : (nextT.y <= nextT.z ? 1 : 2);
        if (nextT[axis] > 1.) break;
        c[axis] += advance[axis];
        if (environment[index(c)].y > .5) return true;
        nextT[axis] += spacing[axis];
    }
    return wall(p);
}

void main() {
    uint id = gl_GlobalInvocationID.x;
    if (id >= uint(count)) return;
    Agent a = agents[id];
    uint seed = hash(id + uint(frame) * 747796405u + 2891336453u);
    vec3 p = a.p.xyz, d = a.d.xyz;
    // Painting can enclose an agent. Relocate it deterministically to a free voxel.
    if (wall(p)) {
        for (int trial = 0; trial < 128; ++trial) {
            vec3 candidate = vec3(random(seed), random(seed), random(seed));
            if (!wall(candidate)) { p = candidate; d = direction(seed); break; }
        }
    }
    int species = int(a.p.w);
    // Orthonormal frame around the heading; eight probes on a cone of 0.65 rad (cos, sin below).
    vec3 u = normalize(cross(d, abs(d.y) < .9 ? vec3(0, 1, 0) : vec3(1, 0, 0))), v = cross(d, u);
    vec3 best = d;
    float bestScore = sense(p + d * sensorDistance, species);
    for (int k = 0; k < 8; ++k) {
        float angle = 6.28318530718 * float(k) / 8.;
        vec3 candidate = normalize(d * .7960838 + (u * cos(angle) + v * sin(angle)) * .6051864);
        float score = sense(p + candidate * sensorDistance, species);
        if (score > bestScore + 1e-6) { bestScore = score; best = candidate; }
    }
    d = normalize(mix(d, best, min(1., 12. * dt)) + direction(seed) * .035);
    vec3 next = fract(p + d * (speed * dt));
    if (blockedMove(p, d * (speed * dt)))
        d = normalize(-d + direction(seed) * .3);   // blocked: stay and turn away
    else
        p = next;
    agents[id].p = vec4(p, a.p.w);
    agents[id].d = vec4(d, a.d.w + dt);
    if (!wall(p)) {
        int i = at(p);
        if (species == 0) atomicAdd(deposits[i].x, 1u);
        else atomicAdd(deposits[i].y, 1u);
    }
}
)GLSL";

    inline constexpr std::string_view diffuse = R"GLSL(
void main() {
    int id = int(gl_GlobalInvocationID.x);
    if (id >= cells()) return;
    ivec3 c = cell(id);
    vec4 e = environment[id];
    if (e.y > .5) { imageStore(nextImage, c, vec4(0, 0, 0, 1)); return; }   // solids hold no chemicals
    vec3 f = texelFetch(field, c, 0).xyz, lap = vec3(0);
    // Six-neighbor Laplacian with periodic wrap; a solid neighbor contributes no flux.
    for (int axis = 0; axis < 3; ++axis)
        for (int side = -1; side <= 1; side += 2) {
            ivec3 q = c;
            q[axis] += side;
            q = (q + ivec3(n)) % n;
            if (environment[index(q)].y < .5) lap += texelFetch(field, q, 0).xyz - f;
        }
    vec3 result = f + lap * vec3(diffusion, diffusion, .0007) * (dt * float(n * n));
    result.xy *= exp(-decay * dt);
    float normalization = float(cells()) / float(max(count, 1));
    result.xy += vec2(deposits[id]) * (.20 * dt * normalization);                                        // deposits
    result.z = max(0., result.z - .045 * dt * normalization * float(deposits[id].x + deposits[id].y));   // uptake
    result.z += dt * 1.5 * e.x * (3. - result.z);                                                         // sources
    imageStore(nextImage, c, vec4(max(result, vec3(0)), 0));
}
)GLSL";

    // Shared-memory tree reduction used by both diagnostic kernels.
    inline constexpr std::string_view reductionHelpers = R"GLSL(
shared vec4 chemical[128], population[128], center[128], ranges[128];

void clearSlot(uint k) {
    chemical[k] = vec4(0); population[k] = vec4(0); center[k] = vec4(0); ranges[k] = vec4(1e30, 0, 0, 0);
}
// Folds a metric into slot k: sums, except ranges = (min, max, max, sum).
void fold(uint k, vec4 c, vec4 p, vec4 m, vec4 r) {
    chemical[k] += c; population[k] += p; center[k] += m;
    ranges[k] = vec4(min(ranges[k].x, r.x), max(ranges[k].yz, r.yz), ranges[k].w + r.w);
}
void treeReduce(uint k) {
    barrier();
    for (uint s = 64u; s > 0u; s >>= 1u) {
        if (k < s) fold(k, chemical[k + s], population[k + s], center[k + s], ranges[k + s]);
        barrier();
    }
}
void storeSlot(uint slot) {
    metrics[slot].chemical = chemical[0];
    metrics[slot].population = population[0];
    metrics[slot].center = center[0];
    metrics[slot].ranges = ranges[0];
}
)GLSL";

    // Per-workgroup partial sums over voxels and agents; see life::Metrics for the component meanings.
    inline constexpr std::string_view reduce = R"GLSL(
void main() {
    uint id = gl_GlobalInvocationID.x, k = gl_LocalInvocationID.x;
    clearSlot(k);
    if (id < uint(cells())) {
        vec4 f = texelFetch(field, cell(int(id)), 0);
        bool invalid = bad(f.xyz) || isnan(f.w) || isinf(f.w);
        if (invalid) population[k].z += 1.;
        else {
            chemical[k] = vec4(f.xyz, environment[id].y > .5 ? 1. : 0.);
            ranges[k].xy = vec2(min(f.x, min(f.y, f.z)), max(f.x, max(f.y, f.z)));
        }
        ranges[k].w = float(deposits[id].x + deposits[id].y);
    }
    if (id < uint(count)) {
        Agent a = agents[id];
        bool invalid = bad(a.p.xyz) || bad(a.d.xyz) || any(lessThan(a.p.xyz, vec3(0))) ||
                       any(greaterThanEqual(a.p.xyz, vec3(1))) || !(a.p.w == 0. || a.p.w == 1.);
        if (invalid) population[k].z += 1.;
        else {
            population[k][int(a.p.w)] += 1.;
            population[k].w += wall(a.p.xyz) ? 1. : 0.;
            center[k] = vec4(a.p.xyz, dot(a.p.xyz - .5, a.p.xyz - .5));
            ranges[k].z = abs(length(a.d.xyz) - 1.);
        }
    }
    treeReduce(k);
    if (k == 0u) storeSlot(gl_WorkGroupID.x + 1u);
}
)GLSL";

    // Folds the per-workgroup partials into metrics[0]. Runs as one workgroup of 128 invocations.
    inline constexpr std::string_view finalReduce = R"GLSL(
void main() {
    uint k = gl_LocalInvocationID.x;
    uint groups = uint((max(cells(), count) + 127) / 128);
    clearSlot(k);
    for (uint i = 1u + k; i <= groups; i += 128u)
        fold(k, metrics[i].chemical, metrics[i].population, metrics[i].center, metrics[i].ranges);
    treeReduce(k);
    if (k == 0u) storeSlot(0u);
}
)GLSL";

    inline constexpr std::string_view fullscreenVertex = R"GLSL(
out vec2 uv;
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    uv = p;
    gl_Position = vec4(p * 2. - 1., 0, 1);
}
)GLSL";

    // Ray-marched volume (absorption/emission) or a single slice, depending on viewMode.
    inline constexpr std::string_view volumeFragment = R"GLSL(
layout(binding = 0) uniform sampler3D field;
in vec2 uv;
out vec4 color;
const vec3 background = vec3(.012, .018, .030);

// Species A green/cyan, species B magenta, food gold, solids gray.
vec3 emission(vec4 f) {
    return vec3(.12, .95, .72) * f.x + vec3(1., .22, .46) * f.y + vec3(1., .74, .16) * f.z * .35 +
           vec3(.35, .43, .52) * f.w * 5.;
}

void main() {
    vec3 ray = normalize(forward.xyz + right.xyz * ((uv.x * 2. - 1.) * aspect * tanHalfFov) +
                         up.xyz * ((uv.y * 2. - 1.) * tanHalfFov));
    vec3 safe = vec3(abs(ray.x) < 1e-7 ? 1e-7 : ray.x, abs(ray.y) < 1e-7 ? 1e-7 : ray.y,
                     abs(ray.z) < 1e-7 ? 1e-7 : ray.z);
    vec3 lo = (vec3(-.5) - eye.xyz) / safe, hi = (vec3(.5) - eye.xyz) / safe;
    vec3 nearT = min(lo, hi), farT = max(lo, hi);
    float entry = max(0., max(nearT.x, max(nearT.y, nearT.z))), exitT = min(farT.x, min(farT.y, farT.z));
    if (exitT <= entry) { color = vec4(background, 1); return; }
    if (viewMode >= 3) {   // slice: XY selects Z, XZ selects Y, YZ selects X
        int axis = viewMode == 3 ? 2 : (viewMode == 4 ? 1 : 0);
        float t = (cut - .5 - eye[axis]) / safe[axis];
        if (t < entry || t > exitT) { color = vec4(background, 1); return; }
        vec4 f = texture(field, clamp(eye.xyz + ray * t + .5, 0., 1.));
        vec3 chemicals = vec3(1) - exp(-emission(vec4(f.xyz, 0)) * opacity * .5);
        color = vec4(mix(chemicals, vec3(.20, .27, .34), clamp(f.w, 0., 1.)), 1);
        return;
    }
    if (viewMode == 2) { color = vec4(background, 1); return; }   // agents only
    const int samples = 144;
    float stepLength = (exitT - entry) / float(samples);
    vec3 accum = vec3(0);
    float transmission = 1.;
    for (int i = 0; i < samples; ++i) {
        vec3 p = eye.xyz + ray * (entry + (float(i) + .5) * stepLength) + .5;
        if (p.z > cut) continue;
        vec4 f = max(texture(field, p), vec4(0));
        float density = f.x + f.y + .35 * f.z + 5. * f.w;
        float alpha = 1. - exp(-density * opacity * stepLength);
        vec3 tint = emission(f) / max(density, 1e-6);
        accum += transmission * alpha * tint;
        transmission *= 1. - alpha;
        if (transmission < .008) break;
    }
    color = vec4(accum + background * transmission, 1);
}
)GLSL";

    inline constexpr std::string_view agentVertex = R"GLSL(
layout(location = 0) in vec4 position;   // xyz position, w species
out vec3 tint;
void main() {
    gl_Position = projection * view * vec4(position.xyz - .5, 1);
    gl_PointSize = 1.8;
    tint = position.w < .5 ? vec3(.24, 1., .78) : vec3(1., .32, .52);
    if (position.z > cut) gl_Position = vec4(2, 2, 2, 1);   // beyond the cut plane: clipped away
}
)GLSL";

    inline constexpr std::string_view agentFragment = R"GLSL(
in vec3 tint;
out vec4 color;
void main() {
    vec2 d = gl_PointCoord * 2. - 1.;
    float q = dot(d, d);
    if (q > 1.) discard;
    color = vec4(tint, .55 * (1. - q));
}
)GLSL";

    // 24 vertices: the 12 cube edges. 6 more: the brush cross along the coordinate axes.
    inline constexpr std::string_view boxVertex = R"GLSL(
out vec4 tint;
void main() {
    int i = gl_VertexID;
    vec3 p;
    if (i < 24) {
        int axis = i / 8, edge = (i % 8) / 2, endpoint = i % 2;
        p = vec3(-.5);
        p[axis] = float(endpoint) - .5;
        p[(axis + 1) % 3] = float(edge % 2) - .5;
        p[(axis + 2) % 3] = float(edge / 2) - .5;
        tint = vec4(.23, .40, .52, .55);
    } else {
        int axis = (i - 24) / 2;
        p = brushPosition - .5;
        p[axis] += ((i % 2) == 0 ? -1. : 1.) * brushRadius;
        tint = vec4(1., .85, .25, brushOn != 0 ? 1. : 0.);
    }
    gl_Position = projection * view * vec4(p, 1);
}
)GLSL";

    inline constexpr std::string_view boxFragment = R"GLSL(
in vec4 tint;
out vec4 color;
void main() { color = tint; }
)GLSL";
}
