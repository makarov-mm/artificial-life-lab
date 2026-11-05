#pragma once
// GPU-resident chemotaxis model: agents, deposit counters, environment and the two chemistry
// volumes live on the GPU; the CPU only orchestrates dispatches and reads a 64-byte summary.
#include "GpuApi.hpp"
#include "LifeShaders.hpp"
#include "Math3D.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace life {
using F4 = std::array<float, 4>;
inline V3 xyz(const F4 &f) {
    return {f[0], f[1], f[2]};
}

constexpr float tickSeconds = 1.f / 60; // fixed model timestep
constexpr int workgroupSize = 128;       // matches layout(local_size_x) in the kernels
constexpr int minGrid = 4, maxGrid = 96, maxAgents = 131072;

constexpr int workgroups(int invocations) {
    return (invocations + workgroupSize - 1) / workgroupSize;
}

enum class Scene : int { empty = -1, trails, competition, foodNetwork, maze };
enum class View : int { volumeAndAgents, volume, agents, sliceXY, sliceXZ, sliceYZ };
enum class Brush : int { food, solid, erase };

struct Settings {
    int n = 64;                   // voxel grid edge: 32, 64 or 96 in the UI
    int count = 65536;            // fixed population
    Scene scene = Scene::trails;
    View view = View::volumeAndAgents;
    Brush brush = Brush::food;
    float sensor = .056f;         // sensor distance, domain widths
    float decay = .6f;            // trail decay rate, 1 / model second
    float diffusion = .0001508f;  // trail diffusivity, domain widths² / model second
    float speed = .12f;           // agent speed, domain widths / model second
    float repulsion = .9f;        // weight of the competing trail in the sensor score
    float opacity = 6;            // volume exposure (display only)
    float cut = 1;                // Z cut, or slice position in slice views
    float brushRadius = .055f;    // domain widths
    float depth = 0;              // brush plane offset along the view direction
    bool brushOn = false;
    V3 brushPosition{.5f, .5f, .5f};

    bool slice() const {
        return view >= View::sliceXY;
    }
    /// 0 for X, 1 for Y, 2 for Z: the axis a slice view looks along.
    int sliceAxis() const {
        return view == View::sliceXY ? 2 : (view == View::sliceXZ ? 1 : 0);
    }
    int cells() const {
        return n * n * n;
    }
};

/// Two vec4 per agent, as stored in the agent SSBO.
struct alignas(16) Agent {
    F4 p{}; // xyz position in [0,1)³, w species (0 or 1)
    F4 d{}; // xyz unit heading, w age in model seconds
};

/// 64-byte diagnostic summary produced by the GPU reductions (shaders::reduce / finalReduce).
struct alignas(16) Metrics {
    F4 chemical{};   // x: Σ trail A, y: Σ trail B, z: Σ food, w: solid voxel count
    F4 population{}; // x: species A agents, y: species B agents, z: invalid records, w: agents inside solids
    F4 center{};     // xyz: Σ positions, w: Σ squared distance from the cube center
    F4 ranges{};     // x: min field value, y: max field value, z: max | |heading| - 1 |, w: Σ deposit counters

    float speciesA() const {
        return population[0];
    }
    float speciesB() const {
        return population[1];
    }
    float invalid() const {
        return population[2];
    }
    float trapped() const {
        return population[3];
    }
    float trailA() const {
        return chemical[0];
    }
    float trailB() const {
        return chemical[1];
    }
    float food() const {
        return chemical[2];
    }
    float solids() const {
        return chemical[3];
    }
    float minimum() const {
        return ranges[0];
    }
    float headingError() const {
        return ranges[2];
    }
    float deposits() const {
        return ranges[3];
    }
};

/// std140 mirror of shaders::paramsBlock (uniform binding 0).
struct alignas(16) Params {
    std::int32_t n, count, scene, frame;
    std::int32_t brushMode, brushOn;
    float dt, sensorDistance;
    float decay, diffusion, speed, repulsion;
    V3 brushPosition;
    float brushRadius;
};

/// std140 mirror of shaders::viewBlock (uniform binding 1).
struct alignas(16) ViewParams {
    M4 view, projection;
    F4 eye, forward, right, up;
    float aspect, tanHalfFov, opacity, cut;
    std::int32_t viewMode;
    std::int32_t padding[3];
};

static_assert(sizeof(Agent) == 32 && sizeof(Metrics) == 64);
static_assert(sizeof(Params) == 64 && offsetof(Params, brushPosition) == 48 && offsetof(Params, brushRadius) == 60);
static_assert(sizeof(ViewParams) == 224 && offsetof(ViewParams, eye) == 128 && offsetof(ViewParams, aspect) == 192 &&
              offsetof(ViewParams, viewMode) == 208);

/// Window-space rectangle, in pixels from the bottom-left corner as OpenGL counts them.
struct Viewport {
    int x, y, width, height;
};

class Simulation {
  public:
    Settings settings;
    Metrics metrics{};
    std::uint64_t steps = 0;
    double time = 0;  // model seconds
    float gpuMs = 0;  // most recently completed timing of one tick

    explicit Simulation(GpuApi &api) : gpu(api) {
        auto kernel = [&](std::string_view body, const char *label) {
            return gpu.program({{gl::COMPUTE_SHADER,
                                 {shaders::version, shaders::computePrelude, shaders::paramsBlock,
                                  shaders::computeHelpers, body}}},
                               label);
        };
        auto reduction = [&](std::string_view body, const char *label) {
            return gpu.program({{gl::COMPUTE_SHADER,
                                 {shaders::version, shaders::computePrelude, shaders::paramsBlock,
                                  shaders::computeHelpers, shaders::reductionHelpers, body}}},
                               label);
        };
        programs.resetField = kernel(shaders::resetField, "Initialize 3D environment");
        programs.resetAgents = kernel(shaders::resetAgents, "Initialize 3D agents");
        programs.clearDeposits = kernel(shaders::clearDeposits, "Clear integer deposits");
        programs.paint = kernel(shaders::paint, "Edit 3D environment");
        programs.move = kernel(shaders::move, "Chemotactic agents");
        programs.diffuse = kernel(shaders::diffuse, "No-flux diffusion and food consumption");
        programs.reduce = reduction(shaders::reduce, "Field and population diagnostics");
        programs.finalReduce = reduction(shaders::finalReduce, "Final reduction");
        programs.volume = gpu.program({{gl::VERTEX_SHADER, {shaders::version, shaders::fullscreenVertex}},
                                       {gl::FRAGMENT_SHADER,
                                        {shaders::version, shaders::viewBlock, shaders::volumeFragment}}},
                                      "Volume and slice renderer");
        programs.agents =
            gpu.program({{gl::VERTEX_SHADER, {shaders::version, shaders::viewBlock, shaders::agentVertex}},
                         {gl::FRAGMENT_SHADER, {shaders::version, shaders::agentFragment}}},
                        "Agent renderer");
        programs.box = gpu.program(
            {{gl::VERTEX_SHADER, {shaders::version, shaders::paramsBlock, shaders::viewBlock, shaders::boxVertex}},
             {gl::FRAGMENT_SHADER, {shaders::version, shaders::boxFragment}}},
            "Domain and brush renderer");

        buffers.agents = gpu.buffer(gl::SHADER_STORAGE_BUFFER, 0, sizeof(Agent), gl::DYNAMIC_COPY);
        buffers.deposits = gpu.buffer(gl::SHADER_STORAGE_BUFFER, 1, sizeof(std::uint32_t) * 2, gl::DYNAMIC_COPY);
        buffers.environment = gpu.buffer(gl::SHADER_STORAGE_BUFFER, 2, sizeof(F4), gl::DYNAMIC_COPY);
        buffers.metrics = gpu.buffer(gl::SHADER_STORAGE_BUFFER, 3, sizeof(Metrics), gl::DYNAMIC_COPY);
        buffers.params = gpu.buffer(gl::UNIFORM_BUFFER, 0, sizeof(Params), gl::DYNAMIC_DRAW);
        buffers.view = gpu.buffer(gl::UNIFORM_BUFFER, 1, sizeof(ViewParams), gl::DYNAMIC_DRAW);

        gpu.GenVertexArrays(1, &emptyVao); // attribute-less draws: fullscreen triangle, box lines
        gpu.GenVertexArrays(1, &agentVao);
        gpu.BindVertexArray(agentVao);
        gpu.BindBuffer(gl::ARRAY_BUFFER, buffers.agents);
        gpu.EnableVertexAttribArray(0);
        gpu.VertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, sizeof(Agent), nullptr);
        glGenTextures(2, fields.data());
        glGenTextures(1, &renderTexture);
        gpu.GenFramebuffers(1, &fbo);
        gpu.GenQueries(1, &query);
        reset();
    }
    ~Simulation() {
        glDeleteTextures(2, fields.data());
        glDeleteTextures(1, &renderTexture);
        gpu.DeleteFramebuffers(1, &fbo);
        gpu.DeleteQueries(1, &query);
        gpu.DeleteVertexArrays(1, &agentVao);
        gpu.DeleteVertexArrays(1, &emptyVao);
        for (GLuint buffer : {buffers.agents, buffers.deposits, buffers.environment, buffers.metrics,
                              buffers.params, buffers.view})
            gpu.DeleteBuffers(1, &buffer);
        for (GLuint program : {programs.resetField, programs.resetAgents, programs.clearDeposits, programs.paint,
                               programs.move, programs.diffuse, programs.reduce, programs.finalReduce,
                               programs.volume, programs.agents, programs.box})
            gpu.DeleteProgram(program);
    }
    Simulation(const Simulation &) = delete;
    Simulation &operator=(const Simulation &) = delete;

    int cells() const {
        return settings.cells();
    }

    /// Reallocates GPU storage for the current grid/population and regenerates the scene.
    void reset() {
        if (settings.n < minGrid || settings.n > maxGrid || settings.count < 1 || settings.count > maxAgents)
            throw std::runtime_error("Unsupported grid or population size.");
        if (timerPending) {
            std::uint64_t ignored{};
            gpu.GetQueryObjectui64v(query, gl::QUERY_RESULT, &ignored); // drain before reuse
            timerPending = false;
        }
        gpuMs = 0;
        steps = 0;
        time = 0;
        front = 0;
        settings.brushOn = false;
        allocate(buffers.agents, settings.count * sizeof(Agent));
        allocate(buffers.deposits, cells() * sizeof(std::uint32_t) * 2);
        allocate(buffers.environment, cells() * sizeof(F4));
        allocate(buffers.metrics, (workgroups(std::max(cells(), settings.count)) + 1) * sizeof(Metrics));
        gpu.ActiveTexture(gl::TEXTURE0);
        for (GLuint texture : fields) {
            glBindTexture(gl::TEXTURE_3D, texture);
            gpu.TexImage3D(gl::TEXTURE_3D, 0, gl::RGBA32F, settings.n, settings.n, settings.n, 0, GL_RGBA, GL_FLOAT,
                           nullptr);
            glTexParameteri(gl::TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(gl::TEXTURE_3D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTexParameteri(gl::TEXTURE_3D, GL_TEXTURE_WRAP_S, GL_REPEAT);
            glTexParameteri(gl::TEXTURE_3D, GL_TEXTURE_WRAP_T, GL_REPEAT);
            glTexParameteri(gl::TEXTURE_3D, gl::TEXTURE_WRAP_R, GL_REPEAT);
        }
        uploadParams();
        bindFields();
        dispatch(programs.resetField, cells());
        dispatch(programs.resetAgents, settings.count);
        measure();
    }

    /// Applies the active brush at settings.brushPosition. Works while paused.
    void paintBrush() {
        if (!settings.brushOn)
            return;
        uploadParams();
        bindFields();
        dispatch(programs.paint, cells());
    }

    /// Advances the model by one fixed tick. One tick at a time is timed with a GPU query.
    void tick() {
        pollTimer();
        const bool timing = !timerPending;
        if (timing)
            gpu.BeginQuery(gl::TIME_ELAPSED, query);
        uploadParams();
        bindFields();
        dispatch(programs.clearDeposits, cells());
        dispatch(programs.move, settings.count);
        dispatch(programs.diffuse, cells());
        swapFields();
        ++steps;
        time += tickSeconds;
        if (timing) {
            gpu.EndQuery(gl::TIME_ELAPSED);
            timerPending = true;
        }
    }

    /// Runs the diagnostic reductions and reads back the 64-byte summary (a GPU sync point).
    void measure() {
        uploadParams();
        bindFields();
        dispatch(programs.reduce, std::max(cells(), settings.count));
        dispatch(programs.finalReduce, workgroupSize);
        gpu.MemoryBarrier(gl::BUFFER_UPDATE_BARRIER_BIT);
        gpu.BindBuffer(gl::SHADER_STORAGE_BUFFER, buffers.metrics);
        gpu.GetBufferSubData(gl::SHADER_STORAGE_BUFFER, 0, sizeof(metrics), &metrics);
    }

    /// True when the last measurement shows a complete population, unit headings and finite fields.
    bool healthy() const {
        return metrics.invalid() == 0 && metrics.minimum() >= 0 && metrics.headingError() < 1e-4f &&
               std::isfinite(metrics.trailA()) && std::isfinite(metrics.trailB()) &&
               std::isfinite(metrics.food()) &&
               metrics.speciesA() + metrics.speciesB() == static_cast<float>(settings.count);
    }

    /// Renders the chemistry at half resolution, then agents and the domain box at full resolution.
    void draw(const Camera &camera, const Viewport &canvas) {
        bindFields();
        gpu.MemoryBarrier(gl::VERTEX_ATTRIB_ARRAY_BARRIER_BIT | gl::TEXTURE_FETCH_BARRIER_BIT);
        const float aspect = static_cast<float>(canvas.width) / static_cast<float>(canvas.height);
        uploadView(camera, aspect);

        const int halfW = std::max(1, (canvas.width + 1) / 2), halfH = std::max(1, (canvas.height + 1) / 2);
        gpu.BindFramebuffer(gl::FRAMEBUFFER, fbo);
        ensureRenderTarget(halfW, halfH);
        glDisable(GL_BLEND);
        glViewport(0, 0, halfW, halfH);
        gpu.UseProgram(programs.volume);
        gpu.BindVertexArray(emptyVao);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        gpu.BindFramebuffer(gl::READ_FRAMEBUFFER, fbo);
        gpu.BindFramebuffer(gl::DRAW_FRAMEBUFFER, 0);
        gpu.BlitFramebuffer(0, 0, halfW, halfH, canvas.x, canvas.y, canvas.x + canvas.width,
                            canvas.y + canvas.height, GL_COLOR_BUFFER_BIT, GL_LINEAR);
        gpu.BindFramebuffer(gl::FRAMEBUFFER, 0);

        glViewport(canvas.x, canvas.y, canvas.width, canvas.height);
        glEnable(GL_BLEND);
        if (settings.view == View::volumeAndAgents || settings.view == View::agents) {
            gpu.UseProgram(programs.agents);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE); // additive diagnostic overlay
            glEnable(gl::PROGRAM_POINT_SIZE);
            gpu.BindVertexArray(agentVao);
            glDrawArrays(GL_POINTS, 0, settings.count);
        }
        gpu.UseProgram(programs.box);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        gpu.BindVertexArray(emptyVao);
        glDrawArrays(GL_LINES, 0, 30);
        glDisable(GL_BLEND);
    }

    /// Writes every agent as a CSV row: species, position, unit heading and age.
    void exportAgents(const std::filesystem::path &path) {
        const auto data = agentSnapshot();
        std::string text;
        text.reserve(data.size() * 96);
        auto out = std::back_inserter(text);
        std::format_to(out, "# Artificial Life Lab 3D; periodic unit cube; fixed population\n# time={}, grid={}, scene={}\n",
                       time, settings.n, std::to_underlying(settings.scene));
        std::format_to(out, "id,species,x,y,z,dx,dy,dz,age\n");
        for (std::size_t i = 0; i < data.size(); ++i) {
            const auto &a = data[i];
            std::format_to(out, "{},{},{},{},{},{},{},{},{}\n", i, static_cast<int>(a.p[3]), a.p[0], a.p[1], a.p[2],
                           a.d[0], a.d[1], a.d[2], a.d[3]);
        }
        std::ofstream file(path);
        file.write(text.data(), static_cast<std::streamsize>(text.size()));
        if (!file)
            throw std::runtime_error("Cannot write agent CSV.");
    }

    // ---- Readback and upload helpers. Full-state transfers are used by verification and export only.

    std::vector<Agent> agentSnapshot() {
        std::vector<Agent> data(static_cast<std::size_t>(settings.count));
        gpu.MemoryBarrier(gl::BUFFER_UPDATE_BARRIER_BIT);
        gpu.BindBuffer(gl::SHADER_STORAGE_BUFFER, buffers.agents);
        gpu.GetBufferSubData(gl::SHADER_STORAGE_BUFFER, 0, bytes(data), data.data());
        return data;
    }
    std::vector<F4> fieldSnapshot() {
        std::vector<F4> data(static_cast<std::size_t>(cells()));
        bindFields();
        gpu.MemoryBarrier(gl::TEXTURE_UPDATE_BARRIER_BIT);
        glGetTexImage(gl::TEXTURE_3D, 0, GL_RGBA, GL_FLOAT, data.data());
        return data;
    }
    std::vector<F4> environmentSnapshot() {
        std::vector<F4> data(static_cast<std::size_t>(cells()));
        gpu.MemoryBarrier(gl::BUFFER_UPDATE_BARRIER_BIT);
        gpu.BindBuffer(gl::SHADER_STORAGE_BUFFER, buffers.environment);
        gpu.GetBufferSubData(gl::SHADER_STORAGE_BUFFER, 0, bytes(data), data.data());
        return data;
    }
    void uploadAgents(const std::vector<Agent> &data) {
        if (data.size() != static_cast<std::size_t>(settings.count))
            throw std::runtime_error("Agent test size mismatch");
        gpu.MemoryBarrier(gl::BUFFER_UPDATE_BARRIER_BIT);
        gpu.BindBuffer(gl::SHADER_STORAGE_BUFFER, buffers.agents);
        gpu.BufferSubData(gl::SHADER_STORAGE_BUFFER, 0, bytes(data), data.data());
    }
    void uploadField(const std::vector<F4> &data) {
        if (data.size() != static_cast<std::size_t>(cells()))
            throw std::runtime_error("Field test size mismatch");
        bindFields();
        gpu.MemoryBarrier(gl::TEXTURE_UPDATE_BARRIER_BIT);
        gpu.TexSubImage3D(gl::TEXTURE_3D, 0, 0, 0, 0, settings.n, settings.n, settings.n, GL_RGBA, GL_FLOAT,
                          data.data());
    }
    void uploadEnvironment(const std::vector<F4> &data) {
        if (data.size() != static_cast<std::size_t>(cells()))
            throw std::runtime_error("Environment test size mismatch");
        gpu.MemoryBarrier(gl::BUFFER_UPDATE_BARRIER_BIT);
        gpu.BindBuffer(gl::SHADER_STORAGE_BUFFER, buffers.environment);
        gpu.BufferSubData(gl::SHADER_STORAGE_BUFFER, 0, bytes(data), data.data());
    }
    /// One chemistry update without moving agents (deposits are cleared first).
    void diffuseOnly() {
        uploadParams();
        bindFields();
        dispatch(programs.clearDeposits, cells());
        dispatch(programs.diffuse, cells());
        swapFields();
    }

  private:
    static constexpr GLbitfield computeBarriers =
        gl::SHADER_STORAGE_BARRIER_BIT | gl::SHADER_IMAGE_ACCESS_BARRIER_BIT | gl::TEXTURE_FETCH_BARRIER_BIT;

    GpuApi &gpu;
    struct {
        GLuint resetField{}, resetAgents{}, clearDeposits{}, paint{}, move{}, diffuse{}, reduce{}, finalReduce{};
        GLuint volume{}, agents{}, box{};
    } programs;
    struct {
        GLuint agents{}, deposits{}, environment{}, metrics{}, params{}, view{};
    } buffers;
    std::array<GLuint, 2> fields{}; // ping-pong chemistry volumes
    GLuint emptyVao{}, agentVao{}, query{}, fbo{}, renderTexture{};
    int front = 0;                  // index of the current chemistry volume
    int renderW = 0, renderH = 0;   // half-resolution render target size
    bool timerPending = false;

    template <class T> static std::ptrdiff_t bytes(const std::vector<T> &data) {
        return static_cast<std::ptrdiff_t>(data.size() * sizeof(T));
    }
    void allocate(GLuint buffer, std::size_t size) {
        gpu.BindBuffer(gl::SHADER_STORAGE_BUFFER, buffer);
        gpu.BufferData(gl::SHADER_STORAGE_BUFFER, static_cast<std::ptrdiff_t>(size), nullptr, gl::DYNAMIC_COPY);
    }
    void dispatch(GLuint program, int invocations) {
        gpu.UseProgram(program);
        gpu.DispatchCompute(static_cast<GLuint>(workgroups(invocations)), 1, 1);
        gpu.MemoryBarrier(computeBarriers);
    }
    /// Texture unit 0 and image unit 0 see the current volume, image unit 1 the next one.
    void bindFields() {
        gpu.ActiveTexture(gl::TEXTURE0);
        glBindTexture(gl::TEXTURE_3D, fields[front]);
        gpu.BindImageTexture(0, fields[front], 0, GL_TRUE, 0, gl::READ_WRITE, gl::RGBA32F);
        gpu.BindImageTexture(1, fields[1 - front], 0, GL_TRUE, 0, gl::WRITE_ONLY, gl::RGBA32F);
    }
    void swapFields() {
        front = 1 - front;
        bindFields();
    }
    void uploadParams() {
        const Params params{
            .n = settings.n,
            .count = settings.count,
            .scene = std::to_underlying(settings.scene),
            .frame = static_cast<std::int32_t>(steps & 0x7fffffffu),
            .brushMode = std::to_underlying(settings.brush),
            .brushOn = settings.brushOn ? 1 : 0,
            .dt = tickSeconds,
            .sensorDistance = settings.sensor,
            .decay = settings.decay,
            .diffusion = settings.diffusion,
            .speed = settings.speed,
            .repulsion = settings.repulsion,
            .brushPosition = settings.brushPosition,
            .brushRadius = settings.brushRadius,
        };
        gpu.BindBuffer(gl::UNIFORM_BUFFER, buffers.params);
        gpu.BufferSubData(gl::UNIFORM_BUFFER, 0, sizeof(params), &params);
    }
    void uploadView(const Camera &camera, float aspect) {
        auto f4 = [](V3 v) { return F4{v.x, v.y, v.z, 0}; };
        const ViewParams view{
            .view = camera.view(),
            .projection = perspective(aspect),
            .eye = f4(camera.eye()),
            .forward = f4(camera.forward()),
            .right = f4(camera.right()),
            .up = f4(camera.up()),
            .aspect = aspect,
            .tanHalfFov = std::tan(fieldOfView / 2),
            .opacity = settings.opacity,
            .cut = settings.cut,
            .viewMode = std::to_underlying(settings.view),
            .padding = {},
        };
        gpu.BindBuffer(gl::UNIFORM_BUFFER, buffers.view);
        gpu.BufferSubData(gl::UNIFORM_BUFFER, 0, sizeof(view), &view);
    }
    void ensureRenderTarget(int w, int h) {
        if (w == renderW && h == renderH)
            return;
        renderW = w;
        renderH = h;
        glBindTexture(GL_TEXTURE_2D, renderTexture);
        glTexImage2D(GL_TEXTURE_2D, 0, gl::RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        gpu.FramebufferTexture2D(gl::FRAMEBUFFER, gl::COLOR_ATTACHMENT0, GL_TEXTURE_2D, renderTexture, 0);
        if (gpu.CheckFramebufferStatus(gl::FRAMEBUFFER) != gl::FRAMEBUFFER_COMPLETE)
            throw std::runtime_error("Volume framebuffer incomplete.");
    }
    /// Collects the previous tick's timing once the driver has it, without stalling.
    void pollTimer() {
        if (!timerPending)
            return;
        GLuint ready{};
        gpu.GetQueryObjectuiv(query, gl::QUERY_RESULT_AVAILABLE, &ready);
        if (!ready)
            return;
        std::uint64_t nanoseconds{};
        gpu.GetQueryObjectui64v(query, gl::QUERY_RESULT, &nanoseconds);
        gpuMs = static_cast<float>(nanoseconds) * 1e-6f;
        timerPending = false;
    }
};
} // namespace life
