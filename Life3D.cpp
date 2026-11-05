#include "ModernUI.hpp"
#include "GpuApi.hpp"
#include "Math3D.hpp"
#include "LifeShaders.hpp"
#include <commctrl.h>
#include <commdlg.h>
#include <windowsx.h>
#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <iomanip>
#include <memory>
namespace life {
constexpr int panelWidth = 320;
constexpr GLenum TEXTURE3D = 0x806F, RGBA32F = 0x8814;
constexpr GLbitfield COMPUTE_BARRIERS = 0x2000 | 0x20 | 0x8;
using F4 = std::array<float, 4>;
V3 xyz(const F4 &f) {
    return {f[0], f[1], f[2]};
}
struct alignas(16) Agent {
    F4 p{}, d{};
};
struct alignas(16) Metric {
    F4 chemical{}, population{}, center{}, ranges{};
};
static_assert(sizeof(Agent) == 32 && sizeof(Metric) == 64);
struct Settings {
    int n = 64, count = 65536, scene = 0, view = 0, brushMode = 0;
    float sensor = .056f, decay = .6f, diffusion = .0001508f, speed = .12f, repulsion = .9f, opacity = 6,
          cut = 1, brushRadius = .055f, depth = 0;
    bool brushOn = false;
    V3 brushPosition{.5f, .5f, .5f};
};
class Simulation {
    GL &gl;
    GLuint resetField{}, resetAgents{}, clear{}, paint{}, move{}, diffuse{}, reduce{}, finalReduce{},
        volume{}, points{}, box{};
    GLuint agents{}, deposits{}, environment{}, reduction{}, agentVao{}, query{}, fbo{}, renderTexture{};
    std::array<GLuint, 2> fields{};
    int front = 0, renderW = 0, renderH = 0;
    bool pending = false;
    void uniforms(GLuint p, float h = 1.f / 60) {
        gl.UseProgram(p);
        gl.integer(p, "n", settings.n);
        gl.integer(p, "count", settings.count);
        gl.integer(p, "scene", settings.scene);
        gl.integer(p, "frame", static_cast<int>(steps & 0x7fffffffu));
        gl.integer(p, "brushMode", settings.brushMode);
        gl.integer(p, "brushOn", settings.brushOn);
        gl.scalar(p, "dt", h);
        gl.scalar(p, "sensorDistance", settings.sensor);
        gl.scalar(p, "decay", settings.decay);
        gl.scalar(p, "diffusion", settings.diffusion);
        gl.scalar(p, "speed", settings.speed);
        gl.scalar(p, "repulsion", settings.repulsion);
        gl.scalar(p, "brushRadius", settings.brushRadius);
        gl.vector(p, "brushPosition", settings.brushPosition.x, settings.brushPosition.y,
                  settings.brushPosition.z);
    }
    void dispatch(int count) {
        gl.DispatchCompute((count + 127) / 128, 1, 1);
        gl.MemoryBarrier(COMPUTE_BARRIERS);
    }
    void bindFields() {
        gl.ActiveTexture(0x84C0);
        glBindTexture(TEXTURE3D, fields[front]);
        gl.BindImageTexture(0, fields[front], 0, GL_TRUE, 0, 0x88BA, RGBA32F);
        gl.BindImageTexture(1, fields[1 - front], 0, GL_TRUE, 0, 0x88B9, RGBA32F);
    }
    void allocate(GLuint buffer, size_t bytes, const void *data = nullptr) {
        gl.BindBuffer(SSBO, buffer);
        gl.BufferData(SSBO, static_cast<std::ptrdiff_t>(bytes), data, 0x88E8);
    }

  public:
    Settings settings;
    Metric metrics{};
    std::uint64_t steps = 0;
    double time = 0;
    float gpuMs = 0;
    explicit Simulation(GL &api) : gl(api) {
        auto kernel = [&](const std::string &s, const char *label) {
            return gl.program({{COMPUTE, shaders::common + s}}, label);
        };
        resetField = kernel(shaders::resetField, "Initialize 3D environment");
        resetAgents = kernel(shaders::resetAgents, "Initialize 3D agents");
        clear = kernel(shaders::clear, "Clear integer deposits");
        paint = kernel(shaders::paint, "Edit 3D environment");
        move = kernel(shaders::move, "Chemotactic agents");
        diffuse = kernel(shaders::diffuse, "No-flux diffusion and food consumption");
        reduce = kernel(shaders::reduce, "Field and population diagnostics");
        finalReduce = kernel(shaders::finalReduce, "Final reduction");
        volume = gl.program({{VERTEX, shaders::fullscreen}, {FRAGMENT, shaders::volume}},
                            "Volume and slice renderer");
        points = gl.program({{VERTEX, shaders::agentVertex}, {FRAGMENT, shaders::agentFragment}},
                            "Agent renderer");
        box = gl.program({{VERTEX, shaders::boxVertex}, {FRAGMENT, shaders::boxFragment}},
                         "Domain and brush renderer");
        agents = gl.buffer(0, 32);
        deposits = gl.buffer(1, 8);
        environment = gl.buffer(2, 16);
        reduction = gl.buffer(3, 64);
        gl.GenVertexArrays(1, &agentVao);
        gl.BindVertexArray(agentVao);
        gl.BindBuffer(0x8892, agents);
        gl.EnableVertexAttribArray(0);
        gl.VertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, 32, nullptr);
        gl.EnableVertexAttribArray(1);
        gl.VertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, 32, reinterpret_cast<void *>(16));
        glGenTextures(2, fields.data());
        glGenTextures(1, &renderTexture);
        gl.GenFramebuffers(1, &fbo);
        gl.GenQueries(1, &query);
        reset();
    }
    ~Simulation() {
        glDeleteTextures(2, fields.data());
        glDeleteTextures(1, &renderTexture);
        gl.DeleteFramebuffers(1, &fbo);
        gl.DeleteQueries(1, &query);
        gl.DeleteVertexArrays(1, &agentVao);
    }
    int cells() const {
        return settings.n * settings.n * settings.n;
    }
    void reset() {
        if (settings.n < 4 || settings.n > 96 || settings.count < 1 || settings.count > 131072)
            throw std::runtime_error("Unsupported grid or population size.");
        if (pending) {
            unsigned long long ignored{};
            gl.GetQueryObjectui64v(query, 0x8866, &ignored);
            pending = false;
        }
        gpuMs = 0;
        steps = 0;
        time = 0;
        front = 0;
        settings.brushOn = false;
        allocate(agents, settings.count * sizeof(Agent));
        allocate(deposits, cells() * sizeof(unsigned) * 2);
        allocate(environment, cells() * sizeof(F4));
        allocate(reduction, ((std::max(cells(), settings.count) + 127) / 128 + 1) * sizeof(Metric));
        gl.ActiveTexture(0x84C0);
        for (auto texture : fields) {
            glBindTexture(TEXTURE3D, texture);
            gl.TexImage3D(TEXTURE3D, 0, RGBA32F, settings.n, settings.n, settings.n, 0, GL_RGBA, GL_FLOAT,
                          nullptr);
            glTexParameteri(TEXTURE3D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(TEXTURE3D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTexParameteri(TEXTURE3D, GL_TEXTURE_WRAP_S, GL_REPEAT);
            glTexParameteri(TEXTURE3D, GL_TEXTURE_WRAP_T, GL_REPEAT);
            glTexParameteri(TEXTURE3D, 0x8072, GL_REPEAT);
        }
        bindFields();
        uniforms(resetField);
        dispatch(cells());
        uniforms(resetAgents);
        dispatch(settings.count);
        measure();
    }
    void paintBrush() {
        if (settings.brushOn) {
            bindFields();
            uniforms(paint);
            dispatch(cells());
        }
    }
    void tick() {
        if (pending) {
            GLuint ready{};
            gl.GetQueryObjectuiv(query, 0x8867, &ready);
            if (ready) {
                unsigned long long ns{};
                gl.GetQueryObjectui64v(query, 0x8866, &ns);
                gpuMs = static_cast<float>(ns) * 1e-6f;
                pending = false;
            }
        }
        bool timing = !pending;
        if (timing)
            gl.BeginQuery(0x88BF, query);
        bindFields();
        uniforms(clear);
        dispatch(cells());
        uniforms(move);
        dispatch(settings.count);
        uniforms(diffuse);
        dispatch(cells());
        front = 1 - front;
        bindFields();
        ++steps;
        time += 1. / 60;
        if (timing) {
            gl.EndQuery(0x88BF);
            pending = true;
        }
    }
    void measure() {
        bindFields();
        uniforms(reduce);
        dispatch(std::max(cells(), settings.count));
        uniforms(finalReduce);
        dispatch(128);
        gl.MemoryBarrier(READBACK_BARRIER);
        gl.BindBuffer(SSBO, reduction);
        gl.GetBufferSubData(SSBO, 0, sizeof(metrics), &metrics);
    }
    bool healthy() const {
        return metrics.population[2] == 0 && metrics.ranges[0] >= 0 && metrics.ranges[2] < 1e-4f &&
               std::isfinite(metrics.chemical[0]) && std::isfinite(metrics.chemical[1]) &&
               std::isfinite(metrics.chemical[2]) &&
               metrics.population[0] + metrics.population[1] == static_cast<float>(settings.count);
    }
    std::vector<Agent> agentSnapshot() {
        std::vector<Agent> data(settings.count);
        gl.MemoryBarrier(READBACK_BARRIER);
        gl.BindBuffer(SSBO, agents);
        gl.GetBufferSubData(SSBO, 0, data.size() * sizeof(Agent), data.data());
        return data;
    }
    std::vector<F4> fieldSnapshot() {
        std::vector<F4> data(cells());
        bindFields();
        gl.MemoryBarrier(0x100);
        glGetTexImage(TEXTURE3D, 0, GL_RGBA, GL_FLOAT, data.data());
        return data;
    }
    std::vector<F4> environmentSnapshot() {
        std::vector<F4> data(cells());
        gl.MemoryBarrier(READBACK_BARRIER);
        gl.BindBuffer(SSBO, environment);
        gl.GetBufferSubData(SSBO, 0, data.size() * sizeof(F4), data.data());
        return data;
    }
    // Readback/upload helpers below are only used by the verification entry point.
    void uploadAgents(const std::vector<Agent> &data) {
        if (data.size() != static_cast<size_t>(settings.count))
            throw std::runtime_error("Agent test size mismatch");
        gl.MemoryBarrier(READBACK_BARRIER);
        gl.BindBuffer(SSBO, agents);
        gl.BufferSubData(SSBO, 0, data.size() * sizeof(Agent), data.data());
    }
    void uploadField(const std::vector<F4> &data) {
        if (data.size() != static_cast<size_t>(cells()))
            throw std::runtime_error("Field test size mismatch");
        bindFields();
        gl.MemoryBarrier(0x100);
        gl.TexSubImage3D(TEXTURE3D, 0, 0, 0, 0, settings.n, settings.n, settings.n, GL_RGBA, GL_FLOAT,
                         data.data());
    }
    void uploadEnvironment(const std::vector<F4> &data) {
        if (data.size() != static_cast<size_t>(cells()))
            throw std::runtime_error("Environment test size mismatch");
        gl.MemoryBarrier(READBACK_BARRIER);
        gl.BindBuffer(SSBO, environment);
        gl.BufferSubData(SSBO, 0, data.size() * sizeof(F4), data.data());
    }
    void diffuseOnly() {
        bindFields();
        uniforms(clear);
        dispatch(cells());
        uniforms(diffuse);
        dispatch(cells());
        front = 1 - front;
        bindFields();
    }
    void exportState(const std::filesystem::path &path) {
        auto data = agentSnapshot();
        std::ofstream out(path);
        out << std::setprecision(9);
        out << "# Artificial Life Lab 3D; periodic unit cube; fixed population\n# time=" << time
            << ", grid=" << settings.n << ", scene=" << settings.scene << "\n";
        out << "id,species,x,y,z,dx,dy,dz,age\n";
        for (size_t i = 0; i < data.size(); ++i) {
            auto &a = data[i];
            out << i << ',' << a.p[3];
            for (int k = 0; k < 3; ++k)
                out << ',' << a.p[k];
            for (float f : a.d)
                out << ',' << f;
            out << '\n';
        }
        if (!out)
            throw std::runtime_error("Cannot write agent CSV.");
    }
    void draw(const Camera &camera, int width, int height) {
        bindFields();
        gl.MemoryBarrier(0x1 | 0x8);
        int w = std::max(1, (width + 1) / 2), h = std::max(1, (height + 1) / 2);
        gl.BindFramebuffer(0x8D40, fbo);
        if (w != renderW || h != renderH) {
            renderW = w;
            renderH = h;
            glBindTexture(GL_TEXTURE_2D, renderTexture);
            glTexImage2D(GL_TEXTURE_2D, 0, 0x8058, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            gl.FramebufferTexture2D(0x8D40, 0x8CE0, GL_TEXTURE_2D, renderTexture, 0);
            if (gl.CheckFramebufferStatus(0x8D40) != 0x8CD5)
                throw std::runtime_error("Volume framebuffer incomplete.");
        }
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_BLEND);
        glViewport(0, 0, w, h);
        gl.UseProgram(volume);
        auto vector = [&](const char *name, V3 v) { gl.vector(volume, name, v.x, v.y, v.z); };
        vector("eye", camera.eye());
        vector("forward", camera.forward());
        vector("right", camera.right());
        vector("up", camera.up());
        gl.scalar(volume, "aspect", static_cast<float>(width) / height);
        gl.scalar(volume, "opacity", settings.opacity);
        gl.scalar(volume, "cut", settings.cut);
        gl.integer(volume, "viewMode", settings.view);
        gl.BindVertexArray(gl.vao);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        gl.BindFramebuffer(0x8CA8, fbo);
        gl.BindFramebuffer(0x8CA9, 0);
        gl.BlitFramebuffer(0, 0, w, h, panelWidth, 64, panelWidth + width, 64 + height, GL_COLOR_BUFFER_BIT,
                           GL_LINEAR);
        gl.BindFramebuffer(0x8D40, 0);
        glViewport(panelWidth, 64, width, height);
        auto view = camera.view(), projection = perspective(static_cast<float>(width) / height);
        if (settings.view == 0 || settings.view == 2) {
            gl.UseProgram(points);
            gl.matrix(points, "view", view.v.data());
            gl.matrix(points, "projection", projection.v.data());
            gl.scalar(points, "cut", settings.cut);
            gl.integer(points, "viewMode", settings.view);
            glEnable(GL_BLEND);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE);
            glEnable(0x8642);
            gl.BindVertexArray(agentVao);
            glDrawArrays(GL_POINTS, 0, settings.count);
        }
        gl.UseProgram(box);
        gl.matrix(box, "view", view.v.data());
        gl.matrix(box, "projection", projection.v.data());
        gl.integer(box, "brushOn", settings.brushOn);
        gl.scalar(box, "brushRadius", settings.brushRadius);
        gl.vector(box, "brushPosition", settings.brushPosition.x, settings.brushPosition.y,
                  settings.brushPosition.z);
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        gl.BindVertexArray(gl.vao);
        glDrawArrays(GL_LINES, 0, 30);
        glDisable(GL_BLEND);
    }
};
void capture(const std::filesystem::path &path, int x, int y, int width, int height) {
    int stride = (width * 3 + 3) & ~3;
    std::vector<unsigned char> pixels(static_cast<size_t>(stride) * height);
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    glReadPixels(x, y, width, height, GL_BGR_EXT, GL_UNSIGNED_BYTE, pixels.data());
    BITMAPFILEHEADER header{};
    BITMAPINFOHEADER info{};
    header.bfType = 0x4d42;
    header.bfOffBits = sizeof(header) + sizeof(info);
    header.bfSize = header.bfOffBits + static_cast<DWORD>(pixels.size());
    info.biSize = sizeof(info);
    info.biWidth = width;
    info.biHeight = height;
    info.biPlanes = 1;
    info.biBitCount = 24;
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(&header), sizeof(header));
    out.write(reinterpret_cast<const char *>(&info), sizeof(info));
    out.write(reinterpret_cast<const char *>(pixels.data()), pixels.size());
    if (!out)
        throw std::runtime_error("Unable to save framebuffer image.");
}

struct App {
    GL gl;
    std::unique_ptr<Simulation> sim;
    Camera camera;
    HWND window{}, status{}, pause{}, combos[5]{}, sliders[7]{}, labels[7]{};
    HFONT font{};
    int width = 1360, height = 1000;
    bool running = true, paused = false, single = false, orbit = false, dragging = false, planeReady = false;
    POINT previous{};
    V3 planePoint{}, planeNormal{};
    float fps = 0;
    ~App() {
        sim.reset();
        if (font)
            DeleteObject(font);
    }
    HWND control(const wchar_t *kind, const std::wstring &text, DWORD style, int x, int y, int w, int h,
                 int id = 0) {
        auto item = CreateWindowExW(0, kind, text.c_str(), WS_CHILD | WS_VISIBLE | style, x, y, w, h, window,
                                    reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)),
                                    GetModuleHandleW(nullptr), nullptr);
        SendMessageW(item, WM_SETFONT, reinterpret_cast<WPARAM>(font), TRUE);
        return item;
    }
    HWND combo(const wchar_t *label, int y, int id, std::initializer_list<const wchar_t *> items) {
        control(L"STATIC", label, 0, 18, y, 250, 21);
        auto c = control(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_TABSTOP, 18, y + 22, 250, 180, id);
        for (auto item : items)
            SendMessageW(c, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(item));
        SendMessageW(c, CB_SETCURSEL, 0, 0);
        return c;
    }
    void controls() {
        font = CreateFontW(-16, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS,
                           CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH, L"Segoe UI");
        control(L"STATIC", L"ARTIFICIAL LIFE / 3D GPU", 0, 18, 14, 255, 27);
        control(L"STATIC", L"Agents, chemistry and spatial networks", 0, 18, 43, 255, 24);
        combos[0] = combo(L"Experiment (resets)", 76, 10,
                          {L"One species / trail networks", L"Two competing species", L"3D food network",
                           L"Porous obstacle maze"});
        combos[1] =
            combo(L"Agents (resets)", 136, 11, {L"16,384 / fast", L"65,536 / balanced", L"131,072 / dense"});
        SendMessageW(combos[1], CB_SETCURSEL, 1, 0);
        combos[2] = combo(L"Volume resolution (resets)", 196, 12,
                          {L"32 x 32 x 32", L"64 x 64 x 64", L"96 x 96 x 96"});
        SendMessageW(combos[2], CB_SETCURSEL, 1, 0);
        combos[3] = combo(
            L"View", 256, 13,
            {L"Volume + agents", L"Chemical volume", L"Agents only", L"XY slice", L"XZ slice", L"YZ slice"});
        combos[4] = combo(L"3D brush", 316, 14,
                          {L"Persistent food source", L"Solid obstacle", L"Erase environment and trails"});
        int values[]{30, 75, 32, 50, 100, 50, 35};
        for (int i = 0; i < 7; ++i) {
            labels[i] = control(L"STATIC", L"", 0, 18, 380 + i * 52, 250, 22);
            sliders[i] =
                control(TRACKBAR_CLASSW, L"", TBS_HORZ | WS_TABSTOP, 12, 402 + i * 52, 260, 29, 20 + i);
            SendMessageW(sliders[i], TBM_SETRANGE, TRUE, MAKELPARAM(0, 100));
            SendMessageW(sliders[i], TBM_SETPOS, TRUE, values[i]);
        }
        pause = control(L"BUTTON", L"Pause", BS_PUSHBUTTON | WS_TABSTOP, 18, 755, 116, 32, 30);
        control(L"BUTTON", L"Reset", BS_PUSHBUTTON | WS_TABSTOP, 148, 755, 120, 32, 31);
        control(L"BUTTON", L"Single step", BS_PUSHBUTTON | WS_TABSTOP, 18, 797, 116, 32, 32);
        control(L"BUTTON", L"Fit view", BS_PUSHBUTTON | WS_TABSTOP, 148, 797, 120, 32, 33);
        control(L"BUTTON", L"Export agents CSV...", BS_PUSHBUTTON | WS_TABSTOP, 18, 839, 250, 30, 34);
        control(L"STATIC",
                L"LMB: paint in the selected plane\nRMB: orbit   Wheel: zoom\nSpace: pause   R: reset   N: "
                L"step\nPeriodic volume; fixed population",
                0, 18, 880, 255, 78);
        status = control(L"STATIC", L"Initializing...", 0, panelWidth + 12, height - 58,
                         width - panelWidth - 24, 54);
        updateSliders();
        fit();
    }
    void fit() {
        camera = Camera{};
        if (sim->settings.view == 3) {
            camera.yaw = 0;
            camera.pitch = 0;
        }
        if (sim->settings.view == 4) {
            camera.yaw = 0;
            camera.pitch = 1.45f;
        }
        if (sim->settings.view == 5) {
            camera.yaw = 1.5707963f;
            camera.pitch = 0;
        }
    }
    void updateSliders() {
        if (!sim)
            return;
        int v[7]{};
        for (int i = 0; i < 7; ++i)
            v[i] = static_cast<int>(SendMessageW(sliders[i], TBM_GETPOS, 0, 0));
        auto &s = sim->settings;
        s.sensor = .02f + .0012f * v[0];
        s.decay = 2.1f - .02f * v[1];
        s.diffusion = .00001f + .0000044f * v[2];
        s.opacity = .5f + .11f * v[3];
        s.cut = .01f * v[4];
        s.depth = -.45f + .009f * v[5];
        s.brushRadius = .02f + .001f * v[6];
        std::wstring text[]{std::format(L"Sensor distance: {:.3f}", s.sensor),
                            std::format(L"Trail decay: {:.2f} / second", s.decay),
                            std::format(L"Diffusivity: {:.6f}", s.diffusion),
                            std::format(L"Volume exposure: {:.2f}", s.opacity),
                            std::format(L"Z cut / slice position: {:.2f}", s.cut),
                            std::format(L"Brush plane depth: {:+.2f}", s.depth),
                            std::format(L"Brush radius: {:.3f}", s.brushRadius)};
        for (int i = 0; i < 7; ++i)
            SetWindowTextW(labels[i], text[i].c_str());
    }
    void resize() {
        RECT r{};
        GetClientRect(window, &r);
        width = r.right;
        height = r.bottom;
        if (status)
            MoveWindow(status, panelWidth + 12, height - 58, std::max(1, width - panelWidth - 24), 54, TRUE);
    }
    void toggle() {
        paused = !paused;
        SetWindowTextW(pause, paused ? L"Resume" : L"Pause");
    }
    void advanceOne() {
        sim->tick();
        single = false;
    }
    void command(int id, int code) {
        if (!sim)
            return;
        auto &s = sim->settings;
        if (id >= 10 && id <= 14 && code == CBN_SELCHANGE) {
            int v = static_cast<int>(SendMessageW(combos[id - 10], CB_GETCURSEL, 0, 0));
            if (id == 10)
                s.scene = v;
            if (id == 11)
                s.count = std::array{16384, 65536, 131072}[v];
            if (id == 12)
                s.n = std::array{32, 64, 96}[v];
            if (id == 13) {
                int old = s.view;
                s.view = v;
                if ((old >= 3) != (v >= 3)) {
                    SendMessageW(sliders[4], TBM_SETPOS, TRUE, v >= 3 ? 50 : 100);
                    updateSliders();
                }
                stop();
                fit();
            }
            if (id == 14)
                s.brushMode = v;
            if (id <= 12) {
                stop();
                sim->reset();
            }
        }
        if (id == 30)
            toggle();
        if (id == 31) {
            stop();
            single = false;
            sim->reset();
        }
        if (id == 32) {
            paused = true;
            single = true;
            SetWindowTextW(pause, L"Resume");
        }
        if (id == 33) {
            stop();
            fit();
        }
        if (id == 34) {
            wchar_t filename[MAX_PATH] = L"ArtificialLife-agents.csv";
            OPENFILENAMEW dialog{};
            dialog.lStructSize = sizeof(dialog);
            dialog.hwndOwner = window;
            dialog.lpstrFilter = L"CSV files\0*.csv\0All files\0*.*\0";
            dialog.lpstrFile = filename;
            dialog.nMaxFile = MAX_PATH;
            dialog.lpstrDefExt = L"csv";
            dialog.Flags = OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
            if (GetSaveFileNameW(&dialog))
                try {
                    sim->exportState(filename);
                } catch (const std::exception &e) {
                    MessageBoxA(window, e.what(), "Agent export", MB_ICONERROR);
                }
        }
    }
    bool inCanvas(int x, int y) const {
        return x > panelWidth && x < width && y >= 0 && y < height - 64;
    }
    V3 ray(int x, int y) const {
        float w = static_cast<float>(std::max(1, width - panelWidth)),
              h = static_cast<float>(std::max(1, height - 64));
        return camera.ray(2 * (x - panelWidth) / w - 1, 1 - 2 * y / h, w / h);
    }
    void paint(int x, int y) {
        if (!sim)
            return;
        if (!planeReady) {
            planeNormal = camera.forward();
            planePoint = camera.target + planeNormal * sim->settings.depth;
            if (sim->settings.view >= 3) {
                int axis = sim->settings.view == 3 ? 2 : (sim->settings.view == 4 ? 1 : 0);
                float normal[3]{}, point[3]{};
                normal[axis] = 1;
                point[axis] = sim->settings.cut - .5f;
                planeNormal = {normal[0], normal[1], normal[2]};
                planePoint = {point[0], point[1], point[2]};
            }
            planeReady = true;
        }
        auto d = ray(x, y);
        float denominator = d.dot(planeNormal);
        float t =
            std::abs(denominator) > 1e-6f ? (planePoint - camera.eye()).dot(planeNormal) / denominator : -1;
        V3 p = camera.eye() + d * t + V3{.5f, .5f, .5f};
        sim->settings.brushOn =
            inCanvas(x, y) && t > 0 && p.x >= 0 && p.x < 1 && p.y >= 0 && p.y < 1 && p.z >= 0 && p.z < 1;
        if (sim->settings.brushOn) {
            sim->settings.brushPosition = p;
            sim->paintBrush();
        }
    }
    void mouse(int x, int y) {
        if (orbit) {
            camera.yaw += (x - previous.x) * .007f;
            camera.pitch = std::clamp(camera.pitch + (y - previous.y) * .007f, -1.45f, 1.45f);
        }
        if (dragging)
            paint(x, y);
        previous = {x, y};
    }
    void stop() {
        dragging = false;
        orbit = false;
        planeReady = false;
        if (sim)
            sim->settings.brushOn = false;
        if (GetCapture() == window)
            ReleaseCapture();
    }
    void draw() {
        glViewport(0, 0, width, height);
        glClearColor(.012f, .018f, .032f, 1);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glEnable(GL_SCISSOR_TEST);
        glScissor(0, 0, panelWidth, height);
        glClearColor(246.f / 255, 248.f / 255, 252.f / 255, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glDisable(GL_SCISSOR_TEST);
        sim->draw(camera, std::max(1, width - panelWidth), std::max(1, height - 64));
    }
    void updateStatus() {
        sim->measure();
        if (!sim->healthy()) {
            paused = true;
            SetWindowTextW(pause, L"Resume");
        }
        auto &m = sim->metrics;
        auto &s = sim->settings;
        auto text = std::format(
            L"{} agents | {} cubed voxels | GPU {:.2f} ms | {:.0f} fps | time {:.2f}\nMean trail A/B {:.3f} "
            L"/ {:.3f} | food {:.3f} | walls {:.1f}% | trapped {:.0f}{}",
            s.count, s.n, sim->gpuMs, fps, sim->time, m.chemical[0] / sim->cells(),
            m.chemical[1] / sim->cells(), m.chemical[2] / sim->cells(), 100 * m.chemical[3] / sim->cells(),
            m.population[3], sim->healthy() ? L"" : L" | INVALID: reset required");
        SetWindowTextW(status, text.c_str());
    }
};
LRESULT CALLBACK windowProc(HWND hwnd, UINT message, WPARAM w, LPARAM l) {
    auto app = reinterpret_cast<App *>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    if (message == WM_NCCREATE) {
        app = static_cast<App *>(reinterpret_cast<CREATESTRUCTW *>(l)->lpCreateParams);
        app->window = hwnd;
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(app));
    }
    if (app) {
        switch (message) {
        case WM_CLOSE:
            app->running = false;
            return 0;
        case WM_SIZE:
            app->resize();
            return 0;
        case WM_ERASEBKGND:
            return 1;
        case WM_GETMINMAXINFO:
            reinterpret_cast<MINMAXINFO *>(l)->ptMinTrackSize = {1080, 760};
            return 0;
        case WM_COMMAND:
            app->command(LOWORD(w), HIWORD(w));
            return 0;
        case WM_HSCROLL:
            app->updateSliders();
            return 0;
        case WM_LBUTTONDOWN:
            if (app->inCanvas(GET_X_LPARAM(l), GET_Y_LPARAM(l))) {
                app->dragging = true;
                SetCapture(hwnd);
                app->paint(GET_X_LPARAM(l), GET_Y_LPARAM(l));
            }
            return 0;
        case WM_RBUTTONDOWN:
            if (app->inCanvas(GET_X_LPARAM(l), GET_Y_LPARAM(l))) {
                app->orbit = true;
                app->previous = {GET_X_LPARAM(l), GET_Y_LPARAM(l)};
                SetCapture(hwnd);
            }
            return 0;
        case WM_LBUTTONUP:
        case WM_RBUTTONUP:
        case WM_CAPTURECHANGED:
            app->stop();
            return 0;
        case WM_MOUSEMOVE:
            app->mouse(GET_X_LPARAM(l), GET_Y_LPARAM(l));
            return 0;
        case WM_MOUSEWHEEL:
            app->camera.distance =
                std::clamp(app->camera.distance * std::exp(-GET_WHEEL_DELTA_WPARAM(w) * .001f), 1.1f, 6.f);
            return 0;
        case WM_CTLCOLORSTATIC:
            SetTextColor(reinterpret_cast<HDC>(w), RGB(30, 40, 55));
            SetBkColor(reinterpret_cast<HDC>(w), RGB(240, 242, 246));
            return reinterpret_cast<LRESULT>(GetSysColorBrush(COLOR_BTNFACE));
        }
    }
    return DefWindowProcW(hwnd, message, w, l);
}

bool check(Simulation &sim, std::ostream &out, const std::string &name) {
    sim.measure();
    bool ok = sim.healthy();
    out << name << ": " << (ok ? "PASS" : "FAIL") << " population=" << sim.metrics.population[0] << '/'
        << sim.metrics.population[1] << " invalid=" << sim.metrics.population[2]
        << " trapped=" << sim.metrics.population[3] << " chemical=" << sim.metrics.chemical[0] << '/'
        << sim.metrics.chemical[1] << " food=" << sim.metrics.chemical[2] << " GPUms=" << sim.gpuMs << '\n';
    return ok;
}
bool gpuTests(App &app, const std::filesystem::path &folder) {
    std::ofstream out(folder / "ArtificialLife3D-tests.txt");
    out << std::setprecision(10) << app.gl.driver << '\n';
    bool all = true;
    auto &sim = *app.sim;
    auto require = [&](bool ok, const std::string &name) {
        out << name << ": " << (ok ? "PASS" : "FAIL") << '\n';
        out.flush();
        all = all && ok;
    };
    auto pump = [&]() {
        MSG msg{};
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        if (!app.running)
            throw std::runtime_error("Tests cancelled.");
    };
    auto empty = [&](int n = 9, int count = 1) {
        sim.settings = Settings{};
        sim.settings.n = n;
        sim.settings.count = count;
        sim.settings.scene = -1;
        sim.reset();
    };
    auto sum = [](const std::vector<F4> &f, int channel) {
        double s = 0;
        for (auto v : f)
            s += v[channel];
        return s;
    };
    auto maxDifference = [](const auto &a, const auto &b) {
        auto pa = reinterpret_cast<const unsigned char *>(a.data()),
             pb = reinterpret_cast<const unsigned char *>(b.data());
        return std::equal(pa, pa + a.size() * sizeof(a[0]), pb);
    };
    auto frame = [&]() {
        app.draw();
        glFinish();
        std::vector<unsigned char> pixels(static_cast<size_t>(app.width - panelWidth) * (app.height - 64) *
                                          4);
        glReadPixels(panelWidth, 64, app.width - panelWidth, app.height - 64, GL_RGBA, GL_UNSIGNED_BYTE,
                     pixels.data());
        std::uint64_t hash = 1469598103934665603ull;
        for (auto p : pixels) {
            hash ^= p;
            hash *= 1099511628211ull;
        }
        return hash;
    };
    auto picture = [&](const std::string &name) {
        app.draw();
        glFinish();
        capture(folder / (name + ".bmp"), panelWidth, 64, app.width - panelWidth, app.height - 64);
    };
    constexpr double h = 1. / 60;
    // A separate double stencil verifies periodic indexing, all three axes and no-flux faces.
    for (bool walls : {false, true}) {
        empty();
        const int n = sim.settings.n;
        std::vector<F4> f(sim.cells()), env(sim.cells());
        for (int z = 0; z < n; ++z)
            for (int y = 0; y < n; ++y)
                for (int x = 0; x < n; ++x) {
                    int i = x + n * (y + n * z);
                    bool solid = walls && x == 4 && y != 4;
                    env[i][1] = solid ? 1.f : 0.f;
                    f[i] = solid ? F4{0, 0, 0, 1}
                                 : F4{.2f + .001f * (i % 23), .03f * (i % 7), .4f + .01f * (i % 13), 0};
                }
        sim.uploadField(f);
        sim.uploadEnvironment(env);
        sim.diffuseOnly();
        auto result = sim.fieldSnapshot();
        double error = 0;
        for (int z = 0; z < n; ++z)
            for (int y = 0; y < n; ++y)
                for (int x = 0; x < n; ++x) {
                    int i = x + n * (y + n * z);
                    if (env[i][1] > .5f)
                        continue;
                    for (int c = 0; c < 3; ++c) {
                        double lap = 0;
                        for (int axis = 0; axis < 3; ++axis)
                            for (int sign : {-1, 1}) {
                                int q[]{x, y, z};
                                q[axis] = (q[axis] + sign + n) % n;
                                int j = q[0] + n * (q[1] + n * q[2]);
                                if (env[j][1] < .5f)
                                    lap += static_cast<double>(f[j][c]) - f[i][c];
                            }
                        double expected =
                            f[i][c] + lap * (c == 2 ? .0007 : sim.settings.diffusion) * h * n * n;
                        if (c < 2)
                            expected *= std::exp(-sim.settings.decay * h);
                        error = std::max(error, std::abs(result[i][c] - expected));
                    }
                }
        out << "Double 3D stencil max error, walls=" << walls << ": " << error << '\n';
        require(error < 2e-7, "Double-precision diffusion oracle / partial workgroup");
        require(std::abs(sum(result, 0) - sum(f, 0) * std::exp(-sim.settings.decay * h)) < 2e-5 &&
                    std::abs(sum(result, 2) - sum(f, 2)) < 2e-5,
                "Diffusion mass balance and exponential trail decay");
    }
    empty(8);
    sim.settings.decay = 0;
    std::vector<F4> impulse(sim.cells());
    impulse[0][0] = 1;
    sim.uploadField(impulse);
    sim.diffuseOnly();
    auto spread = sim.fieldSnapshot();
    float r = sim.settings.diffusion / 60 * 64;
    require(std::abs(spread[7][0] - r) < 1e-7 && std::abs(spread[7 * 8][0] - r) < 1e-7 &&
                std::abs(spread[7 * 64][0] - r) < 1e-7 && std::abs(sum(spread, 0) - 1) < 2e-7,
            "Periodic diffusion wraps X, Y and Z");
    empty(9);
    std::vector<F4> isolated(sim.cells()), barriers(sim.cells());
    int center = 4 + 9 * (4 + 9 * 4);
    isolated[center][0] = 1;
    for (int offset : {-1, 1, -9, 9, -81, 81}) {
        barriers[center + offset][1] = 1;
        isolated[center + offset][3] = 1;
    }
    sim.settings.decay = 0;
    sim.uploadField(isolated);
    sim.uploadEnvironment(barriers);
    for (int i = 0; i < 20; ++i)
        sim.diffuseOnly();
    auto sealed = sim.fieldSnapshot();
    require(std::abs(sealed[center][0] - 1) < 1e-7 && std::abs(sum(sealed, 0) - 1) < 1e-7,
            "Solid faces prevent chemical leakage");
    empty(8, 257);
    std::vector<Agent> together(257, Agent{{.51f, .51f, .51f, 0}, {1, 0, 0, 0}});
    sim.uploadAgents(together);
    sim.tick();
    sim.measure();
    double expected = .2 * h * sim.cells();
    require(sim.metrics.ranges[3] == 257 && std::abs(sim.metrics.chemical[0] - expected) < 2e-6,
            "Integer atomic deposition under cell contention");
    sim.tick();
    sim.measure();
    require(std::abs(sim.metrics.chemical[0] - expected * (1 + std::exp(-sim.settings.decay * h))) < 3e-6 &&
                sim.metrics.ranges[3] == 257,
            "Deposits clear between ticks; field ping-pong balance");
    empty(8);
    sim.uploadAgents({Agent{{.999f, .5f, .5f, 0}, {1, 0, 0, 0}}});
    sim.tick();
    auto wrap = sim.agentSnapshot();
    require(wrap[0].p[0] < .01f && wrap[0].p[0] >= 0, "Agent motion crosses the periodic boundary");
    for (bool periodicWall : {false, true}) {
        empty(32);
        std::vector<F4> obstacle(sim.cells());
        Agent a = periodicWall ? Agent{{.9995f, .51f, .51f, 0}, {1, 0, 0, 0}}
                               : Agent{{.4995f, .4998f, .51f, 0}, {.70710678f, .70710678f, 0, 0}};
        int solid = (periodicWall ? 0 : 15) + 32 * (16 + 32 * 16);
        obstacle[solid][1] = 1;
        sim.uploadEnvironment(obstacle);
        sim.uploadAgents({a});
        sim.tick();
        auto stopped = sim.agentSnapshot()[0];
        require((xyz(stopped.p) - xyz(a.p)).length() == 0 && stopped.d[0] < 0,
                periodicWall ? "Solid voxel collision across periodic seam"
                             : "Voxel traversal blocks a diagonal solid corner");
    }
    // Identical seeds isolate steering response from the deterministic directional jitter.
    std::array<float, 3> headingZ{};
    for (int mode = 0; mode < 3; ++mode) {
        empty(32);
        sim.settings.sensor = .1f;
        std::vector<F4> field(sim.cells());
        if (mode > 0)
            for (int i = 0; i < sim.cells(); ++i)
                field[i][mode == 1 ? 0 : 1] = static_cast<float>(i / (32 * 32)) / 32;
        sim.uploadField(field);
        sim.uploadAgents({Agent{{.5f, .5f, .5f, 0}, {1, 0, 0, 0}}});
        sim.tick();
        headingZ[mode] = sim.agentSnapshot()[0].d[2];
    }
    out << "Heading Z: neutral=" << headingZ[0] << " own=" << headingZ[1] << " competitor=" << headingZ[2]
        << '\n';
    require(headingZ[1] > headingZ[0] + .04f && headingZ[2] < headingZ[0] - .04f,
            "Three-dimensional sensing and competing-trail repulsion");
    empty(8, 129);
    std::vector<F4> food(sim.cells(), F4{0, 0, 1, 0});
    sim.uploadField(food);
    sim.tick();
    auto eaten = sim.fieldSnapshot();
    require(sum(eaten, 2) < sum(food, 2) - .01, "Agents consume finite food");
    empty(8);
    std::vector<F4> env(sim.cells(), F4{.2f, 0, 0, 0});
    food.assign(sim.cells(), F4{0, 0, .6f, 0});
    sim.uploadEnvironment(env);
    sim.uploadField(food);
    sim.diffuseOnly();
    auto fed = sim.fieldSnapshot();
    require(std::abs(fed[0][2] - (.6 + h * 1.5 * .2 * (3 - .6))) < 1e-6,
            "Persistent food-source replenishment");
    empty(32, 129);
    sim.settings.brushOn = true;
    sim.settings.brushPosition = {.51f, .51f, .51f};
    sim.settings.brushRadius = .1f;
    sim.settings.brushMode = 1;
    sim.paintBrush();
    auto brush = sim.environmentSnapshot();
    int painted = 0;
    for (auto e : brush)
        painted += e[1] > .5f;
    require(painted > 50 && painted < 200, "Volumetric obstacle brush");
    sim.uploadAgents(std::vector<Agent>(129, Agent{{.51f, .51f, .51f, 0}, {1, 0, 0, 0}}));
    sim.tick();
    sim.measure();
    require(sim.healthy() && sim.metrics.population[3] == 0,
            "Relocate agents enclosed by newly painted obstacles");
    sim.settings.brushMode = 0;
    sim.paintBrush();
    brush = sim.environmentSnapshot();
    require(brush[16 + 32 * (16 + 32 * 16)][0] == 1 && brush[16 + 32 * (16 + 32 * 16)][1] == 0,
            "Food brush replaces an obstacle");
    sim.settings.brushMode = 2;
    sim.paintBrush();
    sim.measure();
    require(sim.metrics.chemical[3] == 0, "Erase removes solid voxels");
    empty(16, 257);
    for (int i = 0; i < 24; ++i)
        sim.tick();
    auto deterministicAgents = sim.agentSnapshot();
    auto deterministicField = sim.fieldSnapshot();
    sim.reset();
    for (int i = 0; i < 24; ++i)
        sim.tick();
    require(maxDifference(deterministicAgents, sim.agentSnapshot()) &&
                maxDifference(deterministicField, sim.fieldSnapshot()),
            "Bit-identical reset and replay on this driver");
    for (int scene = 0; scene < 4; ++scene) {
        sim.settings = Settings{};
        sim.settings.n = 32;
        sim.settings.count = 16384;
        sim.settings.scene = scene;
        sim.reset();
        auto initial = sim.agentSnapshot();
        for (int tick = 0; tick < 360; ++tick) {
            sim.tick();
            if (tick % 30 == 0)
                pump();
        }
        all = check(sim, out, "Scene " + std::to_string(scene) + " / 360 ticks") && all;
        auto final = sim.agentSnapshot();
        double displacement = 0;
        V3 low{1, 1, 1}, high{};
        for (size_t i = 0; i < final.size(); ++i) {
            auto p = xyz(final[i].p);
            displacement += (p - xyz(initial[i].p)).length();
            low = {std::min(low.x, p.x), std::min(low.y, p.y), std::min(low.z, p.z)};
            high = {std::max(high.x, p.x), std::max(high.y, p.y), std::max(high.z, p.z)};
        }
        require(displacement / final.size() > .03 && (high - low).x > .3 && (high - low).y > .3 &&
                    (high - low).z > .3,
                "Moving agents occupy a three-dimensional volume");
        require(sim.metrics.chemical[0] > 1 && sim.metrics.population[3] == 0 &&
                    (scene == 1 ? sim.metrics.chemical[1] > 1 : sim.metrics.chemical[1] == 0),
                "Species-specific fields and obstacle exclusion");
        sim.settings.view = 0;
        app.fit();
        picture("Life-scene" + std::to_string(scene));
    }
    sim.exportState(folder / "ArtificialLife-agents.csv");
    std::ifstream csv(folder / "ArtificialLife-agents.csv");
    std::string line;
    int rows = 0;
    while (std::getline(csv, line))
        ++rows;
    require(rows == sim.settings.count + 3, "Full agent CSV export");
    std::array<std::uint64_t, 6> hashes{};
    for (int view = 0; view < 6; ++view) {
        sim.settings.view = view;
        sim.settings.cut = view >= 3 ? .5f : 1.f;
        app.fit();
        hashes[view] = frame();
        picture("Life-view" + std::to_string(view));
    }
    bool unique = true;
    for (int a = 0; a < 6; ++a)
        for (int b = 0; b < a; ++b)
            unique = unique && hashes[a] != hashes[b];
    require(unique, "Volume, agents and all three slice planes render differently");
    sim.settings.view = 0;
    sim.settings.cut = 1;
    app.fit();
    auto original = frame();
    app.camera.yaw += .6f;
    auto orbited = frame();
    require(orbited != original, "Perspective camera orbit");
    sim.settings.cut = .45f;
    require(frame() != orbited, "Volume cutaway");
    app.fit();
    sim.settings.depth = 0;
    app.paint(panelWidth + (app.width - panelWidth) / 2, (app.height - 64) / 2);
    require(sim.settings.brushOn && (sim.settings.brushPosition - V3{.5f, .5f, .5f}).length() < .01f,
            "3D cursor ray-plane intersection");
    app.stop();
    require(!sim.settings.brushOn && !app.planeReady, "Pointer release stops painting");
    sim.settings.view = 3;
    sim.settings.cut = .7f;
    app.fit();
    app.paint(panelWidth + (app.width - panelWidth) / 2, (app.height - 64) / 2);
    require(sim.settings.brushOn && std::abs(sim.settings.brushPosition.z - .7f) < 1e-5,
            "Slice painting uses the visible slice plane");
    app.stop();
    auto step = sim.steps;
    app.command(32, 0);
    app.advanceOne();
    require(app.paused && !app.single && sim.steps == step + 1, "Native single-step control");
    SendMessageW(app.combos[1], CB_SETCURSEL, 0, 0);
    app.command(11, CBN_SELCHANGE);
    require(sim.steps == 0 && sim.settings.count == 16384, "Population selector resets state");
    sim.tick();
    SendMessageW(app.sliders[0], TBM_SETPOS, TRUE, 100);
    app.updateSliders();
    require(sim.steps == 1 && std::abs(sim.settings.sensor - .14f) < 1e-6,
            "Sensor slider preserves the running state");
    for (int n : {64, 96}) {
        sim.settings = Settings{};
        sim.settings.n = n;
        sim.settings.count = 131072;
        sim.settings.scene = 1;
        sim.settings.diffusion = .00045f;
        sim.settings.decay = .1f;
        sim.reset();
        for (int i = 0; i < 16; ++i)
            sim.tick();
        all = check(sim, out, "Maximum population / grid " + std::to_string(n)) && all;
        require(sim.metrics.population[0] == 65536 && sim.metrics.population[1] == 65536 &&
                    sim.metrics.ranges[3] == 131072,
                "Both populations and all integer deposits retained");
        pump();
    }
    sim.settings = Settings{};
    sim.reset();
    app.fit();
    app.updateStatus();
    app.draw();
    glFinish();
    require(glGetError() == GL_NO_ERROR, "OpenGL error state");
    out << (all ? "ALL PASSED" : "FAILED") << '\n';
    return all;
}
} // namespace life
int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR args, int show) {
    using namespace life;
    std::wstring command = args;
    bool tests = command.find(L"--gpu-test") != std::wstring::npos,
         smoke = command.find(L"--smoke") != std::wstring::npos;
    auto folder = std::filesystem::current_path();
    try {
        SetProcessDPIAware();
        INITCOMMONCONTROLSEX cc{sizeof(cc), ICC_BAR_CLASSES};
        InitCommonControlsEx(&cc);
        App app;
        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.style = CS_OWNDC;
        wc.lpfnWndProc = windowProc;
        wc.hInstance = instance;
        wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
        wc.hbrBackground = GetSysColorBrush(COLOR_BTNFACE);
        wc.lpszClassName = L"ArtificialLife3DGPU";
        if (!RegisterClassExW(&wc))
            throw std::runtime_error("Window registration failed.");
        auto hwnd = CreateWindowExW(0, wc.lpszClassName, L"Artificial Life Lab / 3D GPU / OpenGL 4.3",
                                    WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN, CW_USEDEFAULT, CW_USEDEFAULT, 1360,
                                    1000, nullptr, nullptr, instance, &app);
        if (!hwnd)
            throw std::runtime_error("Window creation failed.");
        app.gl.initialize(hwnd);
        app.sim = std::make_unique<Simulation>(app.gl);
        app.controls();
        modern::apply(hwnd, panelWidth, 286, L"Artificial Life Lab", L"Agents and volumetric chemistry");
        app.resize();
        ShowWindow(hwnd, (tests || smoke) ? SW_SHOWNOACTIVATE : show);
        if (tests)
            return gpuTests(app, folder) ? 0 : 1;
        using Clock = std::chrono::steady_clock;
        auto last = Clock::now(), report = last;
        double elapsed = 0;
        int frames = 0, counter = 0;
        while (app.running) {
            MSG msg{};
            while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
                if (msg.message == WM_QUIT)
                    app.running = false;
                if (msg.message == WM_KEYDOWN && msg.hwnd == hwnd) {
                    if (msg.wParam == VK_ESCAPE)
                        app.running = false;
                    if (msg.wParam == VK_SPACE) {
                        app.toggle();
                        continue;
                    }
                    if (msg.wParam == 'R') {
                        app.command(31, 0);
                        continue;
                    }
                    if (msg.wParam == 'N') {
                        app.command(32, 0);
                        continue;
                    }
                }
                if (IsDialogMessageW(hwnd, &msg))
                    continue;
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            if (!app.running)
                break;
            auto now = Clock::now();
            elapsed = std::min(.05, elapsed + std::chrono::duration<double>(now - last).count());
            last = now;
            if (IsIconic(hwnd)) {
                Sleep(30);
                elapsed = 0;
                continue;
            }
            if (smoke)
                app.sim->tick();
            else if (app.single) {
                app.advanceOne();
                elapsed = 0;
            } else if (!app.paused && elapsed >= 1. / 60) {
                app.sim->tick();
                elapsed = 0;
            } else if (app.paused)
                elapsed = 0;
            app.draw();
            ++frames;
            ++counter;
            if (smoke && frames == 180) {
                std::ofstream out(folder / "Lab06_smoke.txt");
                out << app.gl.driver << "\n";
                bool ok = check(*app.sim, out, "3D artificial life smoke");
                capture(folder / "Lab06.bmp", panelWidth, 64, app.width - panelWidth, app.height - 64);
                auto error = glGetError();
                out << "OpenGL error: " << error << "\n";
                return ok && error == 0 ? 0 : 1;
            }
            SwapBuffers(app.gl.dc);
            if (now - report > std::chrono::milliseconds(500)) {
                app.fps = counter / static_cast<float>(std::chrono::duration<double>(now - report).count());
                counter = 0;
                report = now;
                app.updateStatus();
            }
            Sleep(1);
        }
        return 0;
    } catch (const std::exception &error) {
        if (tests || smoke) {
            std::ofstream out(folder / "ArtificialLife3D-error.txt");
            out << error.what();
        } else
            MessageBoxA(nullptr, error.what(), "Artificial Life Lab 3D", MB_ICONERROR);
        return 1;
    }
}
