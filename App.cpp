#include "App.hpp"
#include "ModernUI.hpp"
#include <commctrl.h>
#include <commdlg.h>
#include <windowsx.h>
#include <algorithm>
#include <cmath>
#include <format>
#include <initializer_list>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>

namespace life {
    namespace {
        constexpr int margin = 20, contentWidth = 280;          // panel content spans x = 20..300
        constexpr int buttonWidth = 130, buttonHeight = 32;     // two buttons per row: 20..150 and 170..300
        constexpr int cutSlider = 4;                            // index of "Z cut / slice position"
        constexpr float orbitSpeed = .007f, zoomSpeed = .001f, minDistance = 1.1f, maxDistance = 6.f;
        constexpr std::array populations{ 16384, 65536, 131072 };
        constexpr std::array resolutions{ 32, 64, 96 };

        int comboIndex(Id id) {
            return std::to_underlying(id) - std::to_underlying(Id::experiment);
        }

        LRESULT CALLBACK windowProc(HWND hwnd, UINT message, WPARAM w, LPARAM l) {
            auto* app = reinterpret_cast<App*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
            if (message == WM_NCCREATE) {
                app = static_cast<App*>(reinterpret_cast<CREATESTRUCTW*>(l)->lpCreateParams);
                app->window = hwnd;
                SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(app));
            }
            if (message == WM_GETMINMAXINFO) {
                reinterpret_cast<MINMAXINFO*>(l)->ptMinTrackSize = { minimumWidth, minimumHeight };
                return 0;
            }
            if (!app)
                return DefWindowProcW(hwnd, message, w, l);
            const int x = GET_X_LPARAM(l), y = GET_Y_LPARAM(l);
            switch (message) {
            case WM_CLOSE:
                app->running = false;
                return 0;
            case WM_SIZE:
                app->resize();
                return 0;
            case WM_ERASEBKGND:
                return 1; // the canvas and the panel are painted by OpenGL and the themed controls
            case WM_COMMAND:
                app->command(static_cast<Id>(LOWORD(w)), HIWORD(w));
                return 0;
            case WM_HSCROLL:
                app->readSliders();
                return 0;
            case WM_LBUTTONDOWN:
                if (app->inCanvas(x, y)) {
                    app->painting = true;
                    SetCapture(hwnd);
                    app->paint(x, y);
                }
                return 0;
            case WM_RBUTTONDOWN:
                if (app->inCanvas(x, y)) {
                    app->orbiting = true;
                    app->previous = { .x = x, .y = y };
                    SetCapture(hwnd);
                }
                return 0;
            case WM_LBUTTONUP:
            case WM_RBUTTONUP:
            case WM_CAPTURECHANGED:
                app->stopInteraction();
                return 0;
            case WM_MOUSEMOVE:
                app->mouse(x, y);
                return 0;
            case WM_MOUSEWHEEL:
                app->camera.distance = std::clamp(app->camera.distance * std::exp(-GET_WHEEL_DELTA_WPARAM(w) * zoomSpeed),
                    minDistance, maxDistance);
                return 0;
            }
            return DefWindowProcW(hwnd, message, w, l);
        }
    }

    const std::array<SliderSpec, sliderCount> sliderSpecs{ {
        { L"Sensor distance", .02f, .14f, 30, L"{:.3f}", &Settings::sensor },
        { L"Trail decay", 2.1f, .1f, 75, L"{:.2f} / second", &Settings::decay },
        { L"Diffusivity", .00001f, .00045f, 32, L"{:.6f}", &Settings::diffusion },
        { L"Volume exposure", .5f, 11.5f, 50, L"{:.2f}", &Settings::opacity },
        { L"Z cut / slice position", 0, 1, 100, L"{:.2f}", &Settings::cut },
        { L"Brush plane depth", -.45f, .45f, 50, L"{:+.2f}", &Settings::depth },
        { L"Brush radius", .02f, .12f, 35, L"{:.3f}", &Settings::brushRadius },
    } };

    App::~App() {
        sim.reset();     // GPU objects need the context
        gpu.shutdown();  // the context needs the window's DC
        if (window)
            DestroyWindow(window);
    }

    void App::create(HINSTANCE instance) {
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
        if (!CreateWindowExW(0, wc.lpszClassName, appTitle, WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN, CW_USEDEFAULT,
            CW_USEDEFAULT, initialWidth, initialHeight, nullptr, nullptr, instance, this))
            throw std::runtime_error("Window creation failed.");
        gpu.initialize(window);
        sim = std::make_unique<Simulation>(gpu);
        createControls();
        modern::apply(window, { .sidebarWidth = panelWidth,
                               .designWidth = panelWidth,
                               .title = appTitle,
                               .subtitle = appSubtitle,
                               .primaryButtonId = std::to_underlying(Id::pause) });
        resize();
    }

    void App::createControls() {
        auto control = [&](const wchar_t* kind, const wchar_t* text, DWORD style, int x, int y, int w, int h,
            int id = 0) {
                return CreateWindowExW(0, kind, text, WS_CHILD | WS_VISIBLE | style, x, y, w, h, window,
                    reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)), GetModuleHandleW(nullptr),
                    nullptr);
            };
        auto combo = [&](const wchar_t* label, int y, Id id, std::initializer_list<const wchar_t*> items,
            int initial) {
                control(L"STATIC", label, 0, margin, y, contentWidth, 21);
                HWND c = control(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_TABSTOP, margin, y + 22, contentWidth, 180,
                    std::to_underlying(id));
                for (auto item : items)
                    SendMessageW(c, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(item));
                SendMessageW(c, CB_SETCURSEL, static_cast<WPARAM>(initial), 0);
                return c;
            };
        auto button = [&](const wchar_t* text, int x, int y, int w, Id id) {
            return control(L"BUTTON", text, BS_PUSHBUTTON | WS_TABSTOP, x, y, w, buttonHeight, std::to_underlying(id));
            };

        control(L"STATIC", appTitle, 0, margin, 14, contentWidth, 27);
        control(L"STATIC", appSubtitle, 0, margin, 43, contentWidth, 24);
        combos[comboIndex(Id::experiment)] =
            combo(L"Experiment (resets)", 76, Id::experiment,
                { L"One species / trail networks", L"Two competing species", L"3D food network",
                 L"Porous obstacle maze" },
                0);
        combos[comboIndex(Id::population)] =
            combo(L"Agents (resets)", 136, Id::population, { L"16,384 / fast", L"65,536 / balanced", L"131,072 / dense" },
                1);
        combos[comboIndex(Id::resolution)] = combo(L"Volume resolution (resets)", 196, Id::resolution,
            { L"32 x 32 x 32", L"64 x 64 x 64", L"96 x 96 x 96" }, 1);
        combos[comboIndex(Id::view)] =
            combo(L"View", 256, Id::view,
                { L"Volume + agents", L"Chemical volume", L"Agents only", L"XY slice", L"XZ slice", L"YZ slice" }, 0);
        combos[comboIndex(Id::brush)] = combo(
            L"3D brush", 316, Id::brush, { L"Persistent food source", L"Solid obstacle", L"Erase environment and trails" },
            0);
        for (int i = 0; i < sliderCount; ++i) {
            const int y = 380 + i * 52;
            labels[i] = control(L"STATIC", L"", 0, margin, y, contentWidth, 22);
            sliders[i] = control(TRACKBAR_CLASSW, L"", TBS_HORZ | WS_TABSTOP, margin - 6, y + 22, contentWidth + 12, 29,
                std::to_underlying(Id::slider) + i);
            SendMessageW(sliders[i], TBM_SETRANGE, TRUE, MAKELPARAM(0, 100));
            SendMessageW(sliders[i], TBM_SETPOS, TRUE, sliderSpecs[i].initial);
        }
        const int secondColumn = margin + contentWidth - buttonWidth;
        pauseButton = button(L"Pause", margin, 755, buttonWidth, Id::pause);
        button(L"Reset", secondColumn, 755, buttonWidth, Id::reset);
        button(L"Single step", margin, 797, buttonWidth, Id::step);
        button(L"Fit view", secondColumn, 797, buttonWidth, Id::fit);
        button(L"Export agents CSV...", margin, 839, contentWidth, Id::exportCsv);
        control(L"STATIC",
            L"LMB: paint in the selected plane\nRMB: orbit   Wheel: zoom\nSpace: pause   R: reset   N: step\n"
            L"Periodic volume; fixed population",
            0, margin, 880, contentWidth, 78);
        status = control(L"STATIC", L"Initializing...", 0, panelWidth + 12, height - 58, width - panelWidth - 24, 54);
        readSliders();
        fit();
    }

    void App::fit() {
        camera = Camera{};
        switch (sim->settings.view) {
        case View::sliceXY:
            camera.yaw = 0;
            camera.pitch = 0;
            break;
        case View::sliceXZ:
            camera.yaw = 0;
            camera.pitch = maxPitch;
            break;
        case View::sliceYZ:
            camera.yaw = std::numbers::pi_v<float> / 2;
            camera.pitch = 0;
            break;
        default:
            break;
        }
    }

    void App::readSliders() {
        if (!sim)
            return;
        auto& s = sim->settings;
        for (int i = 0; i < sliderCount; ++i) {
            const auto& spec = sliderSpecs[i];
            const int position = static_cast<int>(SendMessageW(sliders[i], TBM_GETPOS, 0, 0));
            float value = spec.low + (spec.high - spec.low) * (static_cast<float>(position) / 100);
            s.*spec.target = value;
            const auto text = std::format(L"{}: {}", spec.label, std::vformat(spec.format, std::make_wformat_args(value)));
            SetWindowTextW(labels[i], text.c_str());
        }
    }

    void App::resize() {
        RECT r{};
        GetClientRect(window, &r);
        width = r.right;
        height = r.bottom;
        if (status)
            MoveWindow(status, panelWidth + 12, height - 58, std::max(1, width - panelWidth - 24), 54, TRUE);
    }

    void App::togglePause() {
        paused = !paused;
        SetWindowTextW(pauseButton, paused ? L"Resume" : L"Pause");
    }

    void App::advanceOne() {
        sim->tick();
        single = false;
    }

    void App::command(Id id, int code) {
        if (!sim)
            return;
        auto& s = sim->settings;
        switch (id) {
        case Id::experiment:
        case Id::population:
        case Id::resolution:
        case Id::view:
        case Id::brush: {
            if (code != CBN_SELCHANGE)
                return;
            const int v = static_cast<int>(SendMessageW(combos[static_cast<size_t>(comboIndex(id))], CB_GETCURSEL, 0, 0));
            if (v < 0)
                return;
            if (id == Id::brush) {
                s.brush = static_cast<Brush>(v);
                return;
            }
            if (id == Id::view) {
                const bool wasSlice = s.slice();
                s.view = static_cast<View>(v);
                if (wasSlice != s.slice()) { // slices start in the middle, volumes with a full-depth cut
                    SendMessageW(sliders[cutSlider], TBM_SETPOS, TRUE, s.slice() ? 50 : 100);
                    readSliders();
                }
                stopInteraction();
                fit();
                return;
            }
            if (id == Id::experiment)
                s.scene = static_cast<Scene>(v);
            if (id == Id::population)
                s.count = populations[static_cast<size_t>(v)];
            if (id == Id::resolution)
                s.n = resolutions[static_cast<size_t>(v)];
            stopInteraction();
            sim->reset();
            return;
        }
        case Id::pause:
            togglePause();
            return;
        case Id::reset:
            stopInteraction();
            single = false;
            sim->reset();
            return;
        case Id::step:
            paused = true;
            single = true;
            SetWindowTextW(pauseButton, L"Resume");
            return;
        case Id::fit:
            stopInteraction();
            fit();
            return;
        case Id::exportCsv:
            exportDialog();
            return;
        default:
            return;
        }
    }

    bool App::key(WPARAM pressed) {
        switch (pressed) {
        case VK_ESCAPE:
            running = false;
            return true;
        case VK_SPACE:
            togglePause();
            return true;
        case 'R':
            command(Id::reset, 0);
            return true;
        case 'N':
            command(Id::step, 0);
            return true;
        default:
            return false;
        }
    }

    bool App::pump() {
        MSG msg{};
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT)
                running = false;
            if (msg.message == WM_KEYDOWN && msg.hwnd == window && key(msg.wParam))
                continue; // simulation shortcuts apply while the canvas has focus
            if (IsDialogMessageW(window, &msg))
                continue; // Tab navigation between the panel controls
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        return running;
    }

    Viewport App::canvas() const {
        return { .x = panelWidth, .y = statusHeight, .width = std::max(1, width - panelWidth), .height = std::max(1, height - statusHeight) };
    }

    bool App::inCanvas(int x, int y) const {
        return x > panelWidth && x < width && y >= 0 && y < height - statusHeight;
    }

    V3 App::ray(int x, int y) const {
        const auto c = canvas();
        const float w = static_cast<float>(c.width), h = static_cast<float>(c.height);
        return camera.ray(2 * static_cast<float>(x - panelWidth) / w - 1, 1 - 2 * static_cast<float>(y) / h, w / h);
    }

    void App::paint(int x, int y) {
        if (!sim)
            return;
        auto& s = sim->settings;
        if (!planeReady) {
            // The plane is fixed at the start of a stroke: the visible slice, or a camera-facing plane
            // through the target offset by the brush depth.
            if (s.slice()) {
                const int axis = s.sliceAxis();
                planeNormal = {};
                planeNormal[axis] = 1;
                planePoint = {};
                planePoint[axis] = s.cut - .5f;
            }
            else {
                planeNormal = camera.forward();
                planePoint = camera.target + planeNormal * s.depth;
            }
            planeReady = true;
        }
        const V3 d = ray(x, y);
        const float denominator = d.dot(planeNormal);
        const float t = std::abs(denominator) > 1e-6f ? (planePoint - camera.eye()).dot(planeNormal) / denominator : -1;
        const V3 p = camera.eye() + d * t + V3{ .5f, .5f, .5f };
        s.brushOn = inCanvas(x, y) && t > 0 && p.x >= 0 && p.x < 1 && p.y >= 0 && p.y < 1 && p.z >= 0 && p.z < 1;
        if (s.brushOn) {
            s.brushPosition = p;
            sim->paintBrush();
        }
    }

    void App::mouse(int x, int y) {
        if (orbiting) {
            camera.yaw += static_cast<float>(previous.x - x) * orbitSpeed;
            camera.pitch = std::clamp(camera.pitch + static_cast<float>(y - previous.y) * orbitSpeed, -maxPitch, maxPitch);
        }
        if (painting)
            paint(x, y);
        previous = { x, y };
    }

    void App::stopInteraction() {
        painting = false;
        orbiting = false;
        planeReady = false;
        if (sim)
            sim->settings.brushOn = false;
        if (GetCapture() == window)
            ReleaseCapture();
    }

    void App::draw() {
        glViewport(0, 0, width, height);
        glClearColor(.012f, .018f, .032f, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        // The header above the settings panel is painted by OpenGL too.
        glEnable(GL_SCISSOR_TEST);
        glScissor(0, 0, panelWidth, height);
        glClearColor(246.f / 255, 248.f / 255, 252.f / 255, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glDisable(GL_SCISSOR_TEST);
        sim->draw(camera, canvas());
    }

    void App::updateStatus() {
        sim->measure();
        const bool healthy = sim->healthy();
        if (!healthy) {
            paused = true;
            SetWindowTextW(pauseButton, L"Resume");
        }
        const auto& m = sim->metrics;
        const auto& s = sim->settings;
        const float cells = static_cast<float>(sim->cells());
        const auto text =
            std::format(L"{} agents | {} cubed voxels | GPU {:.2f} ms | {:.0f} fps | time {:.2f}\n"
                L"Mean trail A/B {:.3f} / {:.3f} | food {:.3f} | walls {:.1f}% | trapped {:.0f}{}",
                s.count, s.n, sim->gpuMs, fps, sim->time, m.trailA() / cells, m.trailB() / cells,
                m.food() / cells, 100 * m.solids() / cells, m.trapped(),
                healthy ? L"" : L" | INVALID: reset required");
        SetWindowTextW(status, text.c_str());
    }

    void App::exportDialog() const
    {
        wchar_t filename[MAX_PATH] = L"ArtificialLife-agents.csv";
        OPENFILENAMEW dialog{};
        dialog.lStructSize = sizeof(dialog);
        dialog.hwndOwner = window;
        dialog.lpstrFilter = L"CSV files\0*.csv\0All files\0*.*\0";
        dialog.lpstrFile = filename;
        dialog.nMaxFile = MAX_PATH;
        dialog.lpstrDefExt = L"csv";
        dialog.Flags = OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
        if (!GetSaveFileNameW(&dialog))
            return;
        try {
            sim->exportAgents(filename);
        }
        catch (const std::exception& e) {
            MessageBoxA(window, e.what(), "Agent export", MB_ICONERROR);
        }
    }
}
