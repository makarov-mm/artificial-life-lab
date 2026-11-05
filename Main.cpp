// Entry point: window setup, the fixed-timestep main loop and the --gpu-test / --smoke modes.
#include "App.hpp"
#include <commctrl.h>
#include <algorithm>
#include <chrono>
#include <exception>
#include <filesystem>
#include <fstream>
#include <string>

namespace {
    using namespace life;
    using Clock = std::chrono::steady_clock;
    constexpr double tick = tickSeconds;
    constexpr int maxTicksPerFrame = 3; // slow hardware slows model time instead of growing a backlog
    constexpr auto statusInterval = std::chrono::milliseconds(500);

    int run(App& app, const std::filesystem::path& folder) {
        auto last = Clock::now(), report = last;
        double backlog = 0; // real seconds not yet simulated
        int frames = 0, framesSinceReport = 0;

        while (app.pump()) {
            const auto now = Clock::now();
            backlog = std::min(backlog + std::chrono::duration<double>(now - last).count(), maxTicksPerFrame * tick);
            last = now;

            if (IsIconic(app.window)) {
                Sleep(30);
                backlog = 0;
                continue;
            }

            if (app.single) {
                app.advanceOne();
                backlog = 0;
            }
            else if (app.paused) {
                backlog = 0;
            }
            else {
                for (; backlog >= tick; backlog -= tick)
                    app.sim->tick();
            }

            app.draw();
            ++frames;
            ++framesSinceReport;

            SwapBuffers(app.gpu.dc);

            if (now - report > statusInterval) {
                app.fps = static_cast<float>(framesSinceReport / std::chrono::duration<double>(now - report).count());
                framesSinceReport = 0;
                report = now;
                app.updateStatus();
            }

            if (!app.gpu.vsync)
                Sleep(1); // without vertical sync, avoid spinning a core at full speed
        }
        return 0;
    }
}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR arguments, int show) {
    const std::wstring command = arguments ? arguments : L"";
    const auto folder = std::filesystem::current_path();

    try {
        SetProcessDPIAware();
        INITCOMMONCONTROLSEX controls{ sizeof(controls), ICC_BAR_CLASSES };
        InitCommonControlsEx(&controls);
        App app;
        app.create(instance);
        ShowWindow(app.window, show);
        return run(app, folder);
    }
    catch (const std::exception& error) {
        MessageBoxA(nullptr, error.what(), "Artificial Life Lab 3D", MB_ICONERROR);
        return 1;
    }
}
