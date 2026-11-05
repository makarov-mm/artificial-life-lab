#include "Lab.hpp"
#include <format>
namespace physics {
namespace {
class Life final : public Lab {
    static constexpr int n = 192;
    struct Agent {
        Vec2 p;
        float angle;
        int species;
    };
    std::vector<Agent> agents;
    std::array<std::vector<float>, 2> trail, buffer;
    std::vector<float> food;
    std::vector<bool> wall;
    std::mt19937 rng{123};
    int index(Vec2 p) const {
        int x = static_cast<int>(p.x * n), y = static_cast<int>(p.y * n);
        x = (x % n + n) % n;
        y = (y % n + n) % n;
        return y * n + x;
    }
    float sense(const Agent &a, float angle) const {
        Vec2 p = a.p + Vec2{std::cos(angle), std::sin(angle)} * (.02f + parameters[0] * .055f);
        int i = index(p);
        if (wall[i])
            return -100;
        return trail[a.species][i] + food[i] * 3 - (mode == 1 ? trail[1 - a.species][i] * .8f : 0);
    }

  public:
    Life() {
        reset();
    }
    Description describe() const override {
        return {L"06 / Artificial Life Lab",
                L"Agents follow chemical trails. Diffusion and feedback form networks.",
                {L"One species", L"Competing species", L"Food network"},
                {L"Sensor distance", L"Trail persistence"},
                L"Left hold: paint food\nRight hold: paint obstacles\nPeriodic boundaries wrap "
                L"agents.\nReset clears food and obstacles."};
    }
    void reset() override {
        rng.seed(123);
        for (auto &t : trail)
            t.assign(n * n, 0);
        buffer = trail;
        food.assign(n * n, 0);
        wall.assign(n * n, false);
        agents.clear();
        for (int i = 0; i < 12000; ++i) {
            float angle = randomUnit(rng) * 2 * pi, r = std::sqrt(randomUnit(rng)) * .36f;
            agents.push_back({{.5f + r * std::cos(angle), .5f + r * std::sin(angle)},
                              randomUnit(rng) * 2 * pi,
                              mode == 1 ? i % 2 : 0});
        }
        if (mode == 2)
            for (int k = 0; k < 5; ++k) {
                float angle = k * 2 * pi / 5;
                Vec2 p{.5f + .27f * std::cos(angle), .5f + .27f * std::sin(angle)};
                food[index(p)] = 50;
            }
    }
    void step(float dt, const Input &in) override {
        if (in.left || in.right)
            for (int y = -3; y <= 3; ++y)
                for (int x = -3; x <= 3; ++x) {
                    int i = index(in.mouse + Vec2{x / static_cast<float>(n), y / static_cast<float>(n)});
                    if (in.left)
                        food[i] = 8;
                    if (in.right) {
                        wall[i] = true;
                        for (auto &t : trail)
                            t[i] = 0;
                    }
                }
        for (auto &a : agents) {
            float forward = sense(a, a.angle), left = sense(a, a.angle + .55f),
                  right = sense(a, a.angle - .55f);
            if (forward < std::min(left, right))
                a.angle += (randomUnit(rng) - .5f) * dt * 10;
            else if (forward < std::max(left, right))
                a.angle += (left > right ? 1.f : -1.f) * dt * 5;
            a.angle += (randomUnit(rng) - .5f) * .08f;
            Vec2 p = a.p + Vec2{std::cos(a.angle), std::sin(a.angle)} * (dt * .09f);
            p.x -= std::floor(p.x);
            p.y -= std::floor(p.y);
            if (wall[index(p)])
                a.angle += pi * .7f;
            else
                a.p = p;
            int i = index(a.p);
            trail[a.species][i] += dt * 4;
        }
        float decay = std::exp(-dt * (.15f + (1 - parameters[1]) * 2));
        for (int s = 0; s < 2; ++s) {
            for (int y = 0; y < n; ++y)
                for (int x = 0; x < n; ++x) {
                    int i = y * n + x;
                    float sum = 0;
                    for (int dy = -1; dy <= 1; ++dy)
                        for (int dx = -1; dx <= 1; ++dx)
                            sum += trail[s][((y + dy + n) % n) * n + (x + dx + n) % n];
                    buffer[s][i] = wall[i] ? 0 : std::lerp(trail[s][i], sum / 9, .4f) * decay;
                }
            trail[s].swap(buffer[s]);
        }
    }
    void render(Canvas &c) const override {
        c.field(n, [&](int x, int y) {
            int i = y * n + x;
            if (wall[i])
                return Color{.4f, .45f, .5f};
            float a = 1 - std::exp(-trail[0][i] * .7f), b = 1 - std::exp(-trail[1][i] * .7f);
            return Color{.015f + a * .18f + b * .95f + std::min(food[i], 1.f) * .3f,
                         .02f + a * .9f + b * .25f, .04f + a * .75f + b * .6f};
        });
    }
    std::wstring status() const override {
        return L"12,000 agents | 192 x 192 chemical fields | deterministic seed";
    }
    bool healthy() const override {
        for (auto &t : trail)
            for (float v : t)
                if (!finite(v) || v < 0 || v > 1e6f)
                    return false;
        return true;
    }
};
} // namespace
std::unique_ptr<Lab> makeLife() {
    return std::make_unique<Life>();
}
} // namespace physics
