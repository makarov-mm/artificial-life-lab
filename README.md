# Artificial Life Lab — 3D GPU chemotaxis

![preview](preview.png)

**Interface update:** This project uses the shared modern WinAPI interface: flat themed controls, scrollable settings and keyboard navigation. See [Modern UI](../../MODERN_UI.md). Simulation shortcuts apply when the 3D canvas has focus; focused controls use their native keys.

A native Windows laboratory in which agents move, sense chemical signals, deposit trails and consume food **inside a three-dimensional volume**. Compute shaders update both the agents and the voxel fields. The renderer provides a perspective volume view, agent overlays, cutaways and three orthogonal slices.

The project uses **C++23, WinAPI/WGL and OpenGL 4.3 Core**, with no third-party libraries, package managers, downloaded assets or external shader files. All interface text and documentation are in English.

## Build and run

1. Install **Visual Studio 2026**, the **Desktop development with C++** workload, **MSVC v145** and a Windows SDK.
2. Open `ArtificialLifeLab3D.sln`, select **Release | x64**, and build/run `06_ArtificialLifeLab`.
3. Alternatively, run `./BuildArtificialLife3D.ps1`. The executable is `bin/x64/Release/06_ArtificialLifeLab.exe`. Add `-Configuration Debug` for a Debug build.

The complete collection also builds the application through `PhysicsLab.sln`. The standalone solution has no reference to other labs or `PhysicsCore`. The old `Simulation.cpp` is retained in the collection only for historical CPU regression tests; it is not compiled into the new application and is excluded from the standalone archive.

Both configurations use the static Microsoft C++ runtime. The tested compiler is MSVC 14.51.36231 with `/std:c++23preview`, the C++23 option supported by that toolset. A Windows interactive desktop and a graphics driver supporting **OpenGL 4.3 Core with compute shaders** are required. Context/shader failures produce an error; there is no silent CPU fallback. The minimum window size is 1080 × 1000 physical pixels, suitable for a 1080p or larger desktop.

## Experiments and capacity

| Experiment | Behavior |
|---|---|
| One species / trail networks | A population begins inside a sphere, senses its own chemical trail and forms moving concentrations and loops in 3D. |
| Two competing species | Two offset populations deposit separate fields. Agents follow their own signal and avoid the competing signal. Both populations have equal, fixed size. |
| 3D food network | Six smooth food sources arranged along the three axes attract agents. Agents consume local food; sources replenish it. |
| Porous obstacle maze | Three perforated, perpendicular slabs constrain motion and block chemical diffusion through solid faces. Food sources and agents occupy the free volume. |

Select **16,384, 65,536 or 131,072 agents**, independently of the **32³, 64³ or 96³** voxel grid. Defaults are 65,536 agents and a 64³ grid. A deterministic GPU seed initializes positions and unit headings; changing experiment, population or resolution regenerates the state.

This is an agent-based chemotaxis model with **fixed population**, not a biological organism simulator. Food affects attraction and is consumed, but does not supply an energy budget or cause reproduction, mutation or starvation. Agent colors identify species, not biological fitness.

## Interaction

| Control | Action |
|---|---|
| Right mouse drag | Orbit the perspective camera. |
| Mouse wheel | Zoom; camera distance is limited to 1.1–6 domain widths. |
| Fit view | Restore a view of the unit cube. In slice modes, face the selected slice. |
| Left mouse click/drag | Apply the selected spherical brush on the GPU. Painting works while paused. |
| Brush: food source | Replace solids in the brush with a persistent source and seed local food. |
| Brush: solid obstacle | Replace sources with solid voxels and clear their chemical fields. |
| Brush: erase | Clear sources, solids and chemicals inside the sphere. |
| Space / Pause | Pause or resume integration. Camera and painting remain active. |
| R / Reset | Regenerate the selected experiment; remove user painting and clear time. |
| N / Single step | Pause and advance exactly one simulation tick (1/60 model second). |
| Export agents CSV | Save every agent's species, position, unit heading and age through the native save dialog. |
| Escape | Close the application. |

In volume/agent modes, the brush uses the cursor ray's intersection with a camera-facing plane. **Brush plane depth** offsets that plane along the viewing direction; positive values are farther from the camera. The plane stays fixed during a stroke. In a slice view, painting uses the visible slice plane and ignores the brush-depth slider. The yellow cross shows the brush center and diameter along the coordinate axes while painting. The brush center must be inside the cube; its spherical footprint wraps periodically at the boundaries.

The **Z cut / slice position** slider clips volume and agent views at the selected Z coordinate. In XY, XZ and YZ views it selects Z, Y and X respectively. Entering a slice view sets the slice to 0.5; returning to a volume view restores a full-depth cut of 1. View changes never modify the simulated state.

| Slider | Range and meaning |
|---|---|
| Sensor distance | 0.020–0.140 domain widths; default 0.056. |
| Trail decay | 2.10 down to 0.10 per model second; default 0.60. Moving right increases persistence. |
| Diffusivity | 0.0000100–0.0004500 domain-width² per model second; default 0.0001508. |
| Volume exposure | 0.5–11.5; default 6. A display parameter only. |
| Z cut / slice position | 0–1; default 1 in volume view. A display/painting-plane parameter only. |
| Brush plane depth | −0.45 to +0.45 domain widths; default 0. |
| Brush radius | 0.020–0.120 domain widths; default 0.055. |

Sliders preserve the running state. Resolution, population and experiment selectors reset it. Smaller sensor distances and diffusivity produce different patterns; a coarser grid may not resolve the same details.

## Model and numerical update

The domain is the periodic unit cube `[0,1)³`. The displayed cube is shifted to `[-0.5,0.5)³` for camera coordinates. Agents have a 3D position, a normalized heading, a species ID and an age. The fields are trail A, trail B and food; source strength and obstacle masks are stored separately.

Each fixed tick uses `dt = 1/60`:

1. Clear unsigned integer per-voxel deposit counters.
2. Each agent reads the immutable current chemical volume through a trilinear 3D sampler. It samples straight ahead and at eight directions around a cone of approximately 0.65 radians. Sensor score is `ownTrail - 0.9 × otherTrail + 2 × food`; a sample inside a solid voxel receives a prohibitive score.
3. The heading turns toward the best sensor with interpolation weight `12 × dt`, adds deterministic directional jitter of amplitude 0.035 and is normalized. The agent moves at 0.12 domain widths per model second.
4. Voxel traversal checks the movement segment against obstacles, including corners and periodic seams. A blocked move stays in place and changes heading. The supported movement step is shorter than a voxel even at 96³ resolution.
5. Each agent located in a free voxel atomically increments its species counter in its destination voxel. The operation uses **integer atomics**, not unsupported floating-point atomic additions.
6. A second compute stage diffuses and decays trails, adds deposits, diffuses/consumes food, replenishes sources and writes the next chemical texture. The two field textures swap roles.

An agent enclosed by newly painted solids tries up to 128 deterministic candidate positions in free space on its next tick. This preserves population size. If none is found, the agent remains trapped and is counted in the HUD; it does not deposit chemicals inside a wall. Erasing obstacles can free it. During a paused paint operation, enclosed agents remain there until integration resumes.

### Diffusion and sources

For a scalar voxel field `f`, with `dx = 1/n`, diffusion uses six axis-aligned neighbors:

```text
L_i(f) = sum over free neighboring faces (f_neighbor - f_i)
f_diffused = f_i + (D dt / dx²) L_i(f)
```

Neighbor indices wrap on all three axes. A solid neighbor contributes zero flux, and a solid voxel always contains zero trail and food. Face fluxes are symmetric, so pure diffusion conserves the sum over free voxels up to FP32 rounding. Agent sensors probe their sample positions directly; they are not line-of-sight rays and can sense beyond an intervening wall. Chemical transport itself does not cross a solid face.

Trails and food then update as follows, with `V = n³`, `N = agentCount`, `c_s` the integer count for species `s`, `S` source strength, and `lambda` trail decay:

```text
trail_s_next = trail_s_diffused × exp(-lambda dt) + 0.20 dt (V/N) c_s
food_consumed = max(0, food_diffused - 0.045 dt (V/N) (c_A + c_B))
food_next = food_consumed + 1.5 dt S (3 - food_consumed)
```

Deposit and uptake normalization keeps their mean rate comparable when changing grid resolution or population. Food diffusivity is fixed at 0.0007. Sources relax food toward concentration 3. Brushes and preset sources are persistent environment data, while food itself is a changing field. Population does not depend on food availability.

At the largest supported grid, the maximum trail diffusion coefficient gives `D dt / dx² = 0.06912`; food gives 0.10752. Both satisfy the explicit six-neighbor positivity bound `r <= 1/6`. Nonnegative clamping also prevents negative food after consumption. The fixed timestep, coefficient limits and movement-distance bound are part of the supported model; changing them in source requires revisiting these checks.

There is no energy or momentum conservation law for this prescribed-speed, dissipative model. Appropriate diagnostics are population retention, unit headings, finite/nonnegative concentrations, obstacle exclusion and source/decay mass balance.

## GPU implementation

`LifeShaders.hpp` contains GLSL 4.30 kernels and render shaders. `GpuApi.hpp` requests an OpenGL 4.3 Core context through WGL and loads function pointers directly. No GLAD, GLEW, GLFW, GLM or UI framework is used.

- Agent state: an SSBO with two `vec4` values per agent.
- Deposition: an SSBO with two unsigned integer counters per voxel, cleared every tick.
- Environment: an SSBO holding source strength and solid masks.
- Chemistry: two `RGBA32F` 3D textures storing trail A, trail B, food and a render copy of the solid mask. Compute image stores write the next volume; read sampling uses the other volume.
- Diagnostics: GPU reductions produce a **64-byte** summary, normally read back about twice per second.

Initialization, movement, sensing, collision checks, brush edits, deposits, diffusion, food updates and diagnostic reductions all run on the GPU. The live CPU handles WinAPI, camera/brush-ray calculations and dispatch orchestration. It does not integrate agents, evolve chemicals or upload the volume every frame. Full readback occurs only for verification and CSV export. Reset also reads the small diagnostic summary.

Explicit shader-storage, image-access, texture-fetch, vertex-attribute and readback barriers separate the relevant accesses. Workgroups contain 128 invocations; bounds checks and reduction neutral values support incomplete groups. The chemistry update reads a complete previous state, so agent execution order cannot change sensed chemicals within a tick. Integer deposit sums avoid order-dependent floating-point accumulation.

The simulation attempts nominal 60 Hz ticks without accumulating an unlimited backlog. Slow hardware slows model time instead of increasing the numerical step. GPU time is the most recently completed simulation query, excluding rendering and diagnostics. It may lag and initially displays zero until a result is available. Rendering FPS is not simulation ticks per second.

## Rendering

The chemical view ray-marches the volume with 144 samples per intersecting ray, using an absorption/emission display model. It runs at half the canvas dimensions and is linearly enlarged; agent points and the box are drawn at full canvas resolution. This keeps the interactive rendering cost bounded. The model itself always uses the selected 3D grid.

Green/cyan represents species A, magenta species B, gold food, and gray solid voxels. Slice modes display a single plane with a separate gray solid mask. Exposure and cut position affect visualization only. Agent points are an additive diagnostic overlay, including agents behind translucent walls; they are not depth-occluded by the volume. Colors and opacity are qualitative, not physical optical properties.

## Verification

Run `./TestArtificialLife3D.ps1` after a Release build. It creates a real graphics context, executes the production GPU code, requires a fresh `ALL PASSED` report, and returns nonzero on failure. Results, actual framebuffer captures and a sample CSV are written to `ValidationArtificialLife3D`.

Coverage includes an independent double-precision 3D diffusion stencil, no-flux barriers, periodic transport on all axes, decay/mass balance, integer deposit contention and clearing, corner/seam collision checks, own-trail attraction and competing-trail repulsion, food consumption/replenishment, all three brushes, relocation, deterministic replay, four evolving 3D scenes, all six views, slice painting, UI controls and maximum population at 64³/96³. The double stencil and full-state uploads are confined to the test entry point.

`--smoke` runs 180 default-scene simulation/rendering frames, checks diagnostics and the GL error state, then saves `Lab06_smoke.txt` and `Lab06.bmp` in the working directory. Tests and smoke runs briefly open their own non-activating window and require an interactive graphics session. See `ValidationArtificialLife3D/VALIDATION.md` for actual hardware and results.

## Scope and source files

The model is inspired by trail-following artificial-life experiments. It is not biologically calibrated, does not solve fluid mechanics or optimize a guaranteed shortest network, and has no metabolism, genetic evolution or reproduction. Sources, motion rules and periodic topology are deliberately simplified. Same-driver replay is tested; bitwise identity across different GPU vendors or shader compilers is not promised.

| File | Responsibility |
|---|---|
| `Life3D.cpp` | GPU resource orchestration, native UI, camera/brush interaction, export, diagnostics and verification. |
| `LifeShaders.hpp` | Initialization, movement, painting, diffusion, reductions and rendering. |
| `Math3D.hpp` | Small vector/matrix and perspective-camera implementation. |
| `GpuApi.hpp` | WGL bootstrap, explicit GL entry points and shader diagnostics. |
| `06_ArtificialLifeLab.vcxproj` | Visual Studio 2026 C++23 application project. |

OpenGL reading references, not dependencies or bundled source code:

- [Khronos: glMemoryBarrier](https://wikis.khronos.org/opengl/GLAPI/glMemoryBarrier)
- [Khronos: Memory Model](https://wikis.khronos.org/opengl/Incoherent_Memory_Access)
- [Khronos: glBindImageTexture](https://wikis.khronos.org/opengl/GLAPI/glBindImageTexture)

