"""Scene preview — spawn an InteractiveScene and run a render-only loop.

Import this module only **after** ``AppLauncher`` initialization.
"""

from __future__ import annotations

from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationCfg, SimulationContext


def preview_scene(
    scene_cfg: InteractiveSceneCfg,
    *,
    dt: float = 0.1,
    eye: tuple[float, float, float] = (3.0, -3.0, 3.0),
    lookat: tuple[float, float, float] = (0.0, 0.0, 0.5),
) -> None:
    """Spawn *scene_cfg* and render until the viewer window is closed."""
    sim = SimulationContext(SimulationCfg(dt=dt, render_interval=1, gravity=(0.0, 0.0, 0.0)))
    sim.set_camera_view(eye=list(eye), target=list(lookat))

    scene = InteractiveScene(scene_cfg)
    sim.reset()
    scene.update(dt)

    while sim.app.is_running():
        sim.render()
