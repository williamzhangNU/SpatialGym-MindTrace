# Isaac Lab Direct Workflow — Project Structure & Registration API Patterns
Source: https://isaac-sim.github.io/IsaacLab/main/source/overview/own-project/project_structure.html
## Relevant Imports
import gymnasium as gym
---
## Configuration
### Standard Direct-Workflow Project Layout
# Canonical directory tree for a direct-workflow Isaac Lab project
<project_root>/
├── scripts/               # train.py, play.py (RL library entry points)
├── source/
│   └── <extension_name>/  # pip-installed Python package
│       ├── config/
│       │   └── extension.toml   # Isaac Sim extension manager metadata
│       ├── pyproject.toml       # Python package metadata
│       ├── setup.py             # pip install hook (reads extension.toml)
│       └── <module_name>/
│           └── tasks/
│               └── direct/
│                   └── <task_name>/
│                       ├── __init__.py          # calls gym.register()
│                       ├── <task>_env_cfg.py    # EnvCfg dataclass
│                       └── <task>_env.py        # Env implementation
├── LICENSE
└── README.md
---
## Registration
### Register an Environment with Gymnasium
# Must be called in __init__.py so it runs at import/install time
gym.register(
    id="MyTask-v0",
    entry_point="my_extension.tasks.direct.my_task:MyTaskEnv",
    kwargs={"env_cfg_entry_point": "my_extension.tasks.direct.my_task:MyTaskEnvCfg"},
)
### Entry-Point Path Convention
# Path pattern: Project/source/Extension/Module/tasks/direct/Task/__init__.py
# e.g.: isaac_lab_tutorial/source/isaac_lab_tutorial/isaac_lab_tutorial/tasks/direct/isaac_lab_tutorial/__init__.py