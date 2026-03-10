# Isaac Lab Direct Workflow — Project Structure & Registration API Patterns

Source: https://isaac-sim.github.io/IsaacLab/main/source/overview/own-project/project_structure.html

---

## Relevant Imports

```python
import gymnasium as gym
```

---

## Project Layout

```
<project_root>/
├── scripts/                   # train.py, play.py (RL library entry points)
├── source/
│   └── <extension_name>/      # pip-installed Python package
│       ├── config/
│       │   └── extension.toml # Isaac Sim extension manager metadata
│       ├── pyproject.toml     # Python package metadata
│       ├── setup.py           # pip install hook (reads extension.toml)
│       └── <module_name>/
│           └── tasks/
│               └── direct/
│                   ├── __init__.py        # imports all task sub-packages
│                   └── <task_name>/
│                       ├── __init__.py        # calls gym.register()
│                       ├── <task>_env_cfg.py  # EnvCfg dataclass
│                       └── <task>_env.py      # Env implementation
├── LICENSE
└── README.md
```

---

## Registration

Register an environment with Gymnasium in `<task_name>/__init__.py`.

**Python config class** — use `__name__` for both env and cfg:

```python
gym.register(
    id="MyExt-MyTask-Direct-v0",
    entry_point=f"{__name__}:MyTaskEnv",
    kwargs={"env_cfg_entry_point": f"{__name__}:MyTaskEnvCfg"},
)
```

> `__name__` resolves to the full dotted module path (e.g. `my_ext.tasks.direct.my_task`) at import time — never hardcode it.

**YAML config file** — use `__file__` to build the path:

```python
import os
gym.register(
    id="MyExt-MyTask-Direct-v0",
    entry_point=f"{__name__}:MyTaskEnv",
    kwargs={"env_cfg_entry_point": os.path.join(os.path.dirname(__file__), "my_task_cfg.yaml")},
)
```

Aggregate all tasks in `tasks/direct/__init__.py` so callers only need one import.

```python
# tasks/direct/__init__.py
from . import my_task_a  # triggers gym.register() for MyTaskA
from . import my_task_b  # triggers gym.register() for MyTaskB
```

---

## Guidelines

- **Use `f"{__name__}:ClassName"` in `entry_point`** — avoids hardcoding the full dotted module path; stays correct after renaming.
- **Always add `tasks/direct/__init__.py`** that imports every task sub-package, so the caller only needs `import <module_name>.tasks` once.
- **Gym IDs must be globally unique** — prefix them with your extension name (e.g. `"MyExt-MyTask-Direct-v0"`) to avoid collision with other installed extensions.
- **Keep `<extension_name>` and `<module_name>` distinct across all installed extensions** — duplicate names cause silent import shadowing and hard-to-debug registration errors.
