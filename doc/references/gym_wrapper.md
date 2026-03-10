# Wrapping RL Environments — API Patterns

Source: https://isaac-sim.github.io/IsaacLab/main/source/how-to/wrap_rl_env.html

---

## Relevant Imports

```python
import gymnasium as gym
from isaaclab.envs import ManagerBasedRLEnv, DirectRLEnv
from isaaclab_rl.sb3 import Sb3VecEnvWrapper
```

---

## Standard Wrappers

**Enforce reset-before-step ordering**

```python
env = gym.wrappers.OrderEnforcing(env)
```

**Record video at fixed step intervals**

```python
env = gym.make(task_name, cfg=env_cfg, render_mode="rgb_array")
env = gym.wrappers.RecordVideo(
    env,
    video_folder="videos/train",
    step_trigger=lambda step: step % 1500 == 0,
    video_length=200,
)
```

**Wrap for Stable-Baselines3 (apply last)**

```python
env = Sb3VecEnvWrapper(env)
```

---

## Custom Wrapper

```python
class MyWrapper(gym.Wrapper):
    def __init__(self, env):
        assert isinstance(env.unwrapped, (ManagerBasedRLEnv, DirectRLEnv))
        super().__init__(env)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        obs = obs * 2.0        # modify obs    (num_envs, obs_dim)
        reward = reward * 0.1  # scale reward  (num_envs,)
        return obs, reward, terminated, truncated, info

env = MyWrapper(env)
```

---

## Guidelines

- **Always assert `env.unwrapped` type** in custom wrappers to catch misconfiguration at init time.
- **Obs/reward tensors are `(num_envs, ...)`** — ensure custom wrappers preserve the batch dimension.


