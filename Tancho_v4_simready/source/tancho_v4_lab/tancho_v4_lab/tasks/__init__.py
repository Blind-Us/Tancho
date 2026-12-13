"""Tancho V4 tasks.

* ``TanchoV4-Train-v0``: training (``env_cfg.TanchoV4EnvCfg``).
* ``TanchoV4-Play-v0``: one robot, nominal physics, for play / export / evaluation.

To train your own variant, subclass ``TanchoV4EnvCfg`` and register it here the same way.
The V3 tasks (wheel-only, stand, walk, climb, hop, stairs ...) are in git tag ``v3-final``.
"""

import gymnasium as gym

gym.register(
    id="TanchoV4-Train-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:TanchoV4EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.ppo_cfg:TanchoV4PPORunnerCfg",
    },
)

gym.register(
    id="TanchoV4-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:TanchoV4PlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.ppo_cfg:TanchoV4PPORunnerCfg",
    },
)
