# Copyright (c) 2022-2026
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym
from . import agents

gym.register(
    id="Isaac-Quad-Hover-Direct-v0",
    entry_point=f"{__name__}.hover_env:QuadHoverEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.hover_env:QuadHoverEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:QuadHoverPPORunnerCfg",
    },
)
