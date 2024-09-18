import logging

import major_minor_wds.common as co
from major_minor_wds.environment.base_scenario_env import (
    BaseScenarioEnv,
)
from major_minor_wds.training.train import train

logging.basicConfig(level=logging.DEBUG)

if __name__ == "__main__":
    train(
        env=BaseScenarioEnv,
        env_config_path=co.CONFIG_DIR / "base_scenario_ctown.json",
        num_env_runners=95,
        num_envs_per_env_runner=2,
        hiddens=[256, 256],
        training_iterations=1_000,
        checkpoint_frequency=10,
        num_gpus=1,
        log_dir=co.HPC_RAY_TEMP_DIR,
    )
