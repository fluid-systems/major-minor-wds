import logging

import major_minor_wds.common as co
import major_minor_wds.config as _config
from major_minor_wds.environment.base_scenario_env import (
    BaseScenarioEnv,
)
from major_minor_wds.training.train import train

logging.basicConfig(level=logging.DEBUG)

if __name__ == "__main__":
    env_config = _config.EnvConfig.from_json_path(
        co.CONFIG_DIR / "base_scenario_ctown.json"
    )
    train_config = _config.TrainConfig.from_json_path(
        co.CONFIG_DIR / "train_hpc_ctown.json"
    )

    train(
        env=BaseScenarioEnv,
        env_config=env_config,
        train_config=train_config,
    )
