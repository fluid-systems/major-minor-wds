import logging

import click

import major_minor_wds.common as co
import major_minor_wds.config as _config
from major_minor_wds.environment.base_scenario_env import (
    BaseScenarioEnv,
)
from major_minor_wds.environment.cooperative_scenario_env_v2 import (
    CooperativeScenarioEnv,
)
from major_minor_wds.training.train import train

logging.basicConfig(level=logging.DEBUG)


@click.command()
@click.argument("model", type=click.STRING)
@click.argument("scenario", type=click.Choice(["base", "coop"]))
@click.option("--local", is_flag=True)
def main(model: str, scenario: str, local: bool) -> None:
    env_config_path = co.CONFIG_DIR / f"{scenario}_scenario_{model}.json"
    env_config = _config.EnvConfig.from_json_path(env_config_path)
    train_config_path = (
        co.CONFIG_DIR / f"train_{'local' if local else 'hpc'}_{model}.json"
    )
    train_config = _config.TrainConfig.from_json_path(train_config_path)
    env = BaseScenarioEnv if scenario == "base" else CooperativeScenarioEnv
    train(
        env=env,
        env_config=env_config,
        train_config=train_config,
    )


if __name__ == "__main__":
    main()
