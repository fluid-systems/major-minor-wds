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


@click.command(help="Train major and minor agents for a given model and scenario.")
@click.argument("model", type=click.STRING)
@click.argument("scenario", type=click.Choice(["base", "coop"]))
@click.option("--local", is_flag=True, help="Train locally or in the TU Darmstadt HPC.")
@click.option("--outage", is_flag=True, help="Train with outages.")
def main(model: str, scenario: str, local: bool, outage: bool) -> None:
    """Train major and minor agents for a given model and scenario.

    MODEL the name of the water network model the agent should be trained on.
    SCENARIO the scenario the agents should be trained in. Either 'base' or 'coop'.
    """
    env_config_path = (
        co.CONFIG_DIR / f"{scenario}_scenario_{'outage_' if outage else ''}{model}.json"
    )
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
