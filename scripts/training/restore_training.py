import logging

import click

import major_minor_wds.common as co
from major_minor_wds.environment.base_scenario_env import (
    BaseScenarioEnv,
)
from major_minor_wds.environment.cooperative_scenario_env_v2 import (
    CooperativeScenarioEnv,
)
from major_minor_wds.training.train import restore_training

logging.basicConfig(level=logging.DEBUG)


@click.command(help="Train major and minor agents for a given model and scenario.")
@click.argument("run_name", type=click.STRING)
@click.argument("scenario", type=click.Choice(["base", "coop"]))
@click.option("--hpc", is_flag=True, help="Train on TU Darmstadt HPC.")
def main(run_name: str, scenario: str, hpc: bool) -> None:
    log_dir = co.HPC_RAY_TEMP_DIR if hpc else None
    env = BaseScenarioEnv if scenario == "base" else CooperativeScenarioEnv
    restore_training(run_name, env, log_dir)


if __name__ == "__main__":
    main()
