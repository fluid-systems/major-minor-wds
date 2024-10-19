import click
from ray.rllib.utils.spaces.space_utils import clip_action

import major_minor_wds.common as co
import major_minor_wds.utils as utils
from major_minor_wds.environment.base_scenario_env import BaseScenarioEnv
from major_minor_wds.environment.cooperative_scenario_env_v2 import (
    CooperativeScenarioEnv,
)
from major_minor_wds.eval import eval_scenario
from major_minor_wds.plotter import ResultPlotter


@click.command(help="Evaluate the best policy of a given experiment.")
@click.argument("run_name", type=click.STRING)
@click.argument("scenario", type=click.Choice(["base", "coop"]))
@click.argument("init_tank_levels", nargs=-1, type=click.FLOAT, required=False)
@click.option("--store", is_flag=True, help="Store the results in the plot directory.")
def main(
    run_name: str, scenario: str, init_tank_levels: list[float], store: bool
) -> None:
    eval_scenario(
        run_name=run_name,
        scenario=scenario,
        init_tank_levels=init_tank_levels,
        store=store,
    )


if __name__ == "__main__":
    main()
