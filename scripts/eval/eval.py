import click
from ray.rllib.utils.spaces.space_utils import clip_action

import major_minor_wds.common as co
import major_minor_wds.utils as utils
from major_minor_wds.environment.base_scenario_env import BaseScenarioEnv
from major_minor_wds.environment.cooperative_scenario_env_v2 import (
    CooperativeScenarioEnv,
)
from major_minor_wds.eval import Evaluator
from major_minor_wds.plotter import ResultPlotter


@click.command(help="Evaluate the best policy of a given experiment.")
@click.argument("run_name", type=click.STRING)
@click.argument("scenario", type=click.Choice(["base", "coop"]))
@click.argument("init_tank_levels", nargs=-1, type=click.FLOAT, required=False)
@click.option("--store", is_flag=True, help="Store the results in the plot directory.")
def main(
    run_name: str, scenario: str, init_tank_levels: list[str], store: bool
) -> None:
    restored_policy = utils.restore_policy(run_name)

    env_config = restored_policy.config["env_config"]
    env = (
        CooperativeScenarioEnv(env_config)
        if scenario == "coop"
        else BaseScenarioEnv(env_config)
    )
    options = {"init_tank_level_ratios": init_tank_levels or None}
    obs, _ = env.reset(options=options, seed=None)
    done = False
    cumulative_reward = 0
    while not done:
        obs = env.flatten_obs(obs)
        action = restored_policy.compute_single_action(obs, explore=True)
        minor_action, major_action = action[0]
        if scenario == "coop":
            minor_action = clip_action(minor_action, env.action_space[0])
        action = (minor_action, major_action)
        obs, reward, terminated, truncated, _ = env.step(action)
        cumulative_reward += reward
        done = terminated or truncated
    print(f"Cumulative reward: {cumulative_reward}")
    plotter = ResultPlotter(env.wn_env)

    plotter.plot_all(combined=False, save_dir=co.PLOT_DIR if store else None)
    Evaluator(env.wn_env).evaluate_all().display()


if __name__ == "__main__":
    main()
