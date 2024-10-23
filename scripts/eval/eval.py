import click

from major_minor_wds.eval import eval_scenario


@click.command(help="Evaluate the best policy of a given experiment.")
@click.argument("run_name", type=click.STRING)
@click.argument("scenario", type=click.Choice(["base", "coop", "simple"]))
@click.argument("init_tank_levels", nargs=-1, type=click.FLOAT, required=False)
@click.option("--store", is_flag=True, help="Store the results in the plot directory.")
@click.option(
    "--pickle",
    is_flag=True,
    help="Store the raw results in the result eval directory.",
)
@click.option("--outage", default=None, type=int, help="Start time for outage.")
def main(
    run_name: str,
    scenario: str,
    init_tank_levels: list[float],
    store: bool,
    pickle: bool,
    outage: int | None,
) -> None:
    store_wn_env_file_name = f"{scenario}.pkl" if pickle else None
    eval_scenario(
        run_name=run_name,
        scenario=scenario,
        init_tank_levels=init_tank_levels,
        store=store,
        store_wn_env_file_name=store_wn_env_file_name,
        outage=outage is not None,
        start_time=outage,
        exclude_water_deviation_cost=True,
        deterministic_demand=True,
    )


if __name__ == "__main__":
    main()
