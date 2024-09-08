import enum
import pathlib as pl

ROOT_DIR = pl.Path(__file__).parents[2]
DATA_DIR = ROOT_DIR / "data"
NETWORK_DIR = DATA_DIR / "networks"
CONFIG_DIR = DATA_DIR / "config"
RESULT_DIR = ROOT_DIR / ".results"
PLOT_DIR = ROOT_DIR / "plots"

MAJOR_AGENT_ID_PREFIX = "major_agent_"
MINOR_AGENT_ID_PREFIX = "minor_agent_"


class TimePeriod(enum.StrEnum):
    DAILY = "daily"
    WEEKLY = "weekly"
