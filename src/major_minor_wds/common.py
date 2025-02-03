import enum
import pathlib as pl

ROOT_DIR = pl.Path(__file__).parents[2]
DATA_DIR = ROOT_DIR / "data"
NETWORK_DIR = DATA_DIR / "networks"
CONFIG_DIR = DATA_DIR / "config"
RESULT_DIR = ROOT_DIR / ".results"
RESULT_EVAL_DIR = RESULT_DIR / "eval"
PLOT_DIR = ROOT_DIR / "plots"
HPC_SCRATCH_DIR = pl.Path("/work/scratch/di91cure")
HPC_RAY_TEMP_DIR = HPC_SCRATCH_DIR / "ray"

MAJOR_AGENT_ID_PREFIX = "major_agent_"
MINOR_AGENT_ID_PREFIX = "minor_agent_"


class PlotLanguage(enum.Enum):
    ENGLISH = "english"
    GERMAN = "german"


SET_PLOT_LANGUAGE = PlotLanguage.ENGLISH


class PlotCase(enum.Enum):
    UP = "up"
    LOW = "low"


SET_PLOT_CASE = PlotCase.LOW
STYLE = "plot"


class TimePeriod(enum.StrEnum):
    DAILY = "daily"
    WEEKLY = "weekly"


PLOT_FILE_TYPE = "pdf"
PLOT_FONT_SIZE = 10
ENERGY_UNIT_TO_FACTOR: dict[str, float] = {
    "J": 1,
    "kJ": 1 / 1e3,
    "MJ": 1 / 1e6,
    "kWh": 1 / 3.6e6,
    "MWh": 1 / 3.6e9,
    "GWh": 1 / 3.6e12,
}

WATER_UNIT_TO_FACTOR: dict[str, float] = {
    "l": 1e3,
    "m3": 1,
}

POWER_UNIT_TO_FACTOR: dict[str, float] = {
    "W": 1,
    "kW": 1 / 1e3,
    "MW": 1 / 1e6,
    "GW": 1 / 1e9,
}
