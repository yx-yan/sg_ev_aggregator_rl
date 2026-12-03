"""Locations of the research data (read-only) and of large run outputs."""
import os
from pathlib import Path

DEFAULT_RESEARCH_ROOT = "/Users/yyx/Library/CloudStorage/OneDrive-NanyangTechnologicalUniversity/Research"
# Run outputs stay in the repo but out of Git (see .gitignore)
DEFAULT_RUNS_ROOT = Path(__file__).resolve().parents[3] / "runs"


def research_root() -> Path:
    return Path(os.environ.get("SG_RESEARCH_ROOT", DEFAULT_RESEARCH_ROOT))


def datasets_dir() -> Path:
    return research_root() / "datasets"


def market_table_path() -> Path:
    return datasets_dir() / "interim" / "market_halfhourly.parquet"


def ev_charging_dir() -> Path:
    """Port register, status events and pseudo sessions built from charger snapshots."""
    return datasets_dir() / "interim" / "ev_charging"


def raw_market_dir() -> Path:
    return datasets_dir() / "raw" / "sg_grid_market"


def runs_dir(name: str) -> Path:
    """Run outputs of one kind: "market" (cached grids) or "ppo" (trained models and logs)."""
    return Path(os.environ.get("SG_RUNS_ROOT", DEFAULT_RUNS_ROOT)) / name
