"""Record the data and environment behind a results snapshot."""
import hashlib
import json
import platform
import sys
from importlib.metadata import version

import config
import params

PACKAGES = ("numpy", "pandas", "pyarrow", "lightgbm", "scikit-learn", "scipy")


def run_manifest() -> dict:
    """Return data hash, interpreter, platform, package versions and seeds."""
    path = config.DATA_DIR / f"{config.SYMBOL}_{config.TIMEFRAME}.parquet"
    return {"data_file": path.name,
            "data_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "packages": {p: version(p) for p in PACKAGES},
            "seeds": params.SEEDS}


def write_manifest(directory, name="manifest.json") -> None:
    directory.mkdir(exist_ok=True)
    (directory / name).write_text(json.dumps(run_manifest(), indent=2), encoding="utf-8")


if __name__ == "__main__":
    print(json.dumps(run_manifest(), indent=2))
