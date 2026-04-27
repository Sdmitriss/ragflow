from  src.core.config import load_config
from  src.core.logging import setup_logging
from  src.pipeline.indexflow import run_indexer
from pathlib import Path

BASE_DIR = Path.cwd().resolve()
CONFIG_PATH = BASE_DIR / "config" / "config.json"
conf = load_config(CONFIG_PATH)
log_dir   =BASE_DIR / Path(*conf.paths.path_logs)
setup_logging(log_dir)


run_indexer(BASE_DIR, conf)
