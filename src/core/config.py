from dataclasses import dataclass
from typing import List, Tuple
from pathlib import Path
import json


# =========================================================
# CONFIG MODELS
# =========================================================

@dataclass
class TxtSplitterConfig:
    chunk_size: int = 1000
    chunk_overlap: int = 200


@dataclass
class MdSplitterConfig:
    headers_to_split_on: List[Tuple[str, str]]


@dataclass
class VectorDBConfig:
    index_name: str


@dataclass
class ModelConfig:
    model_name: str


@dataclass
class PathsConfig:
    path_data: List[str]
    path_ingestion_file: List[str]
    path_logs: List[str]


@dataclass
class AppConfig:
    paths: PathsConfig
    txt_splitter: TxtSplitterConfig
    md_splitter: MdSplitterConfig
    vector_db: VectorDBConfig
    model: ModelConfig


# =========================================================
# LOADER
# =========================================================

def load_config(config_path: Path) -> AppConfig:
    raw = json.loads(config_path.read_text())

    return AppConfig(
        paths=PathsConfig(
            path_data=raw["path_data"],
            path_ingestion_file=raw["path_ingestion_file"],
            path_logs =raw["path_logs"]
        ),
        txt_splitter=TxtSplitterConfig(**(raw.get("txt_splitter") or {})),
        md_splitter=MdSplitterConfig(**(raw.get("md_splitter") or {})),
        vector_db=VectorDBConfig(**raw["vector_db"]),
        model=ModelConfig(**raw["model"]),
    )