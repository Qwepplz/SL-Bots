import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import yaml

CONFIG = Path(__file__).resolve().parents[3] / "config" / "mirage-decision"


def local(path):
    if os.name != "nt" and path[1:3] == ":/":
        return Path("/mnt", path[0].lower(), path[3:])
    return Path(path)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    value = json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False)
    if path.exists():
        if read(path) != json.loads(value):
            raise FileExistsError(path)
        return
    with path.open("x", encoding="utf8") as out:
        out.write(value + "\n")


@dataclass(frozen=True)
class FeatureSchema:
    state_fields: tuple
    candidate_fields: tuple
    metadata: dict
    sha: str


def load_schema(path=CONFIG / "features.yaml"):
    data = yaml.safe_load(path.read_text(encoding="utf8"))
    fields = []
    for mode, size in (("state", 96), ("candidate", 32)):
        names = tuple(name for group in data[mode].values() for name in group.split())
        if len(names) != size or len(set(names)) != size:
            raise ValueError(mode)
        fields.append(names)
    return FeatureSchema(*fields, data["continuous"], digest(data))
