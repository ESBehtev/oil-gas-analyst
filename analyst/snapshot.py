"""Связываем неизменяемый снимок корпуса и коллекцию одним идентификатором."""

from hashlib import sha256
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

MODEL = "intfloat/multilingual-e5-small"
MODEL_REVISION = "fd1525a9fd15316a2d503bf26ab031a61d056e98"
COLLECTION_PREFIX = f"steo_{MODEL_REVISION[:12]}_"


def collection_name(raw):
    key = b"steo-index-v1\0" + MODEL.encode() + b"\0" + MODEL_REVISION.encode() + b"\0"
    return COLLECTION_PREFIX + sha256(key + raw).hexdigest()


def active_collection(client):
    aliases = client.request("GET", "/aliases")["aliases"]
    active = next((a["collection_name"] for a in aliases if a["alias_name"] == "steo"), None)
    if not active or not re.fullmatch(COLLECTION_PREFIX + "[a-f0-9]{64}", active):
        raise RuntimeError("Индекс STEO отсутствует или несовместим с версией E5.")
    return active


def persist_snapshot(dataset, raw):
    name = collection_name(raw)
    folder = dataset.parent / "versions"
    folder.mkdir(exist_ok=True)
    target = folder / (name + ".jsonl")
    if target.exists() and collection_name(target.read_bytes()) == name:
        return name
    with NamedTemporaryFile(dir=folder, delete=False) as out:
        temp = Path(out.name)
        try:
            out.write(raw)
            out.flush()
            temp.chmod(0o644)
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)
    return name


def snapshot_bytes(dataset, name):
    path = dataset.parent / "versions" / (name + ".jsonl")
    # Support the old, unversioned index only when its hash matches the alias.
    raw = (path if path.exists() else dataset).read_bytes()
    if collection_name(raw) != name:
        raise RuntimeError("Коллекция Qdrant и доступный снимок отчётов расходятся.")
    return raw
