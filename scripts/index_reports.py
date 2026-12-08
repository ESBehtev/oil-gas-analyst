"""Index the STEO JSONL in Qdrant and atomically activate a complete collection."""
import argparse
import hashlib
import json
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from analyst.retrieval import E5, MODEL, MODEL_REVISION, QDRANT_URL, Qdrant


ROOT = Path(__file__).resolve().parents[1]
BATCH_SIZE = 32


def index_reports(path, client, embedder_factory=E5):
    raw = path.read_bytes()
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    ids = {record["id"] for record in records}
    if not records or len(ids) != len(records):
        raise ValueError("Ожидается непустой JSONL с уникальными идентификаторами фрагментов.")
    if any(not isinstance(record["text"], str) or not record["text"].strip() for record in records):
        raise ValueError("В корпусе обнаружен пустой текст фрагмента.")

    version = hashlib.sha256(b"steo-index-v1\0" + MODEL.encode() + b"\0" + MODEL_REVISION.encode() + b"\0" + raw).hexdigest()
    collection = f"steo_{version}"
    aliases = client.request("GET", "/aliases")["aliases"]
    active = next((alias["collection_name"] for alias in aliases if alias["alias_name"] == "steo"), None)
    if active == collection:
        return len(records), collection

    collection_path = f"/collections/{collection}"
    embedder = embedder_factory()
    if client.request("GET", collection_path, missing_ok=True) is None:
        client.request("PUT", collection_path, {"vectors": {"size": embedder.size, "distance": "Cosine"}})

    for offset in range(0, len(records), BATCH_SIZE):
        batch = records[offset:offset + BATCH_SIZE]
        vectors = embedder.encode([record["text"] for record in batch], "passage")
        points = [
            {"id": str(uuid5(NAMESPACE_URL, record["id"])), "vector": vector, "payload": record}
            for record, vector in zip(batch, vectors, strict=True)
        ]
        client.request("PUT", f"{collection_path}/points?wait=true", {"points": points})

    count = client.request("POST", f"{collection_path}/points/count", {"exact": True})["count"]
    if count != len(records):
        raise RuntimeError(f"Qdrant сохранил {count} из {len(records)} фрагментов.")
    actions = [{"delete_alias": {"alias_name": "steo"}}] if active else []
    actions.append({"create_alias": {"alias_name": "steo", "collection_name": collection}})
    client.request("POST", "/collections/aliases", {"actions": actions})
    return count, collection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/index/steo/steo.jsonl")
    parser.add_argument("--qdrant-url", default=QDRANT_URL)
    args = parser.parse_args()
    try:
        count, collection = index_reports(args.dataset, Qdrant(args.qdrant_url))
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(1, f"Индексация не завершена: {error}\n")
    print(json.dumps({"alias": "steo", "collection": collection, "points": count}))


if __name__ == "__main__":
    main()
