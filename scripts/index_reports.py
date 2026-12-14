"""Index the STEO JSONL in Qdrant and atomically activate a complete collection."""
import argparse
import json
from pathlib import Path
import sys
from uuid import NAMESPACE_URL, uuid5

from analyst.retrieval import E5, QDRANT_URL, Qdrant
from analyst.snapshot import COLLECTION_PREFIX, persist_snapshot


ROOT = Path(__file__).resolve().parents[1]
BATCH_SIZE = 32



def index_reports(path, client, embedder_factory=E5, *, progress=False):
    raw = path.read_bytes()
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    ids = {record["id"] for record in records}
    if not records or len(ids) != len(records):
        raise ValueError("Ожидается непустой JSONL с уникальными идентификаторами фрагментов.")
    if any(not isinstance(record["text"], str) or not record["text"].strip() for record in records):
        raise ValueError("В корпусе обнаружен пустой текст фрагмента.")

    collection = persist_snapshot(path, raw)
    aliases = client.request("GET", "/aliases")["aliases"]
    active = next((alias["collection_name"] for alias in aliases if alias["alias_name"] == "steo"), None)
    if active == collection:
        count = client.request("POST", f"/collections/{collection}/points/count", {"exact": True})["count"]
        if count != len(records):
            raise RuntimeError(f"Активная коллекция повреждена: {count} из {len(records)} точек.")
        return count, collection

    collection_path = f"/collections/{collection}"
    existing = client.request("GET", collection_path, missing_ok=True)
    embedder = None
    if existing is None:
        embedder = embedder_factory()
        client.request("PUT", collection_path, {"vectors": {"size": embedder.size, "distance": "Cosine"}})

    for offset in range(0, len(records), BATCH_SIZE):
        batch = records[offset:offset + BATCH_SIZE]
        point_ids = [str(uuid5(NAMESPACE_URL, record["id"])) for record in batch]
        pending = list(zip(point_ids, batch, strict=True))
        if existing is not None:
            present = client.request("POST", f"{collection_path}/points", {"ids": point_ids})
            present_ids = {point["id"] for point in present}
            pending = [(pid, record) for pid, record in pending if pid not in present_ids]
        if pending:
            cached = {}
            if active and active.startswith(COLLECTION_PREFIX):
                found = client.request("POST", f"/collections/{active}/points",
                                       {"ids": [pid for pid, _ in pending], "with_vector": True})
                cached = {point["id"]: point["vector"] for point in found}
            missing = [(pid, record["text"]) for pid, record in pending if pid not in cached]
            if missing:
                if embedder is None:
                    embedder = embedder_factory()
                vectors = embedder.encode([text for _, text in missing], "passage")
                cached.update((pid, vector) for (pid, _), vector in zip(missing, vectors, strict=True))
            points = [
                {"id": pid, "vector": cached[pid], "payload": record}
                for pid, record in pending
            ]
            client.request("PUT", f"{collection_path}/points?wait=true", {"points": points})
        if progress and offset % (BATCH_SIZE * 10) == 0:
            print(f"Qdrant: {min(offset + BATCH_SIZE, len(records))}/{len(records)}", file=sys.stderr, flush=True)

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
        count, collection = index_reports(args.dataset, Qdrant(args.qdrant_url), progress=True)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(1, f"Индексация не завершена: {error}\n")
    print(json.dumps({"alias": "steo", "collection": collection, "points": count}))


if __name__ == "__main__":
    main()
