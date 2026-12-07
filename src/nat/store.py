"""Exact cosine retrieval over one embedded LanceDB table."""

import fcntl
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

import lancedb
import pyarrow as pa
from lancedb.index import FTS
from lancedb.query import MatchQuery

SCHEMA = pa.schema(
    [
        ("source_id", pa.string()),
        ("chunk_id", pa.string()),
        ("text", pa.string()),
        ("metadata", pa.string()),
        ("vector", pa.list_(pa.float32(), 1024)),
    ]
)


FTS_OPTIONS = {
    "base_tokenizer": "simple",
    "lower_case": True,
    "stem": False,
    "remove_stop_words": False,
}


def decode_hits(rows):
    hits = []
    for rank, row in enumerate(rows, 1):
        metadata = json.loads(row.pop("metadata"))
        hits.append({"rank": rank, **row, **metadata})
    return hits


class Store:
    def __init__(self, path: Path):
        self.path = path.resolve()
        self.db = lancedb.connect(str(self.path))

    @contextmanager
    def writer(self):
        with (self.path / ".writer.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    @staticmethod
    def source_filter(identity):
        quoted = identity.replace("'", "''")
        return f"source_id = '{quoted}'"

    def metadata(self, identity):
        if "chunks" not in self.db.list_tables().tables:
            return {}
        rows = (
            self.db.open_table("chunks")
            .search()
            .where(self.source_filter(identity))
            .select(["metadata"])
            .limit(1)
            .to_list()
        )
        return json.loads(rows[0]["metadata"]) if rows else {}

    def delete_source(self, identity):
        with self.writer():
            if "chunks" not in self.db.list_tables().tables:
                return 0
            table = self.db.open_table("chunks")
            predicate = self.source_filter(identity)
            count = table.count_rows(predicate)
            if count:
                table.delete(predicate)
            return count

    def add_batches(self, batches):
        with self.writer():
            return self.write_batches(batches, replace=False)

    def write_batches(self, batches, *, replace):
        """Caller holds the writer lock from the version check until publication."""
        # Stage vectors on disk; publish the complete file in one table write.
        count = 0
        with tempfile.TemporaryFile(dir=self.path) as spool:
            with pa.ipc.new_stream(spool, SCHEMA) as writer:
                for batch in batches:
                    records = []
                    for row in batch:
                        record = {
                            key: row[key]
                            for key in ("source_id", "chunk_id", "text", "vector")
                        }
                        if not count:
                            identity = row["source_id"]
                        if row["source_id"] != identity:
                            raise ValueError("Một lượt ghi chỉ nhận một nguồn.")
                        record["metadata"] = json.dumps(
                            {k: v for k, v in row.items() if k not in record},
                            ensure_ascii=False,
                        )
                        records.append(record)
                        count += 1
                    writer.write_batch(
                        pa.RecordBatch.from_pylist(records, schema=SCHEMA)
                    )
            if not count:
                raise ValueError("Nguồn không có chunk.")
            spool.seek(0)
            table = self.db.create_table("chunks", schema=SCHEMA, exist_ok=True)
            predicate = self.source_filter(identity)
            staged = pa.ipc.open_stream(spool)
            if table.count_rows(predicate):
                if not replace:
                    raise ValueError(f"Nguồn đã có trong kho: {identity}")
                (
                    table.merge_insert("chunk_id")
                    .when_matched_update_all()
                    .when_not_matched_insert_all()
                    .when_not_matched_by_source_delete(predicate)
                    .execute(staged)
                )
            else:
                table.add(staged)
        return count

    def search(self, vector, limit=10):
        if "chunks" not in self.db.list_tables().tables:
            return []
        table = self.db.open_table("chunks")
        rows = (
            table.search(vector)
            .distance_type("cosine")
            .bypass_vector_index()
            .select(["source_id", "chunk_id", "text", "metadata", "_distance"])
            .limit(limit)
            .to_list()
        )
        return decode_hits(rows)

    def build_fts(self, ascii_folding):
        with self.writer():
            self.db.open_table("chunks").create_index(
                "text",
                replace=True,
                config=FTS(ascii_folding=ascii_folding, **FTS_OPTIONS),
            )

    def has_fts(self):
        if "chunks" not in self.db.list_tables().tables:
            return False
        return any(
            index.name == "text_idx" and index.index_type == "FTS"
            for index in self.db.open_table("chunks").list_indices()
        )

    def lexical_search(self, question, limit=10):
        query = MatchQuery(query=question, column="text")
        rows = (
            self.db.open_table("chunks")
            .search(query, query_type="fts")
            .select(["source_id", "chunk_id", "text", "metadata", "_score"])
            .limit(limit)
            .to_list()
        )
        return decode_hits(rows)
