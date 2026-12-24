"""Read BEIR JSONL and qrels, and install the checksum-verified SciFact archive."""
import argparse
import csv
import hashlib
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

SCIFACT = Path("data/scifact")
SCIFACT_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
# https://github.com/beir-cellar/beir/wiki/Datasets-available
SCIFACT_MD5 = "5f7d1de60b170fc8027bb7898e2efca1"
SCIFACT_PAPERS = 5183
SCIFACT_TEST_QUERIES = 300
MEMBERS = ("corpus.jsonl", "queries.jsonl", "qrels/train.tsv", "qrels/test.tsv")
TEXT_PREPARATION = "title + one space + abstract, strip outer whitespace"


@dataclass(frozen=True)
class Paper:
    title: str
    abstract: str

    @property
    def text(self):
        return f"{self.title} {self.abstract}".strip()


def load_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def text_rows(path):
    rows = {}
    for row in load_jsonl(path):
        doc_id, value = row["_id"], row["text"]
        if not isinstance(doc_id, str) or not doc_id or doc_id in rows:
            raise ValueError(f"Missing, invalid or duplicate ID in {path.name}: {doc_id!r}")
        if not isinstance(value, str):
            raise ValueError(f"Expected string text in {path.name} for {doc_id}")
        rows[doc_id] = row
    if not rows:
        raise ValueError(f"{path.name} is empty")
    return rows


def papers(folder):
    result = {}
    for doc_id, row in text_rows(folder / "corpus.jsonl").items():
        title = row.get("title", "")
        if not isinstance(title, str):
            raise ValueError(f"Expected string title for paper {doc_id}")
        result[doc_id] = Paper(title, row["text"])
    return result


def corpus(folder):
    return {doc_id: paper.text for doc_id, paper in papers(folder).items()}


def cases(folder, split, doc_ids=None):
    if split not in ("train", "test"):
        raise ValueError(f"Unknown judgments split: {split}")
    if doc_ids is None:
        doc_ids = papers(folder)
    queries = text_rows(folder / "queries.jsonl")
    labels = {}
    seen = set()
    with (folder / "qrels" / f"{split}.tsv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != ["query-id", "corpus-id", "score"]:
            raise ValueError(f"Invalid {split} qrels header")
        for row in reader:
            qid, doc_id = row["query-id"], row["corpus-id"]
            if (qid not in queries or doc_id not in doc_ids or None in row
                    or row["score"] is None or (qid, doc_id) in seen):
                raise ValueError(f"Invalid {split} judgment at line {reader.line_num}")
            seen.add((qid, doc_id))
            relevant = labels.setdefault(qid, set())
            if int(row["score"]) > 0:
                relevant.add(doc_id)
    if not labels:
        raise ValueError(f"No labeled queries in the {split} split")
    return [(qid, queries[qid]["text"], labels[qid]) for qid in sorted(labels)]


def scifact_cases(folder, split, doc_ids):
    if len(doc_ids) != SCIFACT_PAPERS:
        raise ValueError(f"Expected {SCIFACT_PAPERS:,} SciFact papers, got {len(doc_ids):,}")
    result = cases(folder, split, doc_ids)
    if split == "test" and len(result) != SCIFACT_TEST_QUERIES:
        raise ValueError(f"Expected {SCIFACT_TEST_QUERIES} labeled test queries, got {len(result)}")
    return result


def validate_scifact(folder):
    doc_ids = papers(folder)
    train = scifact_cases(folder, "train", doc_ids)
    test = scifact_cases(folder, "test", doc_ids)
    if {row[0] for row in train}.intersection(row[0] for row in test):
        raise ValueError("SciFact train and test judgments overlap")
    return len(doc_ids), len(train), len(test)


def download_scifact(folder=SCIFACT):
    if folder.exists():
        return validate_scifact(folder)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
        root = Path(temp)
        archive = root / "scifact.zip"
        with urlopen(SCIFACT_URL, timeout=60) as source, archive.open("wb") as target:
            shutil.copyfileobj(source, target)
        with archive.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "md5").hexdigest()
        if checksum != SCIFACT_MD5:
            raise ValueError(f"SciFact checksum mismatch: expected {SCIFACT_MD5}, got {checksum}")
        staging = root / "scifact"
        with ZipFile(archive) as zipped:
            for member in MEMBERS:
                target = staging / member
                target.parent.mkdir(parents=True, exist_ok=True)
                with zipped.open("scifact/" + member) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
        counts = validate_scifact(staging)
        staging.rename(folder)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["download-scifact"])
    parser.parse_args()
    try:
        count, train, test = download_scifact()
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"SciFact setup failed: {error}\n")
    print(f"SciFact validated: {count:,} papers, {train} train queries, {test} test queries")
