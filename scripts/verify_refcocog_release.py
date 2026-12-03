"""Cross-check RefCOCOg UMD test expressions against MDETR's independent public conversion."""

import argparse
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import tarfile

import pyarrow.parquet as pq

from cir.refcocog_panel import EXPECTED

MD5 = "b5a931ab67cbc8471fff7adb92398e34"
MEMBER = "OpenSource/finetune_refcocog_test.json"


def digest(path, algorithm):
    with path.open("rb") as f:
        return file_digest(f, algorithm).hexdigest()


def verify(archive, parquet):
    if digest(archive, "md5") != MD5 or digest(parquet, "sha256") != EXPECTED:
        raise ValueError("Archive or source Parquet checksum differs from upstream")
    with tarfile.open(archive, "r|gz") as bundle:
        for member in bundle:
            if member.name == MEMBER and member.isfile():
                raw = bundle.extractfile(member).read()
                break
        else:
            raise ValueError("Missing MDETR RefCOCOg test JSON")
    mdetr = json.loads(raw)
    objects = {a["image_id"]: a for a in mdetr["annotations"]}
    official = Counter()
    for im in mdetr["images"]:
        a = objects[im["id"]]
        official[
            (
                im["original_id"],
                a["original_id"],
                a["category_id"],
                tuple(a["bbox"]),
                im["caption"],
            )
        ] += 1

    def tokens(text):
        return tuple(re.findall(r"\w+", text.casefold()))

    def lexical(counter):
        result = Counter()
        for (*key, text), count in counter.items():
            result[(*key, tokens(text))] += count
        return result

    refs = pq.read_table(parquet).to_pylist()
    exact, lex = {}, {}
    for key in ("raw", "sent"):
        source = Counter(
            (
                r["image_id"],
                r["ann_id"],
                r["category_id"],
                tuple(json.loads(r["raw_anns"])["bbox"]),
                s[key],
            )
            for r in refs
            for s in r["sentences"]
        )
        exact[key] = (source & official).total()
        lex[key] = (lexical(source) & lexical(official)).total()
    return dict(
        mdetr_archive="https://zenodo.org/records/4729015/files/mdetr_annotations.tar.gz",
        mdetr_archive_md5=MD5,
        member=MEMBER,
        member_sha256=sha256(raw).hexdigest(),
        parquet_sha256=EXPECTED,
        mdetr_expressions=official.total(),
        parquet_expressions=source.total(),
        method="Multiset intersection requiring original image ID, target annotation ID, category ID, four exact source xywh floats and expression. Lexical comparison casefolds Unicode and extracts word tokens; published inference uses the original raw text.",
        exact_matches_by_parquet_text_column=exact,
        lexical_matches_by_parquet_text_column=lex,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(verify(args.archive, args.parquet), indent=2) + "\n"
    )
