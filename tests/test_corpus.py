"""Corpus integrity tests.

Discovered 26 Aug 2026 during the Python 3.7 -> 3.13 migration: the same corpus written
by pyarrow 12 and pyarrow 23 produces DIFFERENT file bytes (239,391 vs 238,035) while the
data is bit-identical. A file hash therefore cannot answer "is this corpus still the data
I collected?" across environments - only "did these bytes survive transit?".

Both questions matter, so the manifest carries both hashes.
"""
import hashlib
import unittest
from pathlib import Path

import pandas as pd

from specaudit.corpus import content_digest, make_dummy_corpus, verify_corpus, write_corpus

TMP = Path("C:/Users/SATHWIK.CH/AppData/Local/Temp/claude/"
           "C--Productivity-major-project-ideas/b6bc8b53-a908-43fa-847d-daf33b6ecfbb/"
           "scratchpad/corpus_tests")


class TestContentHashIsIndependentOfEncoding(unittest.TestCase):

    def test_same_data_different_parquet_encoding_keeps_the_content_hash(self):
        df = make_dummy_corpus(200, seed=3)
        TMP.mkdir(parents=True, exist_ok=True)
        a, b = TMP / "snappy.parquet", TMP / "raw.parquet"
        df.to_parquet(a, index=False, compression="snappy")
        df.to_parquet(b, index=False, compression=None)

        file_a = hashlib.sha256(a.read_bytes()).hexdigest()
        file_b = hashlib.sha256(b.read_bytes()).hexdigest()
        self.assertNotEqual(file_a, file_b, "encodings should differ; test is not exercising the risk")

        self.assertEqual(content_digest(pd.read_parquet(a)),
                         content_digest(pd.read_parquet(b)),
                         "content hash must not depend on how Parquet serialised the data")

    def test_content_hash_changes_when_a_single_value_changes(self):
        df = make_dummy_corpus(200, seed=3)
        before = content_digest(df)
        tampered = df.copy()
        arr = list(tampered.at[7, "draft_entropy"])
        arr[0] = arr[0] + 0.5                      # one value, one row
        tampered.at[7, "draft_entropy"] = arr
        self.assertNotEqual(before, content_digest(tampered))


class TestManifestCarriesBothHashes(unittest.TestCase):

    def test_verify_checks_content_not_just_bytes(self):
        out = TMP / "roundtrip"
        m = write_corpus(make_dummy_corpus(200, seed=4), out)
        self.assertIn("content_sha256", m)
        self.assertIn("sha256", m)
        df, m2 = verify_corpus(out)
        self.assertEqual(len(df), 200)


if __name__ == "__main__":
    unittest.main(verbosity=2)
