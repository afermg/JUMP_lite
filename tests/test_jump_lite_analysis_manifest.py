import json
import unittest

import polars as pl

from prep.build_jump_lite_analysis_manifest import COORDINATES, METADATA, build


class JumpLiteAnalysisManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = build()

    def test_only_reviewed_well_is_removed(self):
        excluded_key = "source_13__20221017_Run3__CP-CC9-R3-03__E18"
        policy = json.loads(
            (METADATA / "jump_lite_analysis_v1_exclusions.json").read_text()
        )
        self.assertEqual(policy["excluded_well"], excluded_key)
        self.assertEqual(policy["unused_same_well_sites_reviewed"], [4, 5, 6, 7, 8])
        self.assertEqual(policy["unused_sites_lossless_nuclei"], [0] * 5)
        for kind, removed in (
            ("site_manifest", 4),
            ("well_manifest", 1),
            ("perturbation_metadata", 1),
        ):
            with self.subTest(kind=kind):
                original = pl.read_parquet(METADATA / f"jump_lite_v1_{kind}.parquet")
                current = self.tables[kind]
                keep = pl.concat_str(COORDINATES, separator="__") != excluded_key
                self.assertEqual(original.height - current.height, removed)
                self.assertTrue(current.equals(original.filter(keep)))

    def test_committed_tables_match_and_well_membership_agrees(self):
        for kind, generated in self.tables.items():
            with self.subTest(kind=kind):
                actual = pl.read_parquet(
                    METADATA / f"jump_lite_analysis_v1_{kind}.parquet"
                )
                self.assertTrue(actual.equals(generated))
        sites = self.tables["site_manifest"]
        wells = self.tables["well_manifest"].sort(COORDINATES)
        self.assertEqual(sites.height, 655097)
        self.assertEqual(wells.height, 163775)
        self.assertTrue(
            sites.select(COORDINATES).unique().sort(COORDINATES).equals(wells)
        )
        self.assertTrue(
            self.tables["perturbation_metadata"]
            .select(COORDINATES)
            .sort(COORDINATES)
            .equals(wells)
        )
