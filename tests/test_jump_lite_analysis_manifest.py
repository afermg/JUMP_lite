import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import polars as pl

from prep.build_jump_lite_analysis_manifest import (
    COORDINATES,
    METADATA,
    PARENT_FILES,
    build,
)


POLICY_NAME = "jump_lite_analysis_v1_exclusions.json"
E18 = "source_13__20221017_Run3__CP-CC9-R3-03__E18"
D20 = "source_2__20210823_Batch_10__1086292006__D20"


class JumpLiteAnalysisManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = build()

    def test_only_reviewed_wells_are_removed(self):
        policy = json.loads((METADATA / POLICY_NAME).read_text())
        cases = {case["excluded_well"]: case for case in policy["exclusions"]}
        self.assertEqual(len(cases), 20)
        self.assertEqual(
            sum(not any(case["lossless_nuclei_per_site"]) for case in cases.values()),
            19,
        )
        reverse = cases["source_7__20210803_Run5__CP5-SC1-10__O08"]
        self.assertEqual(reverse["lossless_cells_per_site"], [0] * 4)
        self.assertEqual(sum(reverse["lossless_nuclei_per_site"]), 2)
        self.assertEqual(cases[E18]["unused_same_well_sites_reviewed"], [4, 5, 6, 7, 8])
        self.assertEqual(cases[E18]["unused_sites_lossless_nuclei"], [0] * 5)
        self.assertEqual(cases[D20]["excluded_sites"], [1, 2, 3, 4])
        self.assertEqual(cases[D20]["lossless_cells_per_site"], [7, 5, 11, 3])
        self.assertEqual(cases[D20]["lossless_nuclei_per_site"], [0] * 4)
        for kind, removed in (
            ("site_manifest", 80),
            ("well_manifest", 20),
            ("perturbation_metadata", 20),
        ):
            with self.subTest(kind=kind):
                original = pl.read_parquet(METADATA / f"jump_lite_v1_{kind}.parquet")
                current = self.tables[kind]
                keep = ~pl.concat_str(COORDINATES, separator="__").is_in(list(cases))
                self.assertEqual(original.height - current.height, removed)
                self.assertTrue(current.equals(original.filter(keep)))

    def test_policy_rejects_nonempty_nuclei_and_wrong_site_identities(self):
        for column, values, message in (
            ("lossless_nuclei_per_site", [0, 1, 0, 0], "empty compartment"),
            ("lossless_nuclei_per_site", [0, -1, 0, 0], "empty compartment"),
            ("excluded_sites", [1, 2, 3, 5], "Site identities differ"),
        ):
            with self.subTest(column=column), TemporaryDirectory() as directory:
                metadata = Path(directory)
                policy = json.loads((METADATA / POLICY_NAME).read_text())
                case = next(
                    case
                    for case in policy["exclusions"]
                    if case["excluded_well"] == D20
                )
                case[column] = values
                (metadata / POLICY_NAME).write_text(json.dumps(policy))
                for kind in PARENT_FILES:
                    filename = f"jump_lite_v1_{kind}.parquet"
                    (metadata / filename).symlink_to(METADATA / filename)
                with self.assertRaisesRegex(ValueError, message):
                    build(metadata)

    def test_committed_tables_match_and_well_membership_agrees(self):
        for kind, generated in self.tables.items():
            with self.subTest(kind=kind):
                actual = pl.read_parquet(
                    METADATA / f"jump_lite_analysis_v1_{kind}.parquet"
                )
                self.assertTrue(actual.equals(generated))
        sites = self.tables["site_manifest"]
        wells = self.tables["well_manifest"].sort(COORDINATES)
        self.assertEqual(sites.height, 655021)
        self.assertEqual(wells.height, 163756)
        self.assertTrue(
            sites.select(COORDINATES).unique().sort(COORDINATES).equals(wells)
        )
        self.assertTrue(
            self.tables["perturbation_metadata"]
            .select(COORDINATES)
            .sort(COORDINATES)
            .equals(wells)
        )
