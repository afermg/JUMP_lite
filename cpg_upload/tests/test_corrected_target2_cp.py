from pathlib import Path
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from correct_target2_cp_profiles import counts_for_well, sha


def test_repeated_labels_follow_historical_well_count(tmp_path):
    entries = []
    for site, labels, compartments in [('one', [1, 1, 2], ['cell', 'nuclei', 'nuclei']),
                                        ('two', [1, 3], ['cell', 'cell']), ('empty', [], [])]:
        path = tmp_path / (site + '.parquet')
        pq.write_table(pa.table({'Metadata_Site_Key': [site] * len(labels), 'metadata_object': compartments,
                                 'metadata_label': labels}), path)
        entries.append((site, path, dict(site=site, status='complete', output_sha256=sha(path), rows=len(labels))))
    assert counts_for_well(entries) == (2, 2)
    entries[0][2]['output_sha256'] = '0' * 64
    with pytest.raises(AssertionError):
        counts_for_well(entries)
