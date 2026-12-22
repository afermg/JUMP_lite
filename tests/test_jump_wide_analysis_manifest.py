import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from prep import build_jump_wide_analysis_manifest as builder


def run_filter(sites):
    identity = ("source_1", "batch_2", "plate", "C22")
    columns = {
        name: [value] * len(sites) for name, value in zip(builder.IDENTITY, identity)
    }
    table = pa.table(
        {**columns, "Metadata_Site": sites, "payload": list(range(len(sites)))}
    )
    reasons = {
        "__".join((*identity, site)): reason
        for site, reason in [("2", builder.ZERO), ("3", builder.MISSING)]
    }
    source = pa.BufferOutputStream()
    pq.write_table(table, source)
    output = pa.BufferOutputStream()
    with pq.ParquetWriter(output, table.schema) as writer:
        count = builder.filter_batches(
            pq.ParquetFile(source.getvalue()), reasons, writer
        )
    result = pq.read_table(output.getvalue())
    assert count == result.num_rows
    return result, table


def test_keeps_siblings_order_and_payload():
    result, source = run_filter(["4", "2", "1"])
    assert result.equals(source.take([0, 2]))


@pytest.mark.parametrize("sites", [["1"], ["2", "2"], ["2", "3"], [None, "2"]])
def test_rejects_wrong_cohort(sites):
    with pytest.raises(ValueError):
        run_filter(sites)
