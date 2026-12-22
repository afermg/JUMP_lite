from pathlib import Path

import duckdb


def test_reannotation_preserves_neighbors(tmp_path):
    query = (Path(__file__).resolve().parents[1] / 'examples/well_neighbors.sql').read_text()
    with duckdb.connect() as connection:
        connection.execute("""CREATE TABLE wells AS SELECT * FROM (VALUES
            ('query','one',1.,0.), ('rep','one',1.,0.), ('near','two',2.,0.),
            ('far','three',0.,1.), ('missing','four',NULL,1.), ('zero','four',0.,0.)
        ) AS wells(Metadata_Well_Key,Metadata_JCP2022,X_0,X_1)""")
        connection.execute("""CREATE TABLE labels AS SELECT * FROM (VALUES
            ('one','a'), ('two','a'), ('two','b')) AS labels(Metadata_JCP2022,target)""")
        profiles, labels = (str(tmp_path / name) for name in ('wells.parquet', 'labels.parquet'))
        connection.execute('COPY wells TO ?', [profiles])
        connection.execute('COPY labels TO ?', [labels])
        connection.execute('SET VARIABLE profiles = ?', [profiles])
        connection.execute('SET VARIABLE annotations = ?', [labels])
        connection.execute("SET VARIABLE query_well = 'query'")
        before = connection.execute(query).fetchall()
        connection.execute("UPDATE labels SET target='c' WHERE Metadata_JCP2022='one'")
        connection.execute('COPY labels TO ?', [labels])
        after = connection.execute(query).fetchall()
        assert [row[:3] for row in before] == [row[:3] for row in after] == [
            ('near', 'two', 1.0), ('far', 'three', 0.0)]
        assert [row[-1] for row in before] == [True, None]
        assert [row[-1] for row in after] == [False, None]
