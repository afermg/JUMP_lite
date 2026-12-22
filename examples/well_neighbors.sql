WITH vectors AS (
    SELECT Metadata_Well_Key, Metadata_JCP2022,
           list_value(*COLUMNS('^X_[0-9]+$'))::DOUBLE[] AS embedding
    FROM read_parquet(getvariable('profiles'))
    WHERE Metadata_JCP2022 IS NOT NULL
), eligible AS (
    SELECT * FROM vectors
    WHERE list_count(embedding) = len(embedding)
      AND list_sum(list_transform(embedding, lambda value: value * value)) > 0
      AND isfinite(list_sum(list_transform(embedding, lambda value: value * value)))
), query AS (
    SELECT CASE WHEN count(*) = 1 THEN first(embedding)
                ELSE error('Choose exactly one eligible query well from this file') END AS embedding,
           first(Metadata_JCP2022) AS perturbation
    FROM eligible WHERE Metadata_Well_Key = getvariable('query_well')
), nearest AS (
    SELECT eligible.Metadata_Well_Key, eligible.Metadata_JCP2022, query.perturbation,
           list_cosine_similarity(eligible.embedding, query.embedding) AS similarity
    FROM eligible CROSS JOIN query
    WHERE eligible.Metadata_JCP2022 <> query.perturbation
    ORDER BY similarity DESC, Metadata_Well_Key LIMIT 10
), targets AS (
    SELECT Metadata_JCP2022, list(DISTINCT target ORDER BY target) AS labels
    FROM read_parquet(getvariable('annotations')) WHERE target IS NOT NULL
    GROUP BY Metadata_JCP2022
)
SELECT nearest.Metadata_Well_Key, nearest.Metadata_JCP2022, similarity,
       candidate.labels AS candidate_targets, list_has_any(candidate.labels, source.labels) AS shares_target
FROM nearest
LEFT JOIN targets AS candidate ON candidate.Metadata_JCP2022 = nearest.Metadata_JCP2022
LEFT JOIN targets AS source ON source.Metadata_JCP2022 = nearest.perturbation
ORDER BY similarity DESC, nearest.Metadata_Well_Key;
