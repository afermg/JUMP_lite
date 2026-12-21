import numpy as np
import pytest
import zarr

from reproducibility.table_s6.reprocess import UndefinedInput, infer_site, load_image, open_ledger, prepare_tiles


@pytest.mark.parametrize('version,last_chunk', [(2, '0.0.1'), (3, 'c/0/0/1')])
def test_every_source_chunk_is_required(tmp_path, version, last_chunk):
    site = tmp_path / 'site'
    array = zarr.open_array(site, mode='w', shape=(5, 2, 4), chunks=(5, 2, 2), dtype='u2', zarr_format=version)
    array[:] = 7
    image, receipt = load_image(tmp_path, 'site')
    assert (image == 7).all() and len(receipt['chunks_sha256']) == 2
    path = site / last_chunk
    path.unlink()
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path, 'site')
    path.touch()
    with pytest.raises(ValueError, match='Empty'):
        load_image(tmp_path, 'site')


@pytest.mark.parametrize('model,size,indices,clip,uint8,standard', [
    ('dinov2', 224, [1, 0, 3], False, False, True),
    ('openphenom', 256, [0, 1, 2, 3, 4], True, True, True),
    ('subcell', 448, [1, 0, 3, 4], True, False, False),
])
def test_published_numeric_recipe(model, size, indices, clip, uint8, standard):
    rng = np.random.default_rng(12)
    image = rng.integers(0, 65536, (5, size + 7, size * 2 + 11), dtype=np.uint16)
    original = image.copy()
    expected = image[indices].astype(np.float64)
    if clip:
        low = np.percentile(expected, .5, axis=(1, 2), keepdims=True)
        high = np.percentile(expected, 99.5, axis=(1, 2), keepdims=True)
        expected = np.clip((expected - low) / (high - low), 0, 1)
    if uint8:
        expected = (255 * expected).astype(np.uint8)
    if standard:
        expected = (expected - expected.mean(axis=(1, 2), keepdims=True)) / expected.std(axis=(1, 2), keepdims=True)
    tiles = prepare_tiles(image, model)
    assert tiles.shape == (2, len(indices), size, size)
    np.testing.assert_array_equal(tiles[0], expected[:, :size, :size].astype(np.float32))
    np.testing.assert_array_equal(tiles[1], expected[:, :size, size:2 * size].astype(np.float32))
    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize('model', ['dinov2', 'subcell', 'openphenom'])
def test_undefined_preprocessing_is_explicit(model):
    with pytest.raises(UndefinedInput):
        prepare_tiles(np.ones((5, 448, 448), dtype=np.uint16), model)


def test_dual_matches_first_pass_and_retains_other():
    image = np.random.default_rng(4).integers(1, 1000, (5, 448, 448), dtype=np.uint16)
    def predict(batch):
        return np.tile(batch[:, :, 0, 0], (1, 128))
    result, rejected = infer_site(image, {'dinov2': predict}, batch_size=2)
    assert not rejected
    assert result['dinov2_dual'].shape == (4, 768)
    np.testing.assert_array_equal(result['dinov2_dual'][:, :384], result['dinov2'])
    np.testing.assert_array_equal(result['dinov2_dual'][:, 384:], result['dinov2_dna_er_rna'])
    assert not np.array_equal(result['dinov2'], result['dinov2_dna_er_rna'])


def test_exclusions_are_not_fake_embeddings():
    result, rejected = infer_site(np.zeros((5, 448, 448)), {'dinov2': lambda x: None})
    assert not result
    assert 'dinov2' in rejected


def test_bad_model_output_fails():
    image = np.random.default_rng(8).normal(size=(5, 448, 448))
    with pytest.raises(ValueError, match='invalid shape'):
        infer_site(image, {'dinov2': lambda x: np.zeros((len(x), 1))})


def test_ledger_never_mixes_contracts(tmp_path):
    path = tmp_path / 'new'
    db = open_ledger(path, {'model': 'a'})
    db.close()
    open_ledger(path, {'model': 'a'}).close()
    with pytest.raises(ValueError, match='changed'):
        open_ledger(path, {'model': 'b'})
    historical = tmp_path / 'old'
    historical.mkdir()
    (historical / 'output').write_bytes(b'old')
    with pytest.raises(ValueError, match='Nonempty'):
        open_ledger(historical, {'model': 'a'})
    assert (historical / 'output').read_bytes() == b'old'
