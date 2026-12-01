import numpy as np

from fit4dstem import hpc, supercell as sc


def _model():
    pm = np.full((20, 30, 6), np.nan)
    pm[5:15, 5:25] = [50.0, 1.0, -2.0, 10.0, 3.0, 0.0]
    pm[8:10, 5:25, 5] = 1.0
    m = sc.SampleModel.from_maps((20, 30), 0.3, 0.4, 1.0, (5, 15, 5, 25), pm, n_layers=4, margin_cells=2)
    m.strain = np.zeros(m.shape + (3,))
    m.x_sr = np.zeros(m.shape)
    return m


def test_model_roundtrip(tmp_path):
    m = _model()
    m.uw[3, 4, 2] = (7.0, -3.0)
    hpc.save_model(tmp_path / "m.npz", m)
    r = hpc.load_model(tmp_path / "m.npz")
    assert r.shape == m.shape and np.allclose(r.uw, m.uw) and np.array_equal(r.sto, m.sto)
    assert np.allclose(r.scan_position(3, 4), m.scan_position(3, 4))
    assert r.strain.shape == m.shape + (3,)


def test_tiles_share_every_column_once():
    m = _model()
    cells = sorted(m.cells_in((5, 15, 5, 25)))
    td = hpc.tiles(cells, 4)
    seen = []
    for colour in (0, 1):
        for task in range(3):
            for k in hpc.share(td, colour, task, 3):
                assert (k[0] + k[1]) % 2 == colour
                seen += td[k]
    assert sorted(seen) == cells
