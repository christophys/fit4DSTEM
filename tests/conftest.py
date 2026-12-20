import pytest


@pytest.fixture(autouse=True)
def synchronous_panel(monkeypatch):
    """The data source panel of tab 1 (emingest.datasource) runs its callbacks in the calling thread."""
    try:
        from emingest import datasource
    except ImportError:
        return
    monkeypatch.setattr(datasource.DataSource, "synchronous", True)
