import pytest

from anon import config as anon_config


def pytest_collection_modifyitems(config, items):
    """Salta los tests marcados con @pytest.mark.data si no existe data/ (p. ej., en un clon limpio)."""
    if anon_config.DATA_DIR.is_dir():
        return
    skip = pytest.mark.skip(reason="necesita datos reales en data/, que no existe")
    for item in items:
        if "data" in item.keywords:
            item.add_marker(skip)
