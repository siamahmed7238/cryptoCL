import pytest

from scanner.config import load_config


@pytest.fixture
def cfg():
    """Default configuration, demo source (so nothing can touch the network)."""
    return load_config(None, {"source": "demo"})
