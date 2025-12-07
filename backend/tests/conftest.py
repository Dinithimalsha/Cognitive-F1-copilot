"""Common test fixtures and utilities"""
import pytest
from pathlib import Path


@pytest.fixture(scope="session")
def project_root():
    """Return project root directory"""
    return Path(__file__).parent.parent


@pytest.fixture(scope="session")
def test_data_dir(project_root):
    """Return test data directory"""
    return project_root / "tests" / "data"


@pytest.fixture
def sample_telemetry():
    """Generate sample telemetry data for testing"""
    return {
        "time": 1234567890.0,
        "lap_number": 5,
        "speed": 285.5,
        "throttle": 1.0,
        "brake": 0.0,
        "battery_soc": 0.75,
        "mgu_k_deployment": 120.0,
        "aero_mode": "Z-MODE",
        "tire_compound": "SOFT",
    }
