"""
Test suite for project setup validation
"""
import sys
from pathlib import Path


def test_python_version():
    """Verify Python version is 3.10+"""
    assert sys.version_info >= (3, 10), "Python 3.10+ required"


def test_project_structure():
    """Verify key directories exist"""
    project_root = Path(__file__).parent.parent
    
    required_dirs = [
        "src/simulation",
        "src/brain",
        "src/orchestrator",
        "src/legal",
        "src/foresight",
        "src/common",
    ]
    
    for dir_path in required_dirs:
        full_path = project_root / dir_path
        assert full_path.exists(), f"Missing directory: {dir_path}"


def test_imports():
    """Verify core dependencies can be imported"""
    try:
        import torch
        import ray
        import gymnasium
        import botorch
        import transformers
        
        # Basic version checks
        assert hasattr(torch, "__version__")
        assert hasattr(ray, "__version__")
        
    except ImportError as e:
        raise AssertionError(f"Failed to import dependency: {e}")


def test_package_metadata():
    """Verify package metadata is correct"""
    import src
    
    assert hasattr(src, "__version__")
    assert src.__version__ == "0.1.0"
    assert hasattr(src, "__author__")


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
