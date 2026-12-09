"""Tests for the package-level re-exports."""

import alp_data
import alp_data.datasets


def test_package_reexports_all_datasets() -> None:
    """Every dataset in `alp_data.datasets.__all__` is in `alp_data.__all__` and importable."""
    missing = set(alp_data.datasets.__all__) - set(alp_data.__all__)
    assert not missing, f"Datasets missing from alp_data.__all__: {sorted(missing)}"
    for name in alp_data.datasets.__all__:
        assert getattr(alp_data, name) is getattr(alp_data.datasets, name)


def test_package_all_has_no_duplicates() -> None:
    """`alp_data.__all__` lists each name once."""
    assert len(alp_data.__all__) == len(set(alp_data.__all__))
