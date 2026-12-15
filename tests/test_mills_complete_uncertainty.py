"""
Comprehensive tests for complete uncertainty propagation in MILLS method:
- Residual variance extraction
- Covariance-aware coefficient combination  
- Systematic uncertainty term
- Spatial error correlation scaling
"""

import numpy as np
import pandas as pda
import xarray as xr
from unittest.mock import MagicMock, patch

from gracemb.mills_method import MILLSMethod


class DummyGRACECollectionGrid:
    """Minimal mock for GRACECollectionGrid."""
    def __init__(self):
        self.name = "test_grace"
        self.data = MagicMock()
        self.processing = []  # Required by infer_filter_used


def _base_inputs():
    """Create minimal inputs for testing."""
    fingerprint = xr.DataArray(
        [[1.0, 0.5], [0.8, 0.3]],
        dims=["lat", "lon"],
        coords={"lat": [10, 11], "lon": [0, 1]},
        name="fingerprint"
    )
    
    area = xr.DataArray(
        [[1e4, 1e4], [1e4, 1e4]],
        dims=["lat", "lon"],
        coords={"lat": [10, 11], "lon": [0, 1]},
        name="area"
    )
    
    return fingerprint, area


# ============================================================================
# Test 1: Residual Variance Extraction
# ============================================================================

def test_mills_extracts_residual_variance():
    """Verify residual variance extraction from regression data."""
    grace = DummyGRACECollectionGrid()
    mills = MILLSMethod(grace, verbose=False)
    
    # Perfect fit: residuals = 0 → sigma_res = 0
    X_design = np.array([[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]])
    y_obs = np.array([[1.0], [3.0], [5.0]])  # y = 2*x1 + 0*x2 + noise
    X_coef = np.array([2.0, 0.0])
    
    sigma_res = mills._extract_residual_variance(X_design, y_obs, X_coef, weight=None)
    
    # Note: This is NOT a perfect fit. Let's verify it captures the residuals correctly.
    # residuals = y - X_coef @ X_design.T = [1-2, 3-4, 5-6] = [-1, -1, -1]
    # sigma_sq = sum(residuals^2) / (n_obs - n_param) = 3 / 1 = 3
    # sigma = sqrt(3) ≈ 1.732
    expected = np.sqrt(3.0)
    assert np.isclose(sigma_res, expected, atol=1e-6), \
        f"Expected sqrt(3)≈{expected}, got {sigma_res}"


def test_mills_residual_variance_with_noise():
    """Verify residual variance reflects noise in observations."""
    grace = DummyGRACECollectionGrid()
    mills = MILLSMethod(grace, verbose=False)
    
    # Line with noise: y = 2*x + noise
    X_design = np.array([[1.0, 1.0], [2.0, 1.0], [3.0, 1.0], [4.0, 1.0]])
    y_obs = np.array([[2.1], [4.05], [6.15], [7.95]])  # noise ~ ±0.1
    X_coef = np.array([2.0, 0.0])
    
    sigma_res = mills._extract_residual_variance(X_design, y_obs, X_coef, weight=None)
    
    # Rough residual variance should be > 0
    assert sigma_res > 0.0, f"Expected positive variance with noise, got {sigma_res}"
    assert sigma_res < 0.2, f"Expected noise ~0.1, got sigma_res={sigma_res}"


def test_mills_residual_variance_with_weights():
    """Verify weighted residual variance."""
    grace = DummyGRACECollectionGrid()
    mills = MILLSMethod(grace, verbose=False)
    
    X_design = np.array([[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]])
    y_obs = np.array([[1.5], [3.0], [5.5]])
    X_coef = np.array([2.0, 0.0])
    weight = np.array([1.0, 1.0, 1.0])
    
    sigma_res = mills._extract_residual_variance(X_design, y_obs, X_coef, weight=weight)
    
    # With equal weights, should be similar to unweighted
    assert sigma_res > 0.0


def test_mills_residual_variance_underdetermined():
    """Verify handling of underdetermined systems (n_obs <= n_param)."""
    grace = DummyGRACECollectionGrid()
    mills = MILLSMethod(grace, verbose=False)
    
    X_design = np.array([[1.0, 2.0], [3.0, 4.0]])  # 2x2: perfectly determined
    y_obs = np.array([[5.0], [6.0]])
    X_coef = np.array([1.0, 1.0])
    
    sigma_res = mills._extract_residual_variance(X_design, y_obs, X_coef, weight=None)
    
    assert sigma_res == 0.0, "Underdetermined systems should return 0"


# ============================================================================
# Test 2: Covariance-Aware Coefficient Combination
# ============================================================================

def test_mills_combines_with_covariance():
    """Verify that covariance terms are included in uncertainty combination."""
    grace = DummyGRACECollectionGrid()
    mills = MILLSMethod(grace, verbose=False)
    
    # sigma_a = 1.0, sigma_b = 1.0 → normally sqrt(2.0) ≈ 1.414
    sigma_terms = [1.0, 1.0]
    
    # No covariance case
    result_no_cov = mills._combine_uncertainties_with_covariance(sigma_terms, cov_matrix=None)
    assert np.isclose(result_no_cov, np.sqrt(2.0)), f"Expected sqrt(2)≈1.414, got {result_no_cov}"
    
    # Positive covariance (correlated errors) → larger uncertainty
    cov_matrix = np.array([[1.0, 0.5], [0.5, 1.0]])  # cov(a,b) = 0.5
    result_with_cov = mills._combine_uncertainties_with_covariance(sigma_terms, cov_matrix=cov_matrix)
    
    # Exact: var = 1 + 1 + 2*0.5 = 3 → sigma = sqrt(3) ≈ 1.732
    expected = np.sqrt(3.0)
    assert np.isclose(result_with_cov, expected, atol=1e-6), \
        f"With covariance: expected sqrt(3)≈1.732, got {result_with_cov}"
    
    # Covariance effect should increase uncertainty
    assert result_with_cov > result_no_cov, "Positive covariance should increase combined uncertainty"


def test_mills_combines_with_residual_variance():
    """Verify residual variance is included in coefficient uncertainty."""
    grace = DummyGRACECollectionGrid()
    mills = MILLSMethod(grace, verbose=False)
    
    sigma_terms = [1.0, 1.0]
    residual_sigma = 0.5
    
    # Without residual
    result_no_res = mills._combine_uncertainties_with_covariance(sigma_terms, residual_sigma=0.0)
    
    # With residual
    result_with_res = mills._combine_uncertainties_with_covariance(sigma_terms, residual_sigma=residual_sigma)
    
    # var_with = var_no + residual_sigma² = 2.0 + 0.25 = 2.25 → sigma = 1.5
    expected = np.sqrt(2.25)
    assert np.isclose(result_with_res, expected, atol=1e-6), \
        f"With residual: expected sqrt(2.25)=1.5, got {result_with_res}"
    
    assert result_with_res > result_no_res, "Residual variance should increase combined uncertainty"


def test_mills_combines_all_uncertainty_sources():
    """Verify complete combination of covariance + residual sources."""
    grace = DummyGRACECollectionGrid()
    mills = MILLSMethod(grace, verbose=False)
    
    sigma_a, sigma_b = 0.8, 0.6
    sigma_terms = [sigma_a, sigma_b]
    
    cov_matrix = np.array([[sigma_a**2, 0.3], [0.3, sigma_b**2]])  # cov(a,b) = 0.3
    residual_sigma = 0.4
    
    result = mills._combine_uncertainties_with_covariance(
        sigma_terms,
        cov_matrix=cov_matrix,
        residual_sigma=residual_sigma,
    )
    
    # Manual calculation:
    # σ² = σ_a² + σ_b² + 2·Cov + σ_res²
    sigma_sq = 0.64 + 0.36 + 2*0.3 + 0.16
    expected = np.sqrt(sigma_sq)
    
    assert np.isclose(result, expected, atol=1e-3), \
        f"Complete combination: expected {expected}, got {result}"


# ============================================================================
# Test 3: Spatial Error Correlation Scaling
# ============================================================================

def test_mills_spatial_correlation_single_cell():
    """Verify scaling for single cell returns 1.0."""
    grace = DummyGRACECollectionGrid()
    mills = MILLSMethod(grace, verbose=False)
    
    scale = mills._spatial_error_correlation_scale(1, region_area_km2=1e4, filter_radius_km=300.0)
    assert scale == 1.0, f"Single cell should have scale=1.0, got {scale}"


def test_mills_spatial_correlation_increases_with_cells():
    """Verify scaling increases with number of cells (correlations increase)."""
    grace = DummyGRACECollectionGrid()
    mills = MILLSMethod(grace, verbose=False)
    
    # Same region and filter: n_eff is fixed, so the scale grows with the number of cells
    scale_10 = mills._spatial_error_correlation_scale(10, region_area_km2=1e6, filter_radius_km=300.0)
    scale_100 = mills._spatial_error_correlation_scale(100, region_area_km2=1e6, filter_radius_km=300.0)
    
    # More cells should have more correlation → larger scaling factor
    assert scale_100 > scale_10 > 1.0, \
        f"Scaling should increase with cells: scale(10)={scale_10}, scale(100)={scale_100}"


def test_mills_spatial_correlation_with_filter_radius():
    """Verify the scale depends on the effective filter radius."""
    grace = DummyGRACECollectionGrid()
    mills = MILLSMethod(grace, verbose=False)
    
    # Smaller filter radius → more independent cells → smaller scale
    scale_short = mills._spatial_error_correlation_scale(100, region_area_km2=1e6, filter_radius_km=100.0)
    scale_long = mills._spatial_error_correlation_scale(100, region_area_km2=1e6, filter_radius_km=1000.0)
    
    assert scale_short < scale_long, \
        f"Shorter correlation length should give smaller scale: {scale_short} vs {scale_long}"


def test_mills_integrates_sigma_volume_with_spatial_correlation_scale():
    """Verify sigma_volume integration applies the spatial correlation scale."""
    grace = DummyGRACECollectionGrid()
    mills = MILLSMethod(grace, verbose=False)

    sigma_signal = xr.DataArray(
        [[[1.0, 1.0], [1.0, 1.0]]],
        dims=["date", "lat", "lon"],
        coords={"date": [pda.Timestamp("2020-01-01")], "lat": [10, 11], "lon": [0, 1]},
    )
    area = xr.DataArray(
        [[1e5, 1e5], [1e5, 1e5]],
        dims=["lat", "lon"],
        coords={"lat": [10, 11], "lon": [0, 1]},
    )

    base = mills._integrate_sigma_volume(sigma_signal, area)
    scaled = mills._integrate_sigma_volume(sigma_signal, area, spatial_correlation_scale=2.5)

    assert np.isclose(scaled.iloc[0, 0], 2.5 * base.iloc[0, 0], atol=1e-12)


# ============================================================================
# Test 4: Integration with Constructor Parameters
# ============================================================================

def test_mills_constructor_uncertainty_parameters():
    """Verify constructor sets uncertainty control parameters."""
    grace = DummyGRACECollectionGrid()
    mills = MILLSMethod(grace, verbose=False)
    
    assert hasattr(mills, 'include_residual_variance'), "Missing include_residual_variance"
    assert hasattr(mills, 'include_spatial_correlation'), "Missing include_spatial_correlation"
    
    # Both uncertainty terms are enabled by default
    assert mills.include_residual_variance is True, "Default should include residual variance"
    assert mills.include_spatial_correlation is True, "Default should include spatial correlation"


def test_mills_residual_variance_matches_weighted_least_squares():
    """Verify extracted residual variance is consistent with weighted LS theory."""
    grace = DummyGRACECollectionGrid()
    mills = MILLSMethod(grace, verbose=False)
    
    # Use weighted data
    X_design = np.array([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])
    y_obs = np.array([[1.0], [1.1], [0.9], [1.05]])
    X_coef = np.array([1.0, 0.0])
    weight = np.array([1.0, 1.0, 1.0, 1.0])
    
    sigma_res = mills._extract_residual_variance(X_design, y_obs, X_coef, weight=weight)
    
    # Manual calculation for comparison
    residuals = y_obs.flatten() - X_design @ X_coef
    sigma_sq_manual = np.sum(weight * residuals**2) / (4 - 2)
    sigma_manual = np.sqrt(sigma_sq_manual)
    
    assert np.isclose(sigma_res, sigma_manual, atol=1e-6), \
        f"Residual extraction should match manual calculation: {sigma_res} vs {sigma_manual}"


if __name__ == "__main__":
    # Run all tests
    import pytest
    pytest.main([__file__, "-v"])
