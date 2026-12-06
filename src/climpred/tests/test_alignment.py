import pytest
import xskillscore as xs

from climpred import HindcastEnsemble


@pytest.mark.parametrize("alignment", ["same_inits", "same_verifs"])
def test_disjoint_verif_time(small_initialized_da, small_verif_da, alignment):
    """Tests that alignment works with disjoint time in the verification
    data, i.e., non-continuous time sampling to verify against."""
    hind = small_initialized_da
    verif = small_verif_da.drop_sel(time=1992)
    actual = (
        HindcastEnsemble(hind)
        .add_observations(verif)
        .verify(comparison="e2o", dim="init", alignment=alignment, metric="mse")
    )
    assert actual.notnull().all()
    # hindcast inits: [1990, 1991, 1992, 1993]
    # verif times: [1990, 1991, 1993, 1994]
    a = hind.sel(init=[1990, 1992, 1993]).rename({"init": "time"})
    b = verif.sel(time=[1991, 1993, 1994])
    a["time"] = b["time"]
    expected = xs.mse(a, b, "time")
    assert actual == expected


@pytest.mark.parametrize("alignment", ["same_inits", "same_verifs"])
def test_disjoint_inits(small_initialized_da, small_verif_da, alignment):
    """Tests that alignment works with disjoint inits in the verification
    data, i.e., non-continuous initializing to verify with."""
    hind = small_initialized_da.drop_sel(init=1991)
    verif = small_verif_da
    actual = (
        HindcastEnsemble(hind)
        .add_observations(verif)
        .verify(comparison="e2o", dim="init", alignment=alignment, metric="mse")
    )
    assert actual.notnull().all()
    # hindcast inits: [1990, 1992, 1993]
    # verif times: [1990, 1991, 1992, 1993, 1994]
    a = hind.rename({"init": "time"})
    b = verif.sel(time=[1991, 1993, 1994])
    a["time"] = b["time"]
    expected = xs.mse(a, b, "time")
    assert actual == expected


def test_same_verifs_valid_time_no_nan(hindcast_hist_obs_1d):
    """Test that no NaNs are in valid_time coordinate for same_verifs."""
    skill = hindcast_hist_obs_1d.verify(
        metric="rmse",
        comparison="e2o",
        dim=[],  # important
        alignment="same_verifs",
    )
    assert not skill.coords["valid_time"].isnull().any()
