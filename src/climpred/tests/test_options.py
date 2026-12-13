import warnings

import pytest
from pytest_lazy_fixtures import lf as lazy_fixture

import climpred
from climpred.options import OPTIONS


@pytest.mark.skip  # some error when unpinning xarray <= 2022.10.0
@pytest.mark.parametrize("cross_validate", [False, True])
def test_seasonality_remove_bias(hindcast_recon_1d_dm, cross_validate):
    """Test the climpred.set_option(seasonality) changes bias reduction."""
    hindcast = hindcast_recon_1d_dm
    hindcast._datasets["initialized"] = (
        hindcast.get_initialized().resample(init="1MS").interpolate("linear")
    )

    alignment = "maximize"
    kw = {
        "metric": "mse",
        "comparison": "e2o",
        "dim": "init",
        "alignment": alignment,
        "reference": None,
    }

    with climpred.set_options(seasonality="dayofyear"):
        dayofyear_seasonality = hindcast.remove_bias(
            alignment=alignment, cross_validate=cross_validate
        )
    with climpred.set_options(seasonality="weekofyear"):
        weekofyear_seasonality = hindcast.remove_bias(
            alignment=alignment, cross_validate=cross_validate
        )

    assert not dayofyear_seasonality.get_initialized().to_array().isnull().all()
    assert not weekofyear_seasonality.get_initialized().to_array().isnull().all()
    assert not weekofyear_seasonality.get_initialized().equals(
        dayofyear_seasonality.get_initialized()
    )
    assert not weekofyear_seasonality.verify(**kw).equals(
        dayofyear_seasonality.verify(**kw)
    )


def test_seasonality_climatology(hindcast_recon_1d_dm):
    """Test the climpred.set_option(seasonality) changes climatology."""
    hindcast = hindcast_recon_1d_dm
    alignment = "maximize"
    kw = {
        "metric": "mse",
        "comparison": "e2o",
        "dim": "init",
        "alignment": alignment,
        "reference": "climatology",
    }
    with climpred.set_options(seasonality="dayofyear"):
        dayofyear_seasonality = hindcast.verify(**kw).sel(skill="climatology")
    with climpred.set_options(seasonality="month"):
        month_seasonality = hindcast.verify(**kw).sel(skill="climatology")
    assert not month_seasonality.identical(dayofyear_seasonality)


@pytest.mark.parametrize(
    "hindcast",
    [lazy_fixture("hindcast_recon_1d_dm"), lazy_fixture("hindcast_recon_1d_mm")],
)
def test_seasonality_season_climatology(hindcast):
    """Test the climatology reference with seasonality="season" for sub-annual inits."""
    with climpred.set_options(seasonality="season"):
        skill = hindcast.verify(
            metric="mse",
            comparison="e2o",
            dim="init",
            alignment="maximize",
            reference="climatology",
        )
    assert skill.sel(skill="climatology").to_array().notnull().any()


@pytest.mark.parametrize("option_bool", [False, True])
def test_option_warn_for_failed_PredictionEnsemble_xr_call(
    hindcast_recon_1d_dm, option_bool
):
    with climpred.set_options(warn_for_failed_PredictionEnsemble_xr_call=option_bool):
        if option_bool:
            with pytest.warns(UserWarning) as record:
                hindcast_recon_1d_dm.sel(lead=[1, 2])
            assert len(record) > 0
        else:
            with warnings.catch_warnings(record=True) as record:
                warnings.simplefilter("error")
                hindcast_recon_1d_dm.sel(lead=[1, 2])
            assert len(record) == 0


@pytest.mark.parametrize("option_bool", [False, True])
def test_climpred_warnings(hindcast_recon_1d_dm, option_bool):
    with climpred.set_options(warn_for_failed_PredictionEnsemble_xr_call=True):
        with climpred.set_options(climpred_warnings=option_bool):
            if option_bool:
                with pytest.warns(UserWarning) as record:
                    hindcast_recon_1d_dm.sel(lead=[1, 2])
                assert len(record) > 0
            else:
                with warnings.catch_warnings(record=True) as record:
                    warnings.simplefilter("error")
                    hindcast_recon_1d_dm.sel(lead=[1, 2])
                assert len(record) == 0


def test_option_resample_iterations_func(hindcast_recon_1d_ym):
    """Singleton dimension makes resample_iterations_idx fail for py < 3.11"""
    with climpred.set_options(resample_iterations_func="resample_iterations_idx"):
        hindcast_recon_1d_ym.expand_dims("lon").bootstrap(
            metric="mse",
            comparison="e2o",
            dim="init",
            alignment="maximize",
            iterations=2,
            resample_dim="member",
        )

    with climpred.set_options(resample_iterations_func="resample_iterations"):
        hindcast_recon_1d_ym.expand_dims("lon").bootstrap(
            metric="mse",
            comparison="e2o",
            dim="init",
            alignment="maximize",
            iterations=2,
            resample_dim="member",
        )


class TestWarningContextRestore:
    @pytest.fixture(autouse=True)
    def add_standard_imports(self):
        # These state-only tests need no ensemble fixtures; isolate OPTIONS.
        original = OPTIONS.copy()
        yield
        OPTIONS.clear()
        OPTIONS.update(original)

    def test_plain_exit(self):
        OPTIONS.update({key: True for key in OPTIONS if "warn" in key})
        before = OPTIONS.copy()
        with climpred.set_options(climpred_warnings=False):
            assert all(not OPTIONS[key] for key in OPTIONS if "warn" in key)
        assert OPTIONS == before

    def test_mixed_previous_state(self):
        flags = [key for key in OPTIONS if "warn" in key]
        OPTIONS.update({key: False for key in flags})
        OPTIONS[next(key for key in flags if key != "climpred_warnings")] = True
        before = OPTIONS.copy()
        with climpred.set_options(climpred_warnings=False):
            assert all(not OPTIONS[key] for key in flags)
        assert OPTIONS == before

    def test_exception_exit(self):
        OPTIONS.update({key: True for key in OPTIONS if "warn" in key})
        before = OPTIONS.copy()
        with pytest.raises(RuntimeError, match="context exit"):
            with climpred.set_options(climpred_warnings=False):
                raise RuntimeError("context exit")
        assert OPTIONS == before
