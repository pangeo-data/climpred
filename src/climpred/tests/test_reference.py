import numpy as np
import pytest
import xarray as xr

from climpred import HindcastEnsemble, set_options


@pytest.mark.parametrize("seasonality", ["month", "season", "dayofyear", "weekofyear"])
@pytest.mark.parametrize("reference", ["persistence", "climatology", "uninitialized"])
def test_HindcastEnsemble_verify_reference(
    hindcast_hist_obs_1d, seasonality, reference
):
    with set_options(seasonality=seasonality):
        hindcast_hist_obs_1d.verify(
            metric="mse",
            comparison="e2o",
            dim="init",
            alignment="same_verifs",
            reference=reference,
        )


@pytest.mark.parametrize("comparison", ["m2m", "m2e", "m2c", "e2c"])
def test_PerfectModelEnsemble_verify_persistence_from_first_lead(
    perfectModelEnsemble_initialized_control, comparison
):
    """Test compute_persistence_from_first_lead vs compute_persistence."""
    kw = dict(
        metric="mse",
        comparison=comparison,
        dim="init" if comparison == "e2c" else ["member", "init"],
        reference=["persistence", "climatology"],
    )
    with set_options(PerfectModel_persistence_from_initialized_lead_0=True):
        new_persistence = perfectModelEnsemble_initialized_control.verify(**kw)
    with set_options(PerfectModel_persistence_from_initialized_lead_0=False):
        old_persistence = perfectModelEnsemble_initialized_control.verify(**kw)
    assert not new_persistence.sel(skill="persistence").equals(
        old_persistence.sel(skill="persistence")
    )
    assert "forecast_member" not in new_persistence.dims
    assert "forecast_member" not in old_persistence.dims


@pytest.mark.parametrize("call", ["verify", "bootstrap"])
def test_PerfectModelEnsemble_persistence_from_first_lead_warning_lead_non_zero(
    perfectModelEnsemble_initialized_control, call
):
    """Test that compute_persistence_from_first_lead warns if first lead not zero."""
    kw = dict(
        metric="mse", comparison="m2e", dim=["member", "init"], reference="persistence"
    )
    if call == "bootstrap":
        kw = dict(kw, iterations=2)
    with set_options(PerfectModel_persistence_from_initialized_lead_0=True):
        with pytest.warns(UserWarning, match="Calculate persistence from lead=1"):
            # perfectModelEnsemble_initialized_control starts with lead 1
            getattr(perfectModelEnsemble_initialized_control, call)(**kw)

        # with pytest.does_not_warn(FutureWarning):
        with xr.set_options(keep_attrs=True):
            perfectModelEnsemble_initialized_control._datasets["initialized"][
                "lead"
            ] = (
                perfectModelEnsemble_initialized_control._datasets["initialized"][
                    "lead"
                ]
                - 1
            )
        getattr(perfectModelEnsemble_initialized_control, call)(**kw)


def _toy_hindcast(nmem=10, seed=1):
    rng = np.random.default_rng(seed)
    years = np.arange(1960, 2021)
    signal = np.cumsum(rng.normal(0, 0.3, years.size))
    obs = xr.DataArray(
        signal + rng.normal(0, 1, years.size),
        dims="time",
        coords={"time": years},
        name="x",
    )
    unin = xr.DataArray(
        signal[None] + rng.normal(0, 1, (nmem, years.size)),
        dims=["member", "time"],
        coords={"member": range(nmem), "time": years},
        name="x",
    )
    inits, leads = years[:-2], [1, 2]
    init = xr.DataArray(
        np.stack(
            [
                signal[np.searchsorted(years, inits + lead)][:, None]
                + rng.normal(0, 1, (inits.size, nmem))
                for lead in leads
            ],
            1,
        ),
        dims=["init", "lead", "member"],
        coords={"init": inits, "lead": leads, "member": range(nmem)},
        name="x",
    )
    init["lead"].attrs["units"] = "years"
    he = HindcastEnsemble(init).add_observations(obs).add_uninitialized(unin)
    return he, obs, unin, years, inits, leads


def test_e2o_uninitialized_reference_uses_ensemble_mean():
    he, obs, unin, years, inits, leads = _toy_hindcast()
    skill = he.verify(
        metric="acc",
        comparison="e2o",
        dim="init",
        alignment="same_verifs",
        reference="uninitialized",
    )
    verif_years = years[
        (years >= inits.min() + max(leads)) & (years <= inits.max() + min(leads))
    ]
    expected = float(
        xr.corr(unin.mean("member").sel(time=verif_years), obs.sel(time=verif_years))
    )
    np.testing.assert_allclose(
        skill.x.sel(skill="uninitialized").values, expected, rtol=1e-6
    )


def _lead_past_observations():
    """Two yearly leads; lead 5 falls past the end of the observations."""
    init = xr.date_range("2000", periods=2, freq="YS", use_cftime=True)
    initialized = xr.DataArray(
        np.arange(8, dtype=float).reshape(2, 2, 2),
        dims=["init", "lead", "member"],
        coords={"init": init, "lead": [1, 5], "member": [0, 1]},
        name="var",
    )
    initialized.lead.attrs["units"] = "years"
    observations = xr.DataArray(
        np.arange(2, dtype=float),
        dims="time",
        coords={"time": xr.date_range("2001", periods=2, freq="YS", use_cftime=True)},
        name="var",
    )
    return HindcastEnsemble(initialized.to_dataset()).add_observations(
        observations.to_dataset()
    )


@pytest.mark.parametrize("chunk", [None, {"member": 1}])
@pytest.mark.parametrize("reference", [None, "persistence"])
def test_verify_nan_for_lead_without_verifying_inits(chunk, reference):
    """A lead with no ``init + lead`` in the observations scores NaN, not an error."""
    he = _lead_past_observations()
    if chunk is not None:
        he = he.chunk(chunk)

    def _values(skill):
        # no reference squeezes the length-1 skill dimension to a coordinate
        values = skill["var"]
        if reference is not None:
            values = values.sel(skill=reference)
        return values

    maximize = _values(
        he.verify(
            metric="mae",
            comparison="e2o",
            dim="init",
            alignment="maximize",
            reference=reference,
        ).compute()
    )
    assert np.isfinite(maximize.sel(lead=1).item())
    assert np.isnan(maximize.sel(lead=5).item())

    # same_inits keeps only inits that verify at every lead, so both leads are empty
    same_inits = _values(
        he.verify(
            metric="mae",
            comparison="e2o",
            dim="init",
            alignment="same_inits",
            reference=reference,
        ).compute()
    )
    assert bool(same_inits.isnull().all())


def test_verify_nan_for_empty_lead_with_climatology_reference():
    """The climatology reference also scores NaN on a lead with no verifying init."""
    he = _lead_past_observations()
    skill = he.verify(
        metric="mae",
        comparison="e2o",
        dim="init",
        alignment="maximize",
        reference="climatology",
    )
    assert np.isfinite(skill["var"].sel(skill="climatology", lead=1).item())
    assert np.isnan(skill["var"].sel(skill="climatology", lead=5).item())
