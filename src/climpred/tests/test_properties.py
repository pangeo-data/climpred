"""Property-based tests with hypothesis."""

import numpy as np
import pytest
import xarray as xr

from climpred import HindcastEnsemble
from climpred.alignment import return_inits_and_verif_dates
from climpred.exceptions import CoordinateError
from climpred.utils import (
    convert_init_lead_to_valid_time_lead,
    convert_valid_time_lead_to_init_lead,
)

hypothesis = pytest.importorskip("hypothesis")
st = pytest.importorskip("hypothesis.strategies")
given, settings = hypothesis.given, hypothesis.settings

CALENDARS = [
    "standard",
    "noleap",
    "all_leap",
    "360_day",
    "julian",
    "proleptic_gregorian",
]
# (init frequency, lead units)
FREQ_UNITS = [("YS", "years"), ("MS", "months"), ("MS", "seasons"), ("D", "days")]


@st.composite
def hindcasts(draw, max_inits=12, max_leads=4):
    """Draw a ``HindcastEnsemble`` with irregular inits and gappy observations."""
    calendar = draw(st.sampled_from(CALENDARS))
    freq, units = draw(st.sampled_from(FREQ_UNITS))
    start = f"{draw(st.integers(1950, 2000))}-01-01"
    leads = sorted(draw(st.sets(st.integers(0, max_leads), min_size=1, max_size=3)))
    grid = xr.date_range(
        start,
        periods=max_inits + 3 * max_leads + 1,
        freq=freq,
        calendar=calendar,
        use_cftime=True,
    )
    init_idx = sorted(
        draw(st.sets(st.integers(0, max_inits - 1), min_size=1, max_size=max_inits))
    )
    obs_idx = sorted(
        draw(st.sets(st.integers(0, grid.size - 1), min_size=1, max_size=grid.size))
    )
    init = grid[init_idx]
    initialized = xr.DataArray(
        np.random.default_rng(0).normal(size=(init.size, len(leads), 2)),
        dims=["init", "lead", "member"],
        coords={"init": init, "lead": leads, "member": [0, 1]},
        name="var",
    )
    initialized.lead.attrs["units"] = units
    obs = xr.DataArray(
        np.zeros(len(obs_idx)), dims="time", coords={"time": grid[obs_idx]}, name="var"
    )
    return HindcastEnsemble(initialized.to_dataset()).add_observations(obs.to_dataset())


@settings(deadline=None, max_examples=50)
@given(he=hindcasts(), data=st.data())
def test_init_lead_valid_time_roundtrip(he, data):
    """init(init, lead) -> valid_time(valid_time, lead) -> init(init, lead) is lossless."""
    skill = he.get_initialized()["var"].isel(member=0, drop=True)
    # random NaN mask, but keep at least one value per init (all-NaN inits are dropped)
    mask = np.array(
        data.draw(st.lists(st.booleans(), min_size=skill.size, max_size=skill.size))
    ).reshape(skill.shape)
    mask[:, 0] |= ~mask.any(axis=1)
    skill = skill.where(xr.DataArray(mask, dims=["init", "lead"]))
    roundtrip = convert_valid_time_lead_to_init_lead(
        convert_init_lead_to_valid_time_lead(skill)
    )
    xr.testing.assert_allclose(
        roundtrip.transpose("init", "lead"), skill.transpose("init", "lead")
    )


def _expected_alignment(he, alignment):
    """Brute-force reference: plain python sets over valid_time = init + lead."""
    valid = he.get_initialized().valid_time
    obs = set(he.get_observations().time.values)
    vt = {
        lead: dict(zip(valid.init.values, valid.sel(lead=lead).values))
        for lead in valid.lead.values
    }
    if alignment == "maximize":
        inits = {lead: {i for i, v in d.items() if v in obs} for lead, d in vt.items()}
    elif alignment == "same_inits":
        common = set.intersection(
            *({i for i, v in d.items() if v in obs} for d in vt.values())
        )
        inits = {lead: common for lead in vt}
    elif alignment == "same_verifs":
        verifs = obs.intersection(*(set(d.values()) for d in vt.values()))
        inits = {
            lead: {i for i, v in d.items() if v in verifs} for lead, d in vt.items()
        }
    verif_dates = {lead: {vt[lead][i] for i in inits[lead]} for lead in vt}
    return inits, verif_dates


@settings(deadline=None, max_examples=200)
@given(
    he=hindcasts(), alignment=st.sampled_from(["maximize", "same_inits", "same_verifs"])
)
def test_alignment_matches_bruteforce(he, alignment):
    """Each alignment returns exactly the (init, verif) pairs its definition implies."""
    expected_inits, expected_verifs = _expected_alignment(he, alignment)
    forecast = he.get_initialized().rename({"init": "time"})
    observations = he.get_observations()
    if not any(expected_verifs.values()) and alignment == "same_verifs":
        with pytest.raises(CoordinateError):
            return_inits_and_verif_dates(forecast, observations, alignment)
        return
    inits, verif_dates = return_inits_and_verif_dates(forecast, observations, alignment)
    for lead in forecast.lead.values:
        assert set(inits[lead].values) == expected_inits[lead], lead
        assert set(verif_dates[lead]) == expected_verifs[lead], lead
        # init and verif dates are paired: init + lead == verif
        assert len(inits[lead]) == len(verif_dates[lead]), lead
