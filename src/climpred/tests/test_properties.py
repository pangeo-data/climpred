"""Property-based tests with hypothesis."""

import numpy as np
import pytest
import xarray as xr

from climpred import HindcastEnsemble
from climpred.alignment import return_inits_and_verif_dates
from climpred.exceptions import CoordinateError
from climpred.utils import (
    add_time_from_init_lead,
    convert_init_lead_to_valid_time_lead,
    convert_valid_time_lead_to_init_lead,
)

hypothesis = pytest.importorskip("hypothesis")
st = pytest.importorskip("hypothesis.strategies")
given, settings, assume = hypothesis.given, hypothesis.settings, hypothesis.assume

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
ALIGNMENTS = st.sampled_from(["maximize", "same_inits", "same_verifs"])
REFERENCES = st.sampled_from([None, "persistence", "climatology"])


@st.composite
def hindcasts(draw, max_inits=12, max_leads=4, min_leads=1):
    """Draw a ``HindcastEnsemble`` with irregular inits and gappy observations."""
    calendar = draw(st.sampled_from(CALENDARS))
    freq, units = draw(st.sampled_from(FREQ_UNITS))
    start = f"{draw(st.integers(1950, 2000))}-01-01"
    leads = sorted(
        draw(st.sets(st.integers(0, max_leads), min_size=min_leads, max_size=3))
    )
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
        np.random.default_rng(1).normal(size=len(obs_idx)),
        dims="time",
        coords={"time": grid[obs_idx]},
        name="var",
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
    xr.testing.assert_allclose(roundtrip, skill)


def test_valid_time_conversion_keeps_variables_without_init():
    """A Dataset variable without ``init`` passes through the conversion."""
    initialized = add_time_from_init_lead(
        xr.Dataset(
            {
                "skill": (("init", "lead", "x"), np.zeros((3, 2, 2))),
                "mask": ("x", [1, 0]),
            },
            coords={
                "init": xr.date_range("2000", periods=3, freq="YS", use_cftime=True),
                "lead": ("lead", [1, 2], {"units": "years"}),
            },
        )
    )
    converted = convert_init_lead_to_valid_time_lead(initialized)
    assert converted["skill"].dims == ("valid_time", "lead", "x")
    assert converted["mask"].dims[0] == "x"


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
@given(he=hindcasts(), alignment=ALIGNMENTS)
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


def _every_lead_verifies(he, alignment, reference):
    """Whether every lead has an init to verify, also for persistence."""
    inits, _ = _expected_alignment(he, alignment)
    if reference == "persistence":  # persistence only uses inits with obs
        obs = he.get_observations().time
        persistence = he.sel(init=he.get_initialized().init.isin(obs))
        inits_with_obs, _ = _expected_alignment(persistence, alignment)
        inits = {lead: inits[lead] & inits_with_obs[lead] for lead in inits}
    return all(inits.values())


@settings(deadline=None, max_examples=50)
@given(
    he=hindcasts(),
    alignment=ALIGNMENTS,
    reference=REFERENCES,
    metric=st.sampled_from(["mae", "me", "rmse"]),
)
def test_verify_invariant_to_layout(he, alignment, reference, metric):
    """verify() does not depend on dim order, extra space dims or dask chunks."""
    # a lead without inits to verify crashes verify(), see GH#989
    assume(_every_lead_verifies(he, alignment, reference))
    kwargs = dict(
        metric=metric,
        comparison="e2o",
        dim="init",
        alignment=alignment,
        reference=reference,
    )
    initialized, obs = he.get_initialized(), he.get_observations()
    expected = he.verify(**kwargs)

    transposed = HindcastEnsemble(initialized.transpose("member", "lead", "init"))
    xr.testing.assert_allclose(
        transposed.add_observations(obs).verify(**kwargs), expected
    )

    spatial = HindcastEnsemble(initialized.expand_dims(x=2)).add_observations(
        obs.expand_dims(x=2)
    )
    xr.testing.assert_allclose(spatial.verify(**kwargs).isel(x=0, drop=True), expected)
    if reference != "climatology":  # climatology fails on dask, see GH#989
        chunked = spatial.chunk({"x": 1}).verify(**kwargs).compute()
        xr.testing.assert_allclose(chunked.isel(x=0, drop=True), expected)

    if metric == "me" and reference is None:  # linear: per-init mean == aggregate
        per_init = he.verify(**{**kwargs, "dim": []})
        if "init" not in per_init.dims:  # a single init gets squeezed, see GH#989
            per_init = per_init.expand_dims("init")
        per_init = per_init.mean("init")
        extra_coords = set(per_init.coords) - set(expected.coords)
        xr.testing.assert_allclose(per_init.drop_vars(extra_coords), expected)


@settings(deadline=None, max_examples=50)
@given(he=hindcasts(min_leads=2), reference=REFERENCES)
def test_reference_skill_per_lead(he, reference):
    """With ``maximize``, skill at a lead does not depend on the other leads.

    Persistence equals its definition: ``obs(init)`` forecasts ``obs(init + lead)``.
    """
    # a lead without inits to verify crashes verify(), see GH#989
    assume(_every_lead_verifies(he, "maximize", reference))
    kwargs = dict(metric="me", comparison="e2o", dim="init", alignment="maximize")
    skill = he.verify(reference=reference, **kwargs)
    for lead in skill.lead.values:
        xr.testing.assert_allclose(
            he.sel(lead=[lead]).verify(reference=reference, **kwargs),
            skill.sel(lead=lead),
        )
    if reference != "persistence":
        return

    obs = he.get_observations()["var"].to_series()
    valid = he.get_initialized().valid_time
    expected = [
        np.mean(
            [
                obs[init] - obs[time]
                for init, time in zip(valid.init.values, valid.sel(lead=lead).values)
                if init in obs and time in obs
            ]
        )
        for lead in valid.lead.values
    ]
    xr.testing.assert_allclose(
        skill["var"].sel(skill="persistence", drop=True),
        xr.DataArray(expected, dims="lead", coords={"lead": valid.lead}, name="var"),
    )


@st.composite
def chunks(draw, sizes):
    """Draw a chunk size, or -1 for a single chunk, for each dimension."""
    return {d: draw(st.sampled_from([-1, *range(1, n + 1)])) for d, n in sizes.items()}


@settings(deadline=None, max_examples=50)
@given(
    he=hindcasts(),
    data=st.data(),
    alignment=ALIGNMENTS,
    reference=st.sampled_from([None, "persistence"]),  # climatology: GH#989
    setup=st.sampled_from(
        [
            ("mae", "e2o", ["init"]),
            ("me", "e2o", []),
            ("pearson_r", "e2o", ["init"]),
            ("rmse", "m2o", ["init", "member"]),
            ("crps", "m2o", ["init", "member"]),
        ]
    ),
)
def test_verify_invariant_to_chunks(he, data, alignment, reference, setup):
    """Dask chunks do not change verify().

    Several chunks along a dimension the metric reduces over may instead raise the
    documented error, never a different result.
    """
    # a lead without inits to verify crashes verify(), see GH#989
    assume(_every_lead_verifies(he, alignment, reference))
    metric, comparison, dim = setup
    kwargs = dict(
        metric=metric,
        comparison=comparison,
        dim=dim,
        alignment=alignment,
        reference=reference,
    )
    scale = xr.DataArray([1.0, 2.0, 3.0], dims="x")
    initialized = he.get_initialized() * scale
    obs = he.get_observations() * scale
    expected = HindcastEnsemble(initialized).add_observations(obs).verify(**kwargs)

    init_chunks = data.draw(chunks(initialized.sizes), label="initialized chunks")
    obs_chunks = data.draw(chunks(obs.sizes), label="observations chunks")
    chunked = HindcastEnsemble(initialized.chunk(init_chunks)).add_observations(
        obs.chunk(obs_chunks)
    )
    core_dims_chunked = any(
        chunked.get_initialized().chunksizes[d][0] < initialized.sizes[d] for d in dim
    ) or (chunked.get_observations().chunksizes["time"][0] < obs.sizes["time"])
    if core_dims_chunked:
        try:
            actual = chunked.verify(**kwargs).compute()
        except ValueError as e:
            assert "consists of multiple chunks" in str(e)
            hypothesis.event("core dims chunked: documented error")
            return
        hypothesis.event("core dims chunked: same result")
    else:
        hypothesis.event("core dims in one chunk")
        actual = chunked.verify(**kwargs).compute()
    xr.testing.assert_allclose(actual, expected)
