"""Property-based tests with hypothesis."""

from typing import Any

import numpy as np
import pytest
import xarray as xr

import climpred
from climpred import HindcastEnsemble, PerfectModelEnsemble
from climpred.alignment import return_inits_and_verif_dates
from climpred.exceptions import CoordinateError
from climpred.utils import (
    add_time_from_init_lead,
    convert_init_lead_to_valid_time_lead,
    convert_valid_time_lead_to_init_lead,
)

hypothesis = pytest.importorskip("hypothesis")
pytest.importorskip("hypothesis.stateful")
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
FREQ_UNITS = [
    ("YS", "years"),
    ("YS-JUL", "years"),
    ("MS", "months"),
    ("ME", "months"),
    ("MS", "seasons"),
    ("QS-NOV", "seasons"),
    ("7D", "weeks"),
    ("D", "days"),
    ("h", "hours"),
]
ALIGNMENTS = st.sampled_from(["maximize", "same_inits", "same_verifs"])
REFERENCES = st.sampled_from([None, "persistence", "climatology"])


@st.composite
def hindcasts(draw, max_inits=12, max_leads=4, min_leads=1, min_inits=1):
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
        draw(
            st.sets(
                st.integers(0, max_inits - 1), min_size=min_inits, max_size=max_inits
            )
        )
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


@st.composite
def perfect_models(draw, max_inits=6, max_members=4, min_leads=1):
    """Draw a ``PerfectModelEnsemble`` with irregular inits and a control run."""
    calendar = draw(st.sampled_from(CALENDARS))
    freq, units = draw(st.sampled_from(FREQ_UNITS))
    start = f"{draw(st.integers(3000, 3050))}-01-01"
    leads = sorted(draw(st.sets(st.integers(1, 4), min_size=min_leads, max_size=3)))
    n_members = draw(st.integers(2, max_members))
    grid = xr.date_range(
        start,
        periods=max_inits + 3 * 4 + 1,
        freq=freq,
        calendar=calendar,
        use_cftime=True,
    )
    init_idx = sorted(
        draw(st.sets(st.integers(0, max_inits - 1), min_size=1, max_size=max_inits))
    )
    rng = np.random.default_rng(draw(st.integers(0, 2**16)))
    initialized = xr.DataArray(
        rng.normal(size=(len(init_idx), len(leads), n_members)),
        dims=["init", "lead", "member"],
        coords={"init": grid[init_idx], "lead": leads, "member": range(n_members)},
        name="var",
    )
    initialized.lead.attrs["units"] = units
    control = xr.DataArray(
        rng.normal(size=grid.size), dims="time", coords={"time": grid}, name="var"
    )
    return PerfectModelEnsemble(initialized.to_dataset()).add_control(
        control.to_dataset()
    )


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


def _inits_on_period_start(initialized):
    """Whether inits fall on Jan 1st (yearly leads) or the 1st (monthly leads)."""
    init = initialized.init.dt
    units = initialized.lead.attrs["units"]
    if units == "years":
        return bool(((init.month == 1) & (init.day == 1)).all())
    if units in ["months", "seasons"]:
        return bool((init.day == 1).all())
    return True


@settings(deadline=None, max_examples=200)
@given(he=hindcasts(), alignment=ALIGNMENTS)
def test_alignment_matches_bruteforce(he, alignment):
    """Each alignment returns exactly the (init, verif) pairs its definition implies."""
    if alignment == "same_inits":  # wrong dates for other inits, see GH#994
        assume(_inits_on_period_start(he.get_initialized()))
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


@settings(deadline=None, max_examples=20)
@given(he=hindcasts(max_inits=130, min_inits=100), alignment=ALIGNMENTS)
def test_alignment_matches_bruteforce_many_inits(he, alignment):
    """Same as above for 100 or more inits, where ``_isin`` takes a faster path."""
    test_alignment_matches_bruteforce.hypothesis.inner_test(he, alignment)


def _every_lead_verifies(he, alignment, reference, min_inits=1):
    """Whether every lead has ``min_inits`` inits to verify, also for persistence."""
    inits, _ = _expected_alignment(he, alignment)
    if reference == "persistence":  # persistence only uses inits with obs
        obs = he.get_observations().time
        persistence = he.sel(init=he.get_initialized().init.isin(obs))
        inits_with_obs, _ = _expected_alignment(persistence, alignment)
        inits = {lead: inits[lead] & inits_with_obs[lead] for lead in inits}
    return all(len(i) >= min_inits for i in inits.values())


def _assume_verifiable(he, alignment, reference=None, per_init=False):
    """Skip inputs ``verify`` is specified to reject, and the unfixed squeeze.

    ``same_verifs`` with no shared verification window raises ``CoordinateError``.
    Persistence only uses inits that are themselves in the observations.
    ``verify(dim=[])`` still squeezes a single remaining init (GH#989); rebuilding
    a NaN ``valid_time`` then fails.
    """
    if reference == "persistence":
        obs = he.get_observations().time
        he = he.sel(init=he.get_initialized().init.isin(obs))
    inits, verifs = _expected_alignment(he, alignment)
    if alignment == "same_verifs":
        assume(any(verifs.values()))
    if per_init and any(len(v) == 0 for v in inits.values()):
        assume(len(set().union(*inits.values())) != 1)


@settings(deadline=None, max_examples=50)
@given(
    he=hindcasts(),
    alignment=ALIGNMENTS,
    reference=REFERENCES,
    metric=st.sampled_from(["mae", "me", "rmse"]),
)
def test_verify_invariant_to_layout(he, alignment, reference, metric):
    """verify() does not depend on dim order, extra space dims or dask chunks."""
    _assume_verifiable(
        he,
        alignment,
        reference=reference,
        per_init=metric == "me" and reference is None,
    )
    if alignment == "same_inits":  # wrong dates for other inits, see GH#994
        assume(_inits_on_period_start(he.get_initialized()))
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
    metric, comparison, dim = setup
    _assume_verifiable(he, alignment, reference=reference, per_init=dim == [])
    if alignment == "same_inits":  # wrong dates for other inits, see GH#994
        assume(_inits_on_period_start(he.get_initialized()))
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


@settings(deadline=None, max_examples=50)
@given(he=hindcasts(), alignment=ALIGNMENTS)
def test_verify_per_init_labels(he, alignment):
    """``verify(dim=[])`` labels its results with inits of the hindcast."""
    _assume_verifiable(he, alignment, per_init=True)
    assume(_inits_on_period_start(he.get_initialized()))  # wrong labels, GH#994
    skill = he.verify(metric="mae", comparison="e2o", dim=[], alignment=alignment)
    assert set(np.atleast_1d(skill.init.values)) <= set(
        he.get_initialized().init.values
    )


PM_COMPARISONS = {
    "m2e": ["init", "member"],
    "m2m": ["init", "member"],
    "m2c": ["init", "member"],
    "e2c": ["init"],
}


@settings(deadline=None, max_examples=50)
@given(
    pm=perfect_models(),
    comparison=st.sampled_from(list(PM_COMPARISONS)),
    reference=REFERENCES,
    metric=st.sampled_from(["mae", "me", "rmse"]),
)
def test_perfect_model_invariant_to_layout(pm, comparison, reference, metric):
    """PerfectModelEnsemble.verify() ignores dim order, extra space dims and chunks."""
    if reference == "persistence":  # crashes for other inits, see GH#994
        assume(_inits_on_period_start(pm.get_initialized()))
    kwargs: dict[str, Any] = dict(
        metric=metric,
        comparison=comparison,
        dim=PM_COMPARISONS[comparison],
        reference=reference,
    )
    initialized, control = pm.get_initialized(), pm.get_control()
    expected = pm.verify(**kwargs)

    transposed = PerfectModelEnsemble(initialized.transpose("member", "lead", "init"))
    xr.testing.assert_allclose(
        transposed.add_control(control).verify(**kwargs), expected
    )

    spatial = PerfectModelEnsemble(initialized.expand_dims(x=2)).add_control(
        control.expand_dims(x=2)
    )
    xr.testing.assert_allclose(spatial.verify(**kwargs).isel(x=0, drop=True), expected)
    if reference != "climatology":  # climatology fails on dask, see GH#989
        chunked = spatial.chunk({"x": 1}).verify(**kwargs).compute()
        xr.testing.assert_allclose(chunked.isel(x=0, drop=True), expected)


@settings(deadline=None, max_examples=50)
@given(pm=perfect_models())
def test_perfect_model_comparison_identities(pm):
    """Mean error identities that follow from how the comparisons pair members.

    ``m2e`` and ``m2m`` compare every member with the others, so the errors cancel.
    The mean of member minus control is the ensemble mean minus control.
    """
    kwargs = dict(metric="me", dim=["init", "member"])
    for comparison in ["m2e", "m2m"]:
        me = pm.verify(comparison=comparison, **kwargs)
        xr.testing.assert_allclose(me, xr.zeros_like(me), atol=1e-12)
    xr.testing.assert_allclose(
        pm.verify(comparison="m2c", **kwargs),
        pm.verify(metric="me", comparison="e2c", dim=["init"]),
    )


@settings(deadline=None, max_examples=30)
@given(
    data=st.data(),
    kind=st.sampled_from(["hindcast", "perfect"]),
    iterations=st.integers(2, 4),  # iterations=1 crashes, see GH#989
    resample_func=st.sampled_from(["resample_iterations", "resample_iterations_idx"]),
    reference=st.sampled_from([None, "persistence"]),
)
def test_bootstrap(data, kind, iterations, resample_func, reference):
    """bootstrap() reproduces verify(), orders its CI, bounds p and is seedable."""
    if kind == "hindcast":
        # a single lead gets squeezed away, see GH#989
        ensemble = data.draw(hindcasts(min_leads=2), label="hindcast")
        kwargs = dict(comparison="e2o", dim="init", alignment="maximize")
    else:
        ensemble = data.draw(perfect_models(min_leads=2), label="perfect model")
        if reference == "persistence":  # crashes for other inits, see GH#994
            assume(_inits_on_period_start(ensemble.get_initialized()))
        kwargs = dict(comparison="m2e", dim=["init", "member"])
    kwargs.update(metric="rmse", reference=reference)

    def bootstrap():
        np.random.seed(0)
        with climpred.set_options(resample_iterations_func=resample_func):
            return ensemble.bootstrap(
                iterations=iterations, resample_dim="member", **kwargs
            )

    result = bootstrap()
    xr.testing.assert_identical(bootstrap(), result)

    skill = result.sel(results="verify skill", drop=True)
    expected = ensemble.verify(**kwargs)
    xr.testing.assert_allclose(
        skill.drop_vars("skill", errors="ignore"),
        expected.drop_vars("skill", errors="ignore"),
    )
    low, high = result.sel(results="low_ci"), result.sel(results="high_ci")
    # a lead with no verifying inits is NaN, and NaN <= NaN is False
    ordered = (low <= high) | (low.isnull() & high.isnull())
    assert bool(ordered.to_array().all())
    if "p" in result.results:
        # p compares each reference with the initialized forecast
        p = result.sel(results="p", skill=[reference]).to_array()
        assert bool((p.isnull() | ((p >= 0) & (p <= 1))).all())


class HindcastEnsembleMachine(hypothesis.stateful.RuleBasedStateMachine):
    """Chain selections, arithmetic and bias removal on a ``HindcastEnsemble``."""

    @hypothesis.stateful.initialize(he=hindcasts())
    def setup(self, he):
        self.he = he
        # remove_bias estimates the bias per init month from the inits that verify.
        # Forecasts of a month without any become NaN. With "maximize" every
        # forecast verify() uses was itself part of the estimate.
        self.complete = True

    def _verifies(self, alignment="maximize"):
        return _every_lead_verifies(self.he, alignment, None)

    @hypothesis.stateful.rule(data=st.data())
    def select_leads(self, data):
        leads = list(self.he.get_initialized().lead.values)
        keep = data.draw(st.lists(st.sampled_from(leads), min_size=1, unique=True))
        self.he = self.he.sel(lead=sorted(keep))

    @hypothesis.stateful.rule(data=st.data())
    def select_inits(self, data):
        n = self.he.get_initialized().init.size
        keep = data.draw(st.lists(st.integers(0, n - 1), min_size=1, unique=True))
        self.he = self.he.isel(init=sorted(keep))

    @hypothesis.stateful.rule(c=st.floats(-10, 10))
    def add_constant(self, c):
        """Shifting forecast and observations alike leaves the error unchanged."""
        kwargs = dict(metric="mae", comparison="e2o", dim="init", alignment="maximize")
        before = self.he.verify(**kwargs) if self._verifies() else None
        self.he = self.he + c
        if before is not None:
            xr.testing.assert_allclose(self.he.verify(**kwargs), before)

    @hypothesis.stateful.rule(alignment=ALIGNMENTS)
    def remove_bias(self, alignment):
        """After additive mean bias removal, the mean error is zero."""
        inits, _ = _expected_alignment(self.he, alignment)
        verifying = set().union(*inits.values())
        # one verifying init is squeezed away (GH#989 point 3); none leaves an
        # empty init that bias removal cannot group
        assume(len(verifying) > 1)
        # all forecasts become NaN for other inits, see GH#994
        assume(_inits_on_period_start(self.he.get_initialized()))
        self.he = self.he.remove_bias(
            alignment=alignment, how="additive_mean", train_test_split="unfair"
        )
        me = self.he.verify(
            metric="me", comparison="e2o", dim="init", alignment=alignment
        )
        if self.complete:  # NaN from an earlier step makes the mean error NaN
            # a lead with no verifying inits is NaN rather than zero
            if "lead" in me.dims:
                mask = xr.DataArray(
                    [len(inits[lead]) > 0 for lead in me.lead.values],
                    coords={"lead": me.lead},
                    dims="lead",
                )
                me = me.where(mask, 0)
            xr.testing.assert_allclose(me, xr.zeros_like(me), atol=1e-10)
        self.complete &= alignment == "maximize"

    @hypothesis.stateful.invariant()
    def valid_time_is_init_plus_lead(self):
        initialized = self.he.get_initialized()
        expected = add_time_from_init_lead(initialized.drop_vars("valid_time"))
        xr.testing.assert_equal(initialized.valid_time, expected.valid_time)

    @hypothesis.stateful.invariant()
    def verify_runs(self):
        if self._verifies():
            skill = self.he.verify(
                metric="mae", comparison="e2o", dim="init", alignment="maximize"
            )
            assert bool(skill.notnull().to_array().all()) or not self.complete


HindcastEnsembleMachine.TestCase.settings = settings(
    deadline=None, max_examples=20, stateful_step_count=8
)
TestHindcastEnsembleMachine = HindcastEnsembleMachine.TestCase
