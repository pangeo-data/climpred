==========
What's New
==========

.. ipython:: python
    :suppress:

    import climpred
    from climpred import HindcastEnsemble
    import matplotlib as mpl

    mpl.rcdefaults()
    mpl.use("Agg")
    # cut border when saving (for maps)
    mpl.rcParams["savefig.bbox"] = "tight"


climpred v2.7.0 (unreleased)
============================

Breaking changes
----------------
- Dropped support for Python 3.10. Minimum supported Python is now 3.11, and CI tests Python 3.11 through 3.14, following `xarray <https://docs.xarray.dev>`_ and `xskillscore <https://github.com/xarray-contrib/xskillscore/pull/469>`_ (:pr:`932`). Pull requests run Python 3.11 and 3.14; coverage is measured on 3.14; doctests, notebooks, docs and benchmarks run on 3.11; the upstream-dev job runs on 3.14. `Aaron Spring`_
- :py:meth:`.HindcastEnsemble.verify` and :py:meth:`.HindcastEnsemble.bootstrap` with ``comparison="e2o"`` and ``reference="uninitialized"`` now score the uninitialized ensemble mean, consistent with the initialized ensemble mean, instead of averaging single-member skill. Uninitialized skill and ``bootstrap`` p-values change. (:issue:`969`, :pr:`970`) `klemmeri`_
- Removed the relative entropy module ``climpred.relative_entropy`` (``compute_relative_entropy``, ``bootstrap_relative_entropy``), ``climpred.graphics.plot_relative_entropy`` and the ``relative-entropy`` optional dependency group (``eofs``). (:issue:`975`) `Aaron Spring`_

Bug Fixes
---------
- :py:meth:`.HindcastEnsemble.remove_seasonality` no longer returns the data unchanged with a ``ValueError`` warning. (:issue:`941`, :pr:`1012`) `Anish Pentyala`_

New Features
------------
- Documentation is now machine-readable for AI agents and LLM tools. The `sphinx-llm <https://github.com/NVIDIA/sphinx-llm>`_ extension auto-generates ``llms.txt``, ``llms-full.txt`` and a markdown version of every page (`llms.txt standard <https://llmstxt.org>`_) during the docs build, published at e.g. https://climpred.readthedocs.io/en/latest/llms.txt. Documentation breadcrumbs were added to ``climpred/__init__.py`` pointing humans and agents to the docs, ``llms.txt``, ``AGENTS.md`` and the agent skill. `Aaron Spring`_
- Added new `.agents/skills/climpred-forecast-verification/` skill for AI coding agents (e.g., Claude Code, OpenCode). Includes SKILL.md with core concepts, classes, methods, and workflows, plus reference documentation for metrics, comparisons, bias removal, and data setup. (:pr:`910`) `Aaron Spring`_
- :py:meth:`.PredictionEnsemble.smooth` gained a new ``drop`` keyword. When ``True`` and a temporal ``lead`` smoothing is applied, the resulting overlapping rolling windows are subsampled to non-overlapping windows (e.g. ``smooth({"lead": 3}, drop=True)`` yields leads ``"1-3", "4-6", "7-9"`` instead of ``"1-3", "2-4", ..., "8-10"``). ``lead_center`` now also carries ``long_name`` and ``units`` attributes after smoothing and verification. `Aaron Spring`_

Internals/Minor Fixes
---------------------
- Monthly, seasonal and yearly leads work with xarray main, which removed the deprecated ``"M"`` frequency alias. ``climpred.utils.my_shift`` now shifts month-end initializations with ``"ME"``, ``"3ME"`` and ``"12ME"``. ``test_warn_if_chunked_along_init_member_time`` uses ``mse``, because xskillscore main reduces unweighted ``rmse`` across dask chunks, and the warning for data chunked along ``init``, ``member`` or ``time`` now says that most metrics fail, no longer all. (:issue:`1003`) `Aaron Spring`_
- :py:func:`.tutorial.load_dataset` downloads with `pooch <https://www.fatiando.org/pooch>`_, which retries failed downloads (e.g. HTTP 503 from GitHub) five times and checks the ``md5`` hash. ``proxy_dict`` is passed to the download instead of installing a global ``urllib`` opener. ``climpred.tutorial._cache_all`` now raises when a download keeps failing, so CI no longer saves an incomplete data cache, and the doctest, notebook and upstream-dev jobs restore and fill the tutorial data cache before running. `Aaron Spring`_
- The ``require-linked-issue.yml`` comment links the contribution guide and asks to open pull requests as draft first, until all checks pass locally. First-time contributors who link an issue get a short welcome comment with the same request. (:issue:`1008`) `Aaron Spring`_
- ``ty check`` passes with cftime 1.6.7, whose stricter type stubs reject a pandas ``Index`` in ``cftime.date2num``. ``plot_alignment`` now passes a numpy array; results are unchanged. `Aaron Spring`_
- ``reference="climatology"`` works again with ``set_options(seasonality="season")`` for monthly and daily initializations. The season climatology is now sorted before selecting the nearest season, which raised ``ValueError: index must be monotonic increasing or decreasing``. (:issue:`995`) `alibb007`_
- Hourly, minutely and secondly leads no longer raise a ``FutureWarning`` for every lead in :py:meth:`.HindcastEnsemble.verify`. ``climpred.utils.get_lead_cftime_shift_args`` now uses the pandas frequency aliases ``"h"``, ``"min"`` and ``"s"`` in place of the deprecated ``"H"``, ``"T"`` and ``"S"``. (:issue:`978`, :pr:`1000`) `Aaron Spring`_
- ``ty`` checks ``invalid-assignment`` again; its 10 diagnostics are fixed without changing results. (:issue:`992`, :pr:`997`) `Aaron Spring`_
- ``ty`` checks all rules again: ``invalid-argument-type`` is on and its 26 diagnostics are fixed without changing results. (:issue:`992`, :pr:`998`) `Aaron Spring`_
- ``ty`` checks ``missing-argument`` and ``unknown-argument`` again; ``Comparison.function`` is annotated as ``Callable[..., ...]``. (:issue:`992`, :pr:`993`) `Aaron Spring`_
- ``ty`` (pinned to 1.2.0) now runs with climpred's dependencies installed in pre-commit and CI, and its 34 diagnostics are fixed. (:issue:`987`, :pr:`988`) `Aaron Spring`_
- :py:meth:`.HindcastEnsemble.bootstrap` and :py:meth:`.PerfectModelEnsemble.bootstrap` no longer raise ``AttributeError`` under NumPy 2 when the skill is boolean, e.g. from a user-defined :py:class:`~climpred.metrics.Metric`. The boolean skill is now cast to ``float64`` instead of the removed ``np.float_`` before computing confidence intervals. (:issue:`983`, :pr:`984`) `Aaron Spring`_
- ``set_options(seasonality="weekofyear")`` works again with ``xarray`` 2026.12, which removed ``.dt.weekofyear``. Bias removal and the ``climatology`` reference now group by ``.dt.isocalendar().week`` through the new ``climpred.utils.groupby_seasonality``. (:issue:`981`) `Aaron Spring`_
- :py:meth:`.PerfectModelEnsemble.generate_uninitialized` and ``bootstrap`` raise a clear ``ValueError`` when monthly leads meet a ``control`` that is not on the first of the month. (:issue:`858`, :pr:`973`) `Roman Claudiu`_
- Pull requests from contributors without write access must link an issue with a closing keyword (``Closes #123``) in the description. The new ``require-linked-issue.yml`` workflow labels pull requests without one ``needs-issue``, comments and closes them, and reopens them once the description links an issue. A maintainer reopening a pull request exempts it (``issue-check-override`` label) (:issue:`980`, :pr:`979`). `Aaron Spring`_
- Added an AI-assisted contributions PR checklist to the contribution guide, ``AGENTS.md``, the PR template and the Code of Conduct (`discussion #972 <https://github.com/pangeo-data/climpred/discussions/972>`_). `Aaron Spring`_
- Preserve singleton spatial dimensions and coordinates when computing the predictability horizon of a Dataset, matching the DataArray path. (:pr:`948`) `Anish Pentyala`_
- Fixed CI against ``xclim`` 1.0 and ``xarray`` 2026.9. ``xclim`` 1.0 removed ``xclim.sdba``, so :py:meth:`.HindcastEnsemble.remove_bias` with ``xclim`` methods now imports the standalone `xsdba <https://xsdba.readthedocs.io>`_ package and ``xclim`` is no longer a dependency of the ``bias-correction`` extra (``xsdba`` 0.7 cannot be imported alongside ``xclim`` 1.0). The ERSST observations test fixture is cast to ``float64``, because ``xarray`` 2026.9 keeps its ``float32`` anomalies in ``float32``, which changed doctest outputs. The ``unconditional_bias`` doctest after bias removal now checks the result is close to zero instead of printing rounding noise. `Aaron Spring`_
- Restore individual warning options after leaving ``set_options(climpred_warnings=False)``, including mixed previous states and exception exits (:issue:`936`, :pr:`938`). `Anish Pentyala`_
- Dropped support for Python 3.9 (EOL October 2025). Minimum supported Python is now 3.10. (:issue:`919`, :pr:`920`) `Aaron Spring`_
- :py:meth:`.HindcastEnsemble.smooth` and :py:meth:`.PerfectModelEnsemble.smooth` propagate the ``lead`` ``units`` attribute onto the ``lead_center`` coordinate that is added during verification of temporally smoothed ensembles. `Aaron Spring`_
- :py:meth:`.HindcastEnsemble.plot_alignment` now raises a clear error message when there is no overlap between hindcast ``valid_time`` and verification ``time``, instead of a cryptic ``ValueError`` about ``CFTimeIndex`` ambiguity. (:issue:`912`, :pr:`921`) `Aaron Spring`_
- Restored GitHub Actions CI, which had been disabled for repository inactivity. Both workflows are re-registered as ``ci.yml`` and ``upstream-dev.yml``, scheduled and manual runs no longer skip the test matrix, and the upstream test runs on Python 3.13. (:pr:`929`) `Aaron Spring`_
- Reduced GitHub Actions runner-minute usage. Pull requests now run a lean test matrix (Linux, Python 3.10 and 3.13); the full matrix across macOS, Windows and Python 3.10-3.13 runs on the weekly schedule, on manual dispatch and on pull requests labelled ``full-ci``. Coverage is measured and uploaded once instead of four times, tutorial datasets and ``pip`` wheels are cached between runs, and every job has a ``timeout-minutes`` cap. The ``maximum-test-conda`` job also dropped a hand-rolled ``cache-environment-key`` that interpolated two undefined variables; ``setup-micromamba`` already appends a hash of the environment file, the ``create-args``, the environment name and the OS to the cache key. (:pr:`931`) `Aaron Spring`_
- Fixed ``tool.pytest.ini_options.testpaths``, which still pointed at the pre-src-layout ``climpred/tests``. `pytest` found nothing there and silently rescanned the whole repository on every run. (:pr:`931`) `Aaron Spring`_
- Fixed the Read the Docs build with ``sphinx`` 9 (the docs environment now uses Python 3.11) and ``sphinx-llm`` 1.1. ``sphinx-llm`` warns on bibtex ``citation`` and ``abbreviation`` nodes it cannot write as markdown, which ``fail_on_warning`` turned into a failed build; these warnings are now suppressed and ``llms-full.txt``, no longer built by default, is re-enabled with ``llms_txt_full_build``. (:pr:`932`) `Aaron Spring`_
- Updated the :py:meth:`.HindcastEnsemble.remove_bias` doctest values for ``how="modified_quantile"`` to match current `bias_correction` output, fixing the ``Doctests`` CI job. (:pr:`930`) `Aaron Spring`_


climpred v2.6.0 (2026-02-19)
============================

New Features
------------
- The `climpred` code base has been updated to better support modern versions of `xarray` (>=2024.5.0), `pytest` (>=8.0.0), as well as Python 3.13. `Aaron Spring`_, `Trevor James Smith`_
- Required `xskillscore` version has been updated to `0.0.29`. This version maintains Python 3.9 support and addresses a few small regressions introduced in version `0.0.27`. Furthermore now numpy and pandas are unpinned. `Aaron Spring`_, `Trevor James Smith`_

Internals/Minor Fixes
---------------------
- Updated `pre-commit` and GitHub CI hooks to more modern versions. (:pr:`866`, :pr:`867`) `Trevor James Smith`_
- Updated several documentation and CI-related configurations to help with security hardening and maintainability. (:pr:`870`) `Trevor James Smith`_
- Dependency updates to better synchronize `conda` and `pip` installation environments. (:pr:`870`) `Trevor James Smith`_
- Climatology reference forecast of ``pearson_r`` metric isn't tested to be non-`NaN` anymore. (:pr:`884`) `Aaron Spring`_
- :py:meth:`.HindcastEnsemble.remove_bias` keeps attrs with `xarray>=2025.11`. (:issue:`885`, :pr:`886`) `Aaron Spring`_
- `pytest-lazy-fixture` (abandoned) has been replaced by `pytest-lazy-fixtures` (maintained fork). (:pr:`870`) `Trevor James Smith`_
- GitHub Workflows have been adjusted to test against Python 3.13, as well as test `pip`-based environments. (:pr:`870`) `Trevor James Smith`_
- Replaced all `assert` statements found outside of the testing code with appropriate exceptions to be handled. (:pr:`870`) `Trevor James Smith`_
- Use `ty` instead of `mypy`. (:issue:`888`, :pr:`896`) `Aaron Spring`_
- `climpred` is now tested against macOS and Windows platforms on GitHub Workflows. (:pr:`902`) `Trevor James Smith`_
- Updated dependencies to support `numpy`version 2.x and `pandas` version 3.0: `numpy>=2.0.0`, `pandas>=2.0`, `xarray>=2024.5.0`, `xskillscore>=0.0.29`. Fixed timedelta dtype detection using ``np.issubdtype()`` and added error handling for corrupted XML downloads. (:pr:`904`) `Aaron Spring`_
- `climpred` metadata now adheres to `PEP 639 <https://peps.python.org/pep-0639/>`_. (:pr:`906`) `Trevor James Smith`_


climpred v2.5.0 (2024-07-05)
============================

Internals/Minor Fixes
---------------------
- Fixed some issues with the documentation build to address rendering errors and reduce the number of warnings on ReadTheDocs. (:pr:`843`) `Trevor James Smith`_
- Fixed some issues with the typing hints of classes functions. (:pr:`850`) `Trevor James Smith`_
- Fixed several issues with incompatible dependency configurations in the CI and addressed a few deprecations. (:pr:`861`) `Trevor James Smith`_
- `climpred` has adopted `PEP 621 <https://peps.python.org/pep-0621/>`_ for specifying project metadata. (:pr:`862`) `Trevor James Smith`_
- `climpred` now uses the `src layout <https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/>`_  for the package file structure. (:pr:`862`) `Trevor James Smith`_
- Drop ``python<=3.8`` support. (:pr:`862`) `Trevor James Smith`_


climpred v2.4.0 (2023-11-09)
============================

Internals/Minor Fixes
---------------------
- Fix broken GEFS link (:pr:`807`) `Trevor Gamblin`_
- New metric :py:class:`~climpred.metrics._me` Mean Error as ``metric='me'``:
  (:issue:`826`, :pr:`827`) `Aaron Spring`_
- Unpin ``xarray`` and ``xclim`` and update package health.
  (:issue:`815`, `feedstock-issue <https://github.com/conda-forge/climpred-feedstock/issues/26>`_, :pr:`831`, :pr:`832`) `Aaron Spring`_, `Trevor James Smith`_, `Mathias Hauser`_
- Add Trusted Publishing and leverage GitHub deployment environments. (:issue:`839`, :pr:`840`) `Trevor James Smith`_


climpred v2.3.0 (2022-11-25)
============================

.. note::
    As both maintainers moved out of academia into industry, this will be probably the last release for a while. If you are interested in maintaining climpred, please ping us.

Bug Fixes
---------
- Fix ``reference="persistence"`` for resampled ``init``.
  (:issue:`730`, :pr:`731`) `Aaron Spring`_.
- :py:meth:`.HindcastEnsemble.verify`
  ``(comparison="m2o", reference="uninitialized", dim="init")``.
  (:issue:`735`, :pr:`731`) `Aaron Spring`_.
- :py:meth:`.HindcastEnsemble.remove_bias`
  does not drop single item ``lead`` dimension.
  (:issue:`771`, :pr:`773`) `Aaron Spring`_.

New Features
------------
- Refactored :py:meth:`.HindcastEnsemble.bootstrap` and
  :py:meth:`.PerfectModelEnsemble.bootstrap` based on
  :py:meth:`.HindcastEnsemble.verify` and :py:meth:`.PerfectModelEnsemble.verify`,
  which makes them more comparable.
  ``pers_sig`` is removed.
  Also ``reference=["climatology", "persistence"]`` skill has variance if
  ``resample_dim='init'``.
  ``bootstrap`` relies on either ``set_option(resample_skill_func="...")``:

  * ``"loop"``: calls :py:func:`climpred.bootstrap.resample_skill_loop` which loops over iterations and calls ``verify`` every single time. Most understandable and stable, but slow.
  * ``"exclude_resample_dim_from_dim"``: calls :py:func:`climpred.bootstrap.resample_skill_exclude_resample_dim_from_dim` which calls ``verify(dim=dim_without_resample_dim)``, resamples over ``resample_dim`` and then takes a mean over ``resample_dim`` if in ``dim``.
    Enables
    ``HindcastEnsemble.bootstrap(resample_dim="init", alignment="same_verifs")``.
    Fast alternative for ``resample_dim="init"``.
  * ``"resample_before"``: calls :py:func:`climpred.bootstrap.resample_skill_resample_before` which resamples ``iteration`` dimension and then calls ``verify`` vectorized.
    Fast alternative for ``resample_dim="member"``.
  * ``"default"``: ``climpred`` decides which to use

  (relates to :issue:`375`, :pr:`731`) `Aaron Spring`_.
- ``climpred.set_option(resample_skill_func='exclude_resample_dim_from_dim')`` allows
  ``HindcastEnsemble.bootstrap(alignment='same_verifs', resample_dim='init')``.
  Does not work for ``pearson_r``-derived metrics.
  (:issue:`582`, :pr:`731`) `Aaron Spring`_.
- :py:func:`climpred.utils.convert_init_lead_to_valid_time_lead` converts ``data(init, lead)``
  to ``data(valid_time, lead)`` to visualize predictability barrier and the reverse
  :py:func:`climpred.utils.convert_valid_time_lead_to_init_lead`.
  (:issue:`774`, :pr:`775`, :pr:`783`) `Aaron Spring`_.

Internals/Minor Fixes
---------------------
- Refactor ``asv`` benchmarking. Add ``run-benchmarks`` label to ``PR`` to run ``asv``
  via Github Actions. (:issue:`664`, :pr:`718`) `Aaron Spring`_.
- Remove ``ipython`` from ``requirements.txt``. (:pr:`720`) `Aaron Spring`_.
- Calculating ``np.isin`` on ``asi8`` instead of ``xr.CFTimeIndex`` speeds up
  :py:meth:`.HindcastEnsemble.verify` and :py:meth:`.HindcastEnsemble.bootstrap` with
  large number of inits. (:issue:`414`, :pr:`724`) `Aaron Spring`_.
- Add option ``bootstrap_resample_skill_func`` for they what skill is resampled in
  :py:meth:`.HindcastEnsemble.bootstrap` and
  :py:meth:`.PerfectModelEnsemble.bootstrap`, see
  :py:class:`~climpred.options.set_options`. (:pr:`731`) `Aaron Spring`_.
- Add option ``resample_iterations_func`` to decide whether
  :py:func:`xskillscore.resampling.resample_iterations` or
  :py:func:`xskillscore.resampling.resample_iterations` should be used, see
  :py:class:`~climpred.options.set_options`. (:pr:`731`) `Aaron Spring`_.
  - Add option ``bootstrap_uninitialized_from_iterations_mean`` to exchange
  ``uninitialized`` skill with the iteration mean ``uninitialized``.
  Defaults to False., see :py:class:`~climpred.options.set_options`.
  (:pr:`731`) `Aaron Spring`_.
- ``alignment="same_verifs"`` will not result in ``NaN``s in ``valid_time``.
  (:pr:`777`) `Aaron Spring`_.
- :py:meth:`.HindcastEnsemble.plot_alignment` ``(return_xr=True)`` contains ``valid_time``
  coordinate. (:pr:`779`) `Aaron Spring`_.

Bug Fixes
---------
- Fix ``PerfectModel_persistence_from_initialized_lead_0=True`` with multiple
  references. (:issue:`732`, :pr:`733`) `Aaron Spring`_.

Documentation
-------------
- Add  `verify dim example <examples/decadal/verify_dim_implications.ipynb>`_ showing
  how :py:meth:`.HindcastEnsemble.verify` and :py:meth:`.PerfectModelEnsemble.verify`
  are sensitive to ``dim`` and how ``dim`` answers different research questions.
  (:pr:`740`) `Aaron Spring`_.


climpred v2.2.0 (2021-12-20)
============================

Bug Fixes
---------
- Fix when creating ``valid_time`` from ``lead.attrs["units"]`` in
  ``["seasons", "years"]`` with multi-month stride in ``init``.
  (:issue:`698`, :pr:`700`) `Aaron Spring`_.
- Fix ``seasonality="season"`` in ``reference="climatology"``.
  (:issue:`641`, :pr:`703`) `Aaron Spring`_.

New Features
------------
- Upon instantiation, :py:class:`.PredictionEnsemble` generates new
  2-dimensional coordinate ``valid_time`` for ``initialized`` from ``init`` and
  ``lead``, which is matched with ``time`` from ``verification`` during alignment.
  (:issue:`575`, :pr:`675`, :pr:`678`) `Aaron Spring`_.

.. :: python

>>> hind = climpred.tutorial.load_dataset("CESM-DP-SST")
>>> hind.lead.attrs["units"] = "years"
>>> climpred.HindcastEnsemble(hind).get_initialized()
<xarray.Dataset>
Dimensions:     (lead: 10, member: 10, init: 64)
Coordinates:
  * lead        (lead) int32 1 2 3 4 5 6 7 8 9 10
  * member      (member) int32 1 2 3 4 5 6 7 8 9 10
  * init        (init) object 1954-01-01 00:00:00 ... 2017-01-01 00:00:00
    valid_time  (lead, init) object 1955-01-01 00:00:00 ... 2027-01-01 00:00:00
Data variables:
    SST         (init, lead, member) float64 ...

- Allow ``lead`` as ``float`` also if ``calendar="360_day"`` or ``lead.attrs["units"]``
  not in ``["years","seasons","months"]``. (:issue:`564`, :pr:`675`) `Aaron Spring`_.
- Implement :py:meth:`.HindcastEnsemble.generate_uninitialized` resampling years
  without replacement from ``initialized``. (:issue:`589`, :pr:`591`) `Aaron Spring`_.
- Implement Logarithmic Ensemble Skill Score :py:func:`~climpred.metrics._less`.
  (:issue:`239`, :pr:`687`) `Aaron Spring`_.
- :py:meth:`.HindcastEnsemble.remove_seasonality` and
  :py:meth:`.PerfectModelEnsemble.remove_seasonality` remove the
  seasonality of all ``climpred`` datasets. (:issue:`530`, :pr:`688`) `Aaron Spring`_.
- Add keyword ``groupby`` in :py:meth:`.HindcastEnsemble.verify`,
  :py:meth:`.PerfectModelEnsemble.verify`, :py:meth:`.HindcastEnsemble.bootstrap` and
  :py:meth:`.PerfectModelEnsemble.bootstrap` to group skill by
  initializations seasonality. (:issue:`635`, :pr:`690`) `Aaron Spring`_.


.. :: python

>>> import climpred
>>> hind = climpred.tutorial.load_dataset("NMME_hindcast_Nino34_sst")
>>> obs = climpred.tutorial.load_dataset("NMME_OIv2_Nino34_sst")
>>> hindcast = climpred.HindcastEnsemble(hind).add_observations(obs)
>>> # skill for each init month separated
>>> skill = hindcast.verify(
...     metric="rmse",
...     dim="init",
...     comparison="e2o",
...     skipna=True,
...     alignment="maximize",
...     groupby="month",
... )
>>> skill
<xarray.Dataset>
Dimensions:  (month: 12, lead: 12, model: 12)
Coordinates:
  * lead     (lead) float64 0.0 1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0 9.0 10.0 11.0
  * model    (model) object 'NCEP-CFSv2' 'NCEP-CFSv1' ... 'GEM-NEMO'
    skill    <U11 'initialized'
  * month    (month) int64 1 2 3 4 5 6 7 8 9 10 11 12
Data variables:
    sst      (month, lead, model) float64 0.4127 0.3837 0.3915 ... 1.255 3.98
>>> skill.sst.plot(hue="model", col="month", col_wrap=3)

- :py:meth:`.HindcastEnsemble.plot_alignment` shows how forecast and
  observations are aligned based on the `alignment <alignment.html>`_ keyword.
  This may help understanding which dates are matched for the different ``alignment``
  approaches. (:issue:`701`, :pr:`702`) `Aaron Spring`_.

  .. ipython:: python
      :okwarning:
      :okexcept:

      from climpred.tutorial import load_dataset

      hindcast = climpred.HindcastEnsemble(
          load_dataset("CESM-DP-SST")
      ).add_observations(load_dataset("ERSST"))
      @savefig plot_alignment_example.png width=100%
      hindcast.plot_alignment(edgecolor="w")

- Add ``attrs`` to new ``coordinates`` created by ``climpred``.
  (:issue:`695`, :pr:`697`) `Aaron Spring`_.
- Add ``seasonality="weekofyear"`` in ``reference="climatology"``.
  (:pr:`703`) `Aaron Spring`_.
- Compute ``reference="persistence"`` in
  :py:class:`.PerfectModelEnsemble` from ``initialized`` first ``lead``
  if :py:class:`~climpred.options.set_options`
  ``(PerfectModel_persistence_from_initialized_lead_0=True)`` (``False`` by default)
  using :py:func:`~climpred.reference.compute_persistence_from_first_lead`.
  (:issue:`637`, :pr:`706`) `Aaron Spring`_.

Internals/Minor Fixes
---------------------
- Reduce dependencies. (:pr:`686`) `Aaron Spring`_.
- Add `typing <https://docs.python.org/3/library/typing.html>`_.
  (:issue:`685`, :pr:`692`) `Aaron Spring`_.
- refactor ``add_attrs`` into :py:meth:`.HindcastEnsemble.verify` and
  :py:meth:`.HindcastEnsemble.bootstrap`. Now all keywords are
  captured in the skill dataset attributes ``.attrs``.
  (:issue:`475`, :pr:`694`) `Aaron Spring`_.
- docstrings formatting with `blackdocs <https://github.com/keewis/blackdoc>`_.
  (:pr:`708`) `Aaron Spring`_.

Documentation
-------------
- Refresh all docs with ``sphinx_book_theme`` and ``myst_nb``.
  (:issue:`707`, :pr:`708`, :pr:`709`, :pr:`710`) `Aaron Spring`_.


climpred v2.1.6 (2021-08-31)
============================

Adding on to ``v2.1.5``, more bias reduction methods wrapped from
`xclim <https://xclim.readthedocs.io/en/latest/sdba.html>`__
are implemented.

Bug Fixes
---------
- Fix ``results="p"`` in :py:meth:`.HindcastEnsemble.bootstrap` and
  :py:meth:`.PerfectModelEnsemble.bootstrap` when
  ``reference='climatology'``.
  (:issue:`668`, :pr:`670`) `Aaron Spring`_.
- :py:meth:`.HindcastEnsemble.remove_bias` for ``how`` in
  ``["modified_quantile", "basic_quantile", "gamma_mapping", "normal_mapping"]``
  from `bias_correction <https://github.com/pankajkarman/bias_correction>`__
  takes all ``member`` to create model distribution. (:pr:`667`) `Aaron Spring`_.

New Features
------------
- allow more `bias reduction <bias_removal.html>`_ methods wrapped from
  `xclim <https://xclim.readthedocs.io/en/stable/sdba_api.html>`__ in
  :py:meth:`.HindcastEnsemble.remove_bias`:

    * ``how="EmpiricalQuantileMapping"``:
      :py:class:`xclim.sdba.adjustment.EmpiricalQuantileMapping`
    * ``how="DetrendedQuantileMapping"``:
      :py:class:`xclim.sdba.adjustment.DetrendedQuantileMapping`
    * ``how="PrincipalComponents"``:
      :py:class:`xclim.sdba.adjustment.PrincipalComponents`
    * ``how="QuantileDeltaMapping"``:
      :py:class:`xclim.sdba.adjustment.QuantileDeltaMapping`
    * ``how="Scaling"``: :py:class:`xclim.sdba.adjustment.Scaling`
    * ``how="LOCI"``: :py:class:`xclim.sdba.adjustment.LOCI`

  These methods do not respond to ``OPTIONS['seasonality']`` like the other methods.
  Provide ``group="init.month"`` to group by month or ``group='init'`` to skip grouping.
  Provide ``group=None`` or skip ``group`` to use ``init.{OPTIONS['seasonality']}``.
  (:issue:`525`, :pr:`662`, :pr:`666`, :pr:`671`) `Aaron Spring`_.


climpred v2.1.5 (2021-08-12)
============================

While ``climpred`` has used in the `ASP summer colloquium 2021 <https://asp.ucar.edu/asp-colloquia>`_, many new features in :py:meth:`.HindcastEnsemble.remove_bias` were implemented.

Breaking changes
----------------
- renamed ``cross_validate`` to ``cv=False`` in
  :py:meth:`.HindcastEnsemble.remove_bias`.
  Only used when ``train_test_split='unfair-cv'``.
  (:issue:`648`, :pr:`655`). `Aaron Spring`_.

Bug Fixes
---------
- Shift back ``init`` by ``lead`` after
  :py:meth:`.HindcastEnsemble.verify`.
  (:issue:`644`, :pr:`645`) `Aaron Spring`_.

New Features
------------
- :py:meth:`.HindcastEnsemble.remove_bias` accepts new keyword
  ``train_test_split='fair/unfair/unfair-cv'`` (default ``unfair``) following
  `Risbey et al. 2021 <http://www.nature.com/articles/s41467-021-23771-z>`_.
  (:issue:`648`, :pr:`655`) `Aaron Spring`_.
- allow more `bias reduction <bias_removal.html>`_ methods in
  :py:meth:`.HindcastEnsemble.remove_bias`:

    * ``how="additive_mean"``: correcting the mean forecast additively
      (already implemented)
    * ``how="multiplicative_mean"``: correcting the mean forecast multiplicatively
    * ``how="multiplicative_std"``: correcting the standard deviation multiplicatively

  Wrapped from `bias_correction <https://github.com/pankajkarman/bias_correction/blob/master/bias_correction.py>`__:

    * ``how="modified_quantile"``: `Bai et al. 2016 <https://www.sciencedirect.com/science/article/abs/pii/S0034425716302000?via%3Dihub>`_
    * ``how="basic_quantile"``: `Themeßl et al. 2011 <https://rmets.onlinelibrary.wiley.com/doi/pdf/10.1002/joc.2168>`_
    * ``how="gamma_mapping"`` and ``how="normal_mapping"``: `Switanek et al. 2017 <https://www.hydrol-earth-syst-sci.net/21/2649/2017/>`_

- :py:meth:`.HindcastEnsemble.remove_bias` now does
  `leave-one-out cross validation <https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.LeaveOneOut.html>`_
  when passing ``cv='LOO'`` and ``train_test_split='unfair-cv'``.
  ``cv=True`` falls  back to ``cv='LOO'``. (:issue:`643`, :pr:`646`) `Aaron Spring`_.
- Add new metrics :py:func:`~climpred.metrics._spread` and
  :py:func:`~climpred.metrics._mul_bias` (:pr:`638`) `Aaron Spring`_.
- Add new tutorial datasets: (:pr:`651`) `Aaron Spring`_.

    * ``NMME_OIv2_Nino34_sst`` and ``NMME_hindcast_Nino34_sst`` with monthly leads
    * ``Observations_Germany`` and ``ECMWF_S2S_Germany`` with daily leads

- Metadata from `CF convenctions <http://cfconventions.org/Data/cf-conventions/cf-conventions-1.8/cf-conventions.html>`_
  are automatically attached by
  `cf_xarray <https://cf-xarray.readthedocs.io/en/latest/generated/xarray.DataArray.cf.add_canonical_attributes.html#xarray.DataArray.cf.add_canonical_attributes>`_.
  (:issue:`639`, :pr:`656`) `Aaron Spring`_.
- Raise warning when dimensions ``time``, ``init`` or ``member`` are chunked to show
  user how to circumvent ``xskillscore`` chunking ``ValueError`` when passing these
  dimensions as ``dim`` in :py:meth:`.HindcastEnsemble.verify` or
  :py:meth:`.HindcastEnsemble.bootstrap`.
  (:issue:`509`, :pr:`658`) `Aaron Spring`_.
- Implement ``PredictionEnsemble.chunks``. (:pr:`658`) `Aaron Spring`_.

Documentation
-------------
- Speed up `ENSO monthly example <examples/monseas/monthly-enso-subx-example.ipynb>`_
  with IRIDL server-side preprocessing
  (see `context <https://twitter.com/realaaronspring/status/1406980080883150848?s=21>`_)
  (:issue:`594`, :pr:`633`) `Aaron Spring`_.
- Add `CITATION.cff <https://github.com/pangeo-data/climpred/blob/main/CITATION.cff>`_.
  Please cite
  `Brady and Spring, 2020 <https://joss.theoj.org/papers/10.21105/joss.02781>`_.
  (`GH <https://github.com/pangeo-data/climpred/commit/eceb3f46d78c7dd8eb25243b2e0b673ddd78a4b2>`_) `Aaron Spring`_.
- Use ``NMME_OIv2_Nino34_sst`` and ``NMME_hindcast_Nino34_sst`` with monthly leads for
  `bias reduction <bias_removal.html>`_ demonstrating
  :py:meth:`.HindcastEnsemble.remove_bias`.
  (:pr:`646`) `Aaron Spring`_.


climpred v2.1.4 (2021-06-28)
============================

New Features
------------
- Allow ``hours``, ``minutes`` and ``seconds`` as ``lead.attrs['units']``.
  (:issue:`404`, :pr:`603`) `Aaron Spring`_.
- Allow to set ``seasonality`` via :py:class:`~climpred.options.set_options` to specify
  how to group in ``verify(reference='climatology'`` or in
  :py:meth:`.HindcastEnsemble.remove_bias`.
  (:issue:`529`, :pr:`593`, :pr:`603`) `Aaron Spring`_.
- Allow ``weekofyear`` via ``datetime`` in
  :py:meth:`.HindcastEnsemble.remove_bias`, but not yet implemented in
  ``verify(reference='climatology')``. (:issue:`529`, :pr:`603`) `Aaron Spring`_.
- Allow more dimensions in ``initialized`` than in ``observations``. This is particular
  useful if you have forecasts from multiple models (in a ``model`` dimension) and want
  to verify against the same observations.
  (:issue:`129`, :issue:`528`, :pr:`619`) `Aaron Spring`_.
- Automatically rename dimensions to ``CLIMPRED_ENSEMBLE_DIMS``
  [``"init"``, ``"member"``, ``"lead"``] if CF standard_names in coordinate attributes
  match: (:issue:`613`, :pr:`622`) `Aaron Spring`_.

    * ``"init"``: ``"forecast_reference_time"``
    * ``"member"``: ``"realization"``
    * ``"lead"``: ``"forecast_period"``
- If ``lead`` coordinate is ``pd.Timedelta``,
  :py:class:`.PredictionEnsemble` converts ``lead`` coordinate upon
  instantiation to integer ``lead`` and corresponding ``lead.attrs["units"]``.
  (:issue:`606`, :pr:`627`) `Aaron Spring`_.
- Require ``xskillscore >= 0.0.20``.
  :py:func:`~climpred.metrics._rps` now works with different ``category_edges``
  for observations and forecasts, see
  `daily ECMWF example <examples/subseasonal/daily-S2S-ECMWF.html#biweekly-aggregates>`_.
  (:issue:`629`, :pr:`630`) `Aaron Spring`_.
- Set options ``warn_for_failed_PredictionEnsemble_xr_call``,
  ``warn_for_rename_to_climpred_dims``, ``warn_for_init_coords_int_to_annual``,
  ``climpred_warnings`` via :py:class:`~climpred.options.set_options`.
  (:issue:`628`, :pr:`631`) `Aaron Spring`_.
- :py:class:`.PredictionEnsemble` acts like
  :py:class:`xarray.Dataset` and understands ``data_vars``, ``dims``, ``sizes``,
  ``coords``, ``nbytes``, ``equals``, ``identical``, ``__iter__``, ``__len__``,
  ``__contains__``, ``__delitem__``. (:issue:`568`, :pr:`632`) `Aaron Spring`_.

Documentation
-------------
- Add `documentation page about publicly available initialized datasets and
  corresponding `climpred` examples <initialized-datasets.html>`_.
  (:issue:`510`, :issue:`561`, :pr:`600`) `Aaron Spring`_.
- Add `GEFS example <examples/NWP/NWP_GEFS_6h_forecasts.html>`_ for numerical weather
  prediction. (:issue:`602`, :pr:`603`) `Aaron Spring`_.
- Add subseasonal `daily ECMWF example <examples/subseasonal/daily-S2S-ECMWF.html>`__
  using `climetlab <https://github.com/ecmwf-lab/climetlab-s2s-ai-challenge>`_ to access
  hindcasts from ECMWF cloud.  (:issue:`587`, :pr:`603`) `Aaron Spring`_.
- Add subseasonal `daily S2S example <examples/subseasonal/daily-S2S-IRIDL.html>`_
  accessing `S2S <http://s2sprediction.net/>`_ output on
  `IRIDL <https://iridl.ldeo.columbia.edu/SOURCES/.ECMWF/.S2S/>`_ with a cookie and
  working with "on-the-fly" reforecasts with ``hdate`` dimension.
  (:issue:`588`, :pr:`593`) `Aaron Spring`_.
- Added example `climpred on GPU <examples/misc/climpred_gpu.ipynb>`_. Running
  :py:meth:`.PerfectModelEnsemble.verify` on GPU with `cupy-xarray
  <https://github.com/xarray-contrib/cupy-xarray>`_ finishes 10x faster.
  (:issue:`592`, :pr:`607`) `Aaron Spring`_.
- How to work with biweekly aggregates in ``climpred``, see
  `daily ECMWF example <examples/subseasonal/daily-S2S-ECMWF.html#biweekly-aggregates>`__.
  (:issue:`625`, :pr:`630`) `Aaron Spring`_.


Internals/Minor Fixes
---------------------
- Add weekly upstream CI, which raises issues for failures. Adapted from ``xarray``.
  Manually trigger by ``git commit -m '[test-upstream]'``. Skip climpred_testing CI by
  ``git commit -m '[skip-ci]'``
  (:issue:`518`, :pr:`596`) `Aaron Spring`_.


climpred v2.1.3 (2021-03-23)
============================

New Features
------------
- :py:meth:`.HindcastEnsemble.verify`,
  :py:meth:`.PerfectModelEnsemble.verify`,
  :py:meth:`.HindcastEnsemble.bootstrap` and
  :py:meth:`.PerfectModelEnsemble.bootstrap`
  accept reference ``climatology``. Furthermore, reference ``persistence`` also allows
  probabilistic metrics (:issue:`202`, :issue:`565`, :pr:`566`) `Aaron Spring`_.
- Added new metric  :py:class:`~climpred.metrics._roc` Receiver Operating
  Characteristic as ``metric='roc'``. (:pr:`566`) `Aaron Spring`_.

Bug fixes
---------
- :py:meth:`.HindcastEnsemble.verify` and
  :py:meth:`.HindcastEnsemble.bootstrap` accept ``dim`` as ``list``,
  ``set``, ``tuple`` or ``str`` (:issue:`519`, :pr:`558`) `Aaron Spring`_.
- :py:meth:`.PredictionEnsemble.map` now does not fail silently when
  applying a function to all ``xr.Datasets`` of
  :py:class:`.PredictionEnsemble`. Instead, ``UserWarning``s are
  raised. Furthermore, ``PredictionEnsemble.map(func, *args, **kwargs)``
  applies only function to Datasets with matching dims if ``dim="dim0_or_dim1"`` is
  passed as ``**kwargs``. (:issue:`417`, :issue:`437`, :pr:`552`) `Aaron Spring`_.
- :py:class:`~climpred.metrics._rpc` was fixed in ``xskillscore>=0.0.19`` and hence is
  not falsely limited to 1 anymore (:issue:`562`, :pr:`566`) `Aaron Spring`_.

Internals/Minor Fixes
---------------------
- Docstrings are now tested in GitHub actions continuous integration.
  (:issue:`545`, :pr:`560`) `Aaron Spring`_.
- Github actions now cancels previous commits, instead of running the full
  testing suite on every single commit. (:pr:`560`) `Aaron Spring`_.
- :py:meth:`.PerfectModelEnsemble.verify` does not add
  climpred attributes to skill by default anymore.
  (:pr:`560`) `Aaron Spring`_.
- Drop ``python==3.6`` support. (:pr:`573`) `Aaron Spring`_.
- Notebooks are now linted with
  `nb_black <https://github.com/dnanhkhoa/nb_black>`_ using
  ``%load_ext nb_black`` or ``%load_ext lab_black`` for
  `Jupyter <https://jupyter.org>`_ notebooks and
  `Jupyter <https://jupyter.org>`_ lab.
  (:issue:`526`, :pr:`572`) `Aaron Spring`_.
- Reduce dependencies to install climpred.
  (:issue:`454`, :pr:`572`) `Aaron Spring`_.
- Examples from documentation available via `Binder <https://mybinder.org/v2/gh/pangeo-data/climpred/master?urlpath=lab%2Ftree%2Fdocs%2Fsource%2Fquick-start.ipynb>`_.
  Find further examples in the ``examples`` folder.
  (:issue:`549`, :pr:`578`) `Aaron Spring`_.
- Rename branch ``master`` to ``main``. (:pr:`579`) `Aaron Spring`_.


climpred v2.1.2 (2021-01-22)
============================

This release is the fixed version for our Journal of Open Source Software (JOSS)
article about ``climpred``, see `review
<https://github.com/openjournals/joss-reviews/issues/2781>`_.

New Features
------------
- Function to calculate predictability horizon
  :py:func:`~climpred.predictability_horizon.predictability_horizon` based on condition.
  (:issue:`46`, :pr:`521`) `Aaron Spring`_.

Bug fixes
---------
- :py:meth:`.PredictionEnsemble.smooth` now carries ``lead.attrs``
  (:issue:`527`, pr:`521`) `Aaron Spring`_.
- :py:meth:`.PerfectModelEnsemble.verify` now works with ``references``
  also for geospatial inputs, which returned ``NaN`` before.
  (:issue:`522`, pr:`521`) `Aaron Spring`_.
- :py:meth:`.PredictionEnsemble.plot` now shifts composite lead
  frequencies like ``days``, ``pentads``, ``seasons`` correctly.
  (:issue:`532`, :pr:`533`) `Aaron Spring`_.
- Adapt to ``xesmf>=0.5.2`` for spatial xesmf smoothing. (:issue:`543`, :pr:`548`)
  `Aaron Spring`_.
- :py:meth:`.HindcastEnsemble.remove_bias` now carries attributes.
  (:issue:`531`, :pr:`551`) `Aaron Spring`_.


climpred v2.1.1 (2020-10-13)
============================

Breaking changes
----------------
This version introduces a lot of breaking changes. We are trying to overhaul ``climpred`` to have an intuitive API that also forces users to think about methodology choices when running functions. The main breaking changes we introduced are for :py:meth:`.HindcastEnsemble.verify` and :py:meth:`.PerfectModelEnsemble.verify`. Now, instead of assuming defaults for most keywords, we require the user to define ``metric``, ``comparison``, ``dim``, and ``alignment`` (for hindcast systems). We also require users to designate the number of ``iterations`` for bootstrapping.

- User now has to designate number of iterations with ``iterations=...`` in
  :py:meth:`.HindcastEnsemble.bootstrap` (:issue:`384`, :pr:`436`)
  `Aaron Spring`_ and `Riley X. Brady`_.
- Make ``metric``, ``comparison``, ``dim``, and ``alignment`` required (previous default
  ``None``) arguments for :py:meth:`.HindcastEnsemble.verify`
  (:issue:`384`, :pr:`436`) `Aaron Spring`_ and `Riley X. Brady`_.
- Metric :py:class:`~climpred.metrics._brier_score` and
  :py:func:`~climpred.metrics._threshold_brier_score` now requires callable keyword
  argument ``logical`` instead of ``func`` (:pr:`388`) `Aaron Spring`_.
- :py:meth:`.HindcastEnsemble.verify` does not correct ``dim``
  automatically to ``member`` for probabilistic metrics.
  (:issue:`282`, :pr:`407`) `Aaron Spring`_.
- Users can no longer add multiple observations to
  :py:class:`.HindcastEnsemble`. This will make current and future
  development much easier on maintainers (:issue:`429`, :pr:`453`) `Riley X. Brady`_.
- Standardize the names of the output coordinates for
  :py:meth:`.PredictionEnsemble.verify` and
  :py:meth:`.PredictionEnsemble.bootstrap` to ``initialized``,
  ``uninitialized``, and ``persistence``. ``initialized`` showcases the metric result
  after comparing the initialized ensemble to the verification data; ``uninitialized``
  when comparing the uninitialized (historical) ensemble to the verification data;
  ``persistence`` is the evaluation of the persistence forecast
  (:issue:`460`, :pr:`478`, :issue:`476`, :pr:`480`) `Aaron Spring`_.
- ``reference`` keyword in :py:meth:`.HindcastEnsemble.verify` should
  be choosen from [``uninitialized``, ``persistence``]. ``historical`` no longer works.
  (:issue:`460`, :pr:`478`, :issue:`476`, :pr:`480`) `Aaron Spring`_.
- :py:meth:`.HindcastEnsemble.verify` returns no ``skill`` dimension
  if ``reference=None``  (:pr:`480`) `Aaron Spring`_.
- ``comparison`` is not applied to uninitialized skill in
  :py:meth:`.HindcastEnsemble.bootstrap`.
  (:issue:`352`, :pr:`418`) `Aaron Spring`_.

New Features
------------
This release is accompanied by a bunch of new features. Math operations can now be used with our :py:class:`.PredictionEnsemble` objects and their variables can be sub-selected. Users can now quick plot time series forecasts with these objects. Bootstrapping is available for :py:class:`.HindcastEnsemble`. Spatial dimensions can be passed to metrics to do things like pattern correlation. New metrics have been implemented based on Contingency tables. We now include an early version of bias removal for :py:class:`.HindcastEnsemble`.

- Use math operations like ``+-*/`` with :py:class:`.HindcastEnsemble`
  and :py:class:`.PerfectModelEnsemble`. See
  `demo <prediction-ensemble-object.html>`_
  Arithmetic-Operations-with-PredictionEnsemble-Objects. (:pr:`377`) `Aaron Spring`_.
- Subselect data variables from :py:class:`.PerfectModelEnsemble` as
  from :py:class:`xarray.Dataset`:
  ``PredictionEnsemble[["var1", "var3"]]`` (:pr:`409`) `Aaron Spring`_.
- Plot all datasets in :py:class:`.HindcastEnsemble` or
  :py:class:`.PerfectModelEnsemble` by
  :py:meth:`.PredictionEnsemble.plot` if no other spatial dimensions
  are present. (:pr:`383`) `Aaron Spring`_.
- Bootstrapping now available for :py:class:`.HindcastEnsemble` as
  :py:meth:`.HindcastEnsemble.bootstrap`, which is analogous to
  the :py:class:`.PerfectModelEnsemble` method.
  (:issue:`257`, :pr:`418`) `Aaron Spring`_.
- :py:meth:`.HindcastEnsemble.verify` allows all dimensions from
  ``initialized`` ensemble as ``dim``. This allows e.g. spatial dimensions to be used
  for pattern correlation. Make sure to use ``skipna=True`` when using spatial
  dimensions and output has NaNs (in the case of land, for instance).
  (:issue:`282`, :pr:`407`) `Aaron Spring`_.
- Allow binary forecasts at when calling
  :py:meth:`.HindcastEnsemble.verify`,
  rather than needing to supply binary results beforehand. In other words,
  ``hindcast.verify(metric='bs', comparison='m2o', dim='member', logical=logical)``
  is now the same as
  ``hindcast.map(logical).verify(metric='brier_score', comparison='m2o', dim='member'``.
  (:pr:`431`) `Aaron Spring`_.
- Check ``calendar`` types when using
  :py:meth:`.HindcastEnsemble.add_observations`,
  :py:meth:`.HindcastEnsemble.add_uninitialized`,
  :py:meth:`.PerfectModelEnsemble.add_control` to ensure that the
  verification data calendars match that of the initialized ensemble.
  (:issue:`300`, :pr:`452`, :issue:`422`, :pr:`462`)
  `Riley X. Brady`_ and `Aaron Spring`_.
- Implement new metrics which have been ported over from
  https://github.com/csiro-dcfp/doppyo/ to ``xskillscore`` by `Dougie Squire`_.
  (:pr:`439`, :pr:`456`) `Aaron Spring`_

    * rank histogram :py:func:`~climpred.metrics._rank_histogram`
    * discrimination :py:func:`~climpred.metrics._discrimination`
    * reliability :py:func:`~climpred.metrics._reliability`
    * ranked probability score :py:func:`~climpred.metrics._rps`
    * contingency table and related scores :py:func:`~climpred.metrics._contingency`

- Perfect Model :py:meth:`.PerfectModelEnsemble.verify`
  no longer requires ``control`` in :py:class:`.PerfectModelEnsemble`.
  It is only required when ``reference=['persistence']``. (:pr:`461`) `Aaron Spring`_.
- Implemented bias removal
  :py:class:`~climpred.classes.HindcastEnsemble.remove_bias`.
  ``remove_bias(how='mean')`` removes the mean bias of initialized hindcasts with
  respect to observations. See `example <bias_removal.html>`__.
  (:pr:`389`, :pr:`443`, :pr:`459`) `Aaron Spring`_ and `Riley X. Brady`_.

Depreciated
-----------
- ``spatial_smoothing_xrcoarsen`` no longer used for spatial smoothing.
  (:pr:`391`) `Aaron Spring`_.
- ``compute_metric``, ``compute_uninitialized`` and ``compute_persistence`` no longer
  in use for :py:class:`.PerfectModelEnsemble` in favor of
  :py:meth:`.PerfectModelEnsemble.verify` with the ``reference``
  keyword instead.
  (:pr:`436`, :issue:`468`, :pr:`472`) `Aaron Spring`_ and `Riley X. Brady`_.
- ``'historical'`` no longer a valid choice for ``reference``. Use ``'uninitialized'``
  instead. (:pr:`478`) `Aaron Spring`_.

Bug Fixes
---------
- :py:meth:`.PredictionEnsemble.verify` and
  :py:meth:`.PredictionEnsemble.bootstrap` now accept
  ``metric_kwargs``. (:pr:`387`) `Aaron Spring`_.
- :py:meth:`.PerfectModelEnsemble.verify` now accepts
  ``'uninitialized'`` as a reference. (:pr:`395`) `Riley X. Brady`_.
- Spatial and temporal smoothing :py:meth:`.PredictionEnsemble.smooth`
  now work as expected and rename time dimensions after
  :py:meth:`~climpred.classes.PredictionEnsembleEnsemble.verify`.
  (:pr:`391`) `Aaron Spring`_.
- ``PredictionEnsemble.verify(comparison='m2o', references=['uninitialized',
  'persistence']`` does not fail anymore. (:issue:`385`, :pr:`400`) `Aaron Spring`_.
- Remove bias using ``dayofyear`` in
  :py:meth:`.HindcastEnsemble.reduce_bias`.
  (:pr:`443`) `Aaron Spring`_.
- ``climpred`` works with ``dask=>2.28``. (:issue:`479`, :pr:`482`) `Aaron Spring`_.

Documentation
-------------
- Updates ``climpred`` tagline to "Verification of weather and climate forecasts."
  (:pr:`420`) `Riley X. Brady`_.
- Adds section on how to use arithmetic with
  :py:class:`.HindcastEnsemble`.
  (:pr:`378`) `Riley X. Brady`_.
- Add docs section for similar open-source forecasting packages.
  (:pr:`432`) `Riley X. Brady`_.
- Add all metrics to main API in addition to metrics page.
  (:pr:`438`) `Riley X. Brady`_.
- Add page on bias removal `Aaron Spring`_.

Internals/Minor Fixes
---------------------
- :py:meth:`.PredictionEnsemble.verify` replaces deprecated
  ``PerfectModelEnsemble.compute_metric()`` and accepts ``reference`` as keyword.
  (:pr:`387`) `Aaron Spring`_.
- Cleared out unnecessary statistics functions from ``climpred`` and migrated them to
  ``esmtools``. Add ``esmtools`` as a required package. (:pr:`395`) `Riley X. Brady`_.
- Remove fixed pandas dependency from ``pandas=0.25`` to stable ``pandas``.
  (:issue:`402`, :pr:`403`) `Aaron Spring`_.
- ``dim`` is expected to be a list of strings in
  :py:func:`~climpred.prediction.compute_perfect_model` and
  `~climpred.prediction.compute_hindcast`.
  (:issue:`282`, :pr:`407`) `Aaron Spring`_.
- Update ``cartopy`` requirement to 0.0.18 or greater to release lock on
  ``matplotlib`` version. Update ``xskillscore`` requirement to 0.0.18 to
  cooperate with new ``xarray`` version. (:pr:`451`, :pr:`449`)
  `Riley X. Brady`_
- Switch from Travis CI and Coveralls to Github Actions and CodeCov.
  (:pr:`471`) `Riley X. Brady`_
- Assertion functions added for :py:class:`.PerfectModelEnsemble`:
  :py:func:`~climpred.testing.assert_PredictionEnsemble`. (:pr:`391`) `Aaron Spring`_.
- Test all metrics against synthetic data. (:pr:`388`) `Aaron Spring`_.


climpred v2.1.0 (2020-06-08)
============================

Breaking Changes
----------------
- Keyword ``bootstrap`` has been replaced with ``iterations``. We feel that this more
  accurately describes the argument, since "bootstrap" is really the process as a whole.
  (:pr:`354`) `Aaron Spring`_.

New Features
------------
- :py:class:`.HindcastEnsemble` and
  :py:class:`.PerfectModelEnsemble` now use an HTML representation,
  following the more recent versions of ``xarray``. (:pr:`371`) `Aaron Spring`_.
- ``HindcastEnsemble.verify()`` now takes ``reference=...`` keyword. Current options are
  ``'persistence'`` for a persistence forecast of the observations and
  ``'uninitialized'`` for an uninitialized/historical reference, such as an
  uninitialized/forced run. (:pr:`341`) `Riley X. Brady`_.
- We now only enforce a union of the initialization dates with observations if
  ``reference='persistence'`` for :py:class:`.HindcastEnsemble`.
  This is to ensure that the same set of initializations is used by the observations to
  construct a persistence forecast. (:pr:`341`) `Riley X. Brady`_.
- :py:func:`~climpred.prediction.compute_perfect_model` now accepts initialization
  (``init``) as ``cftime`` and ``int``. ``cftime`` is now implemented into the
  bootstrap uninitialized functions for the perfect model configuration.
  (:pr:`332`) `Aaron Spring`_.
- New explicit keywords in bootstrap functions for ``resampling_dim`` and
  ``reference_compute`` (:pr:`320`) `Aaron Spring`_.
- Logging now included for ``compute_hindcast`` which displays the ``inits`` and
  verification dates used at each lead (:pr:`324`) `Aaron Spring`_,
  (:pr:`338`) `Riley X. Brady`_. See (`logging <alignment.html#Logging>`__).
- New explicit keywords added for ``alignment`` of verification dates and
  initializations. (:pr:`324`) `Aaron Spring`_. See (`alignment <alignment.html>`__)

    * ``'maximize'``: Maximize the degrees of freedom by slicing ``hind`` and
      ``verif`` to a common time frame at each lead. (:pr:`338`) `Riley X. Brady`_.
    * ``'same_inits'``: slice to a common init frame prior to computing
      metric. This philosophy follows the thought that each lead should be
      based on the same set of initializations. (:pr:`328`) `Riley X. Brady`_.
    * ``'same_verifs'``: slice to a common/consistent verification time frame prior
      to computing metric. This philosophy follows the thought that each lead
      should be based on the same set of verification dates. (:pr:`331`)
      `Riley X. Brady`_.

Performance
-----------
The major change for this release is a dramatic speedup in bootstrapping functions, led by `Aaron Spring`_. We focused on scalability with ``dask`` and found many places we could compute skill simultaneously over all bootstrapped ensemble members rather than at each iteration.

- Bootstrapping uninitialized skill in the perfect model framework is now sped up
  significantly for annual lead resolution. (:pr:`332`) `Aaron Spring`_.
- General speedup in ``~climpred.bootstrap.bootstrap_hindcast`` and
  ``~climpred.bootstrap.bootstrap_perfect_model``: (:pr:`285`) `Aaron Spring`_.

    * Properly implemented handling for lazy results when inputs are chunked.

    * User gets warned when chunking potentially unnecessarily and/or inefficiently.

Bug Fixes
---------
- Alignment options now account for differences in the historical time series if
  ``reference='historical'``. (:pr:`341`) `Riley X. Brady`_.

Internals/Minor Fixes
---------------------
- Added a `Code of Conduct <code_of_conduct.html>`__ (:pr:`285`) `Aaron Spring`_.
- Gather ``pytest.fixture in ``conftest.py``. (:pr:`313`) `Aaron Spring`_.
- Move ``x_METRICS`` and ``COMPARISONS`` to ``metrics.py`` and ``comparisons.py`` in
  order to avoid circular import dependencies. (:pr:`315`) `Aaron Spring`_.
- ``asv`` benchmarks added for :py:class:`.HindcastEnsemble`
  (:pr:`285`) `Aaron Spring`_.
- Ignore irrelevant warnings in ``pytest`` and mark slow tests
  (:pr:`333`) `Aaron Spring`_.
- Default ``CONCAT_KWARGS`` now in all ``xr.concat`` to speed up bootstrapping.
  (:pr:`330`) `Aaron Spring`_.
- Remove ``member`` coords for ``m2c`` comparison for probabilistic metrics.
  (:pr:`330`) `Aaron Spring`_.
- Refactored ``~climpred.prediction.compute_hindcast`` and
  :py:func:`~climpred.prediction.compute_perfect_model`. (:pr:`330`) `Aaron Spring`_.
- Changed lead0 coordinate modifications to be compliant with ``xarray=0.15.1`` in
  :py:func:`~climpred.reference.compute_persistence`. (:pr:`348`) `Aaron Spring`_.
- Exchanged ``my_quantile`` with ``xr.quantile(skipna=False)``.
  (:pr:`348`) `Aaron Spring`_.
- Remove ``sig`` from
  :py:func:`~climpred.graphics.plot_bootstrapped_skill_over_leadyear`.
  (:pr:`351`) `Aaron Spring`_.
- Require ``xskillscore v0.0.15`` and use their functions for effective sample
  size-based metrics. (:pr: `353`) `Riley X. Brady`_.
- Faster bootstrapping without replacement used in threshold functions of
  ``climpred.stats`` (:pr:`354`) `Aaron Spring`_.
- Require ``cftime v1.1.2``, which modifies their object handling to create 200-400x
  speedups in some basic operations. (:pr:`356`) `Riley X. Brady`_.
- Resample first and then calculate skill in
  `~climpred.bootstrap.bootstrap_perfect_model` and
  `~climpred.bootstrap.bootstrap_hindcast` (:pr:`355`) `Aaron Spring`_.

Documentation
-------------
- Added demo to setup your own raw model output compliant to ``climpred``
  (:pr:`296`) `Aaron Spring`_. See (`here <examples/misc/setup_your_own_data.html>`__).
- Added demo using ``intake-esm`` with ``climpred``.
  See `demo <examples/misc/setup_your_own_data.html#intake-esm-for-cmorized-output>`__.
  (:pr:`296`) `Aaron Spring`_.
- Added `Verification Alignment <alignment.html>`_ page explaining how initializations
  are selected and aligned with verification data. (:pr:`328`) `Riley X. Brady`_.
  See (`here <alignment.html>`__).


climpred v2.0.0 (2020-01-22)
============================

New Features
------------
- Add support for ``days``, ``pentads``, ``weeks``, ``months``, ``seasons`` for lead
  time resolution. ``climpred`` now requires a ``lead`` attribute "units" to decipher
  what resolution the predictions are at. (:pr:`294`) `Kathy Pegion`_ and
  `Riley X. Brady`_.

.. :: python

    >>> hind = climpred.tutorial.load_dataset("CESM-DP-SST")
    >>> hind.lead.attrs["units"] = "years"

- :py:class:`.HindcastEnsemble` now has
  :py:meth:`.HindcastEnsemble.add_observations` and
  :py:meth:`.HindcastEnsemble.get_observations`
  methods. These are the same as ``.add_reference()`` and ``.get_reference()``, which
  will be deprecated eventually. The name change clears up confusion, since "reference"
  is the appropriate name for a reference forecast, e.g. ``"persistence"``. (:pr:`310`)
  `Riley X. Brady`_.

- :py:class:`.HindcastEnsemble` now has ``.verify()`` function, which
  duplicates the ``.compute_metric()`` function. We feel that ``.verify()`` is more
  clear and easy to write, and follows the terminology of the field.
  (:pr:`310`) `Riley X. Brady`_.

- ``e2o`` and ``m2o`` are now the preferred keywords for comparing hindcast ensemble
  means and ensemble members to verification data, respectively. (:pr:`310`)
  `Riley X. Brady`_.

Documentation
-------------
- New example pages for subseasonal-to-seasonal prediction using ``climpred``.
  (:pr:`294`) `Kathy Pegion`_

    * Calculate the skill of the MJO index as a function of lead time
      (`link <examples/subseasonal/daily-subx-example.html>`__).

    * Calculate the skill of the MJO index as a function of lead time for weekly data
      (`link <examples/subseasonal/weekly-subx-example.html>`__).

    * Calculate ENSO skill as a function of initial month vs. lead time
      (`link <examples/monseas/monthly-enso-subx-example.html>`__).

    * Calculate Seasonal ENSO skill
      (`link <examples/monseas/seasonal-enso-subx-example.html>`__).

- `Comparisons <comparisons.html>`__ page rewritten for more clarity. (:pr:`310`)
  `Riley X. Brady`_.

Bug Fixes
---------
- Fixed `m2m` broken comparison issue and removed correction.
  (:pr:`290`) `Aaron Spring`_.

Internals/Minor Fixes
---------------------
- Updates to ``xskillscore`` v0.0.12 to get a 30-50% speedup in compute functions that
  rely on metrics from there. (:pr:`309`) `Riley X. Brady`_.
- Stacking dims is handled by ``comparisons``, no need for internal keyword
  ``stack_dims``. Therefore ``comparison`` now takes ``metric`` as argument instead.
  (:pr:`290`) `Aaron Spring`_.
- ``assign_attrs`` now carries `dim` (:pr:`290`) `Aaron Spring`_.
- ``reference`` changed to ``verif`` throughout hindcast compute functions. This is more
  clear, since ``reference`` usually refers to a type of forecast, such as persistence.
  (:pr:`310`) `Riley X. Brady`_.
- ``Comparison`` objects can now have aliases. (:pr:`310`) `Riley X. Brady`_.


climpred v1.2.1 (2020-01-07)
============================

Depreciated
-----------
- ``mad`` no longer a keyword for the median absolute error metric. Users should now
  use ``median_absolute_error``, which is identical to changes in ``xskillscore``
  version 0.0.10. (:pr:`283`) `Riley X. Brady`_
- ``pacc`` no longer a keyword for the p value associated with the Pearson
  product-moment correlation, since it is used by the correlation coefficient.
  (:pr:`283`) `Riley X. Brady`_
- ``msss`` no longer a keyword for the Murphy's MSSS, since it is reserved for the
  standard MSSS. (:pr:`283`) `Riley X. Brady`_

New Features
------------
- Metrics ``pearson_r_eff_p_value`` and ``spearman_r_eff_p_value`` account for
  autocorrelation in computing p values. (:pr:`283`) `Riley X. Brady`_
- Metric ``effective_sample_size`` computes number of independent samples between two
  time series being correlated. (:pr:`283`) `Riley X. Brady`_
- Added keywords for metrics: (:pr:`283`) `Riley X. Brady`_

    * ``'pval'`` for ``pearson_r_p_value``
    * ``['n_eff', 'eff_n']`` for ``effective_sample_size``
    * ``['p_pval_eff', 'pvalue_eff', 'pval_eff']`` for ``pearson_r_eff_p_value``
    * ``['spvalue', 'spval']`` for ``spearman_r_p_value``
    * ``['s_pval_eff', 'spvalue_eff', 'spval_eff']`` for ``spearman_r_eff_p_value``
    * ``'nev'`` for ``nmse``

Internals/Minor Fixes
---------------------
- ``climpred`` now requires ``xarray`` version 0.14.1 so that the ``drop_vars()``
  keyword used in our package does not throw an error. (:pr:`276`) `Riley X. Brady`_
- Update to ``xskillscore`` version 0.0.10 to fix errors in weighted metrics with
  pairwise NaNs. (:pr:`283`) `Riley X. Brady`_
- ``doc8`` added to ``pre-commit`` to have consistent formatting on ``.rst`` files.
  (:pr:`283`) `Riley X. Brady`_
- Remove ``proper`` attribute on ``Metric`` class since it isn't used anywhere.
  (:pr:`283`) `Riley X. Brady`_
- Add testing for effective p values. (:pr:`283`) `Riley X. Brady`_
- Add testing for whether metric aliases are repeated/overwrite each other.
  (:pr:`283`) `Riley X. Brady`_
- ``ppp`` changed to ``msess``, but keywords allow for ``ppp`` and ``msss`` still.
  (:pr:`283`) `Riley X. Brady`_

Documentation
-------------
- Expansion of `metrics documentation <metrics.html>`_ with much more
  detail on how metrics are computed, their keywords, references, min/max/perfect
  scores, etc. (:pr:`283`) `Riley X. Brady`_
- Update `terminology page <terminology.html>`_ with more information on metrics
  terminology. (:pr:`283`) `Riley X. Brady`_


climpred v1.2.0 (2019-12-17)
============================

Depreciated
-----------
- Abbreviation ``pval`` depreciated. Use ``p_pval`` for ``pearson_r_p_value`` instead.
  (:pr:`264`) `Aaron Spring`_.

New Features
------------
- Users can now pass a custom ``metric`` or ``comparison`` to compute functions.
  (:pr:`268`) `Aaron Spring`_.

    * See `user-defined-metrics <metrics.html#user-defined-metrics>`_ and
      `user-defined-comparisons <comparisons.html#user-defined-comparisons>`_.

- New deterministic metrics (see `metrics <metrics.html>`_). (:pr:`264`)
  `Aaron Spring`_.

    * Spearman ranked correlation (spearman_r_)
    * Spearman ranked correlation p-value (spearman_r_p_value_)
    * Mean Absolute Deviation (mad_)
    * Mean Absolute Percent Error (mape_)
    * Symmetric Mean Absolute Percent Error (smape_)

.. _spearman_r: metrics.html#spearman-anomaly-correlation-coefficient-sacc
.. _spearman_r_p_value: metrics.html#spearman-anomaly-correlation-coefficient-sacc
.. _mad: metrics.html#median-absolute-deviation-mad
.. _mape: metrics.html#mean-absolute-percentage-error-mape
.. _smape: metrics.html#symmetric-mean-absolute-percentage-error-smape

- Users can now apply arbitrary ``xarray`` methods to
  :py:class:`.HindcastEnsemble` and
  :py:class:`.PerfectModelEnsemble`. (:pr:`243`) `Riley X. Brady`_.

    * See the
      `Prediction Ensemble objects demo page <prediction-ensemble-object.html>`_.

- Add "getter" methods to :py:class:`.HindcastEnsemble` and
  :py:class:`.PerfectModelEnsemble` to retrieve ``xarray`` datasets
  from the objects. (:pr:`243`) `Riley X. Brady`_.

.. :: python

>>> hind = climpred.tutorial.load_dataset("CESM-DP-SST")
>>> ref = climpred.tutorial.load_dataset("ERSST")
>>> hindcast = climpred.HindcastEnsemble(hind)
>>> hindcast = hindcast.add_reference(ref, "ERSST")
>>> print(hindcast)
<climpred.HindcastEnsemble>
Initialized Ensemble:
    SST      (init, lead, member) float64 ...
ERSST:
    SST      (time) float32 ...
Uninitialized:
    None
>>> print(hindcast.get_initialized())
<xarray.Dataset>
Dimensions:  (init: 64, lead: 10, member: 10)
Coordinates:
* lead     (lead) int32 1 2 3 4 5 6 7 8 9 10
* member   (member) int32 1 2 3 4 5 6 7 8 9 10
* init     (init) float32 1954.0 1955.0 1956.0 1957.0 ... 2015.0 2016.0 2017.0
Data variables:
    SST      (init, lead, member) float64 ...
>>> print(hindcast.get_reference("ERSST"))
<xarray.Dataset>
Dimensions:  (time: 61)
Coordinates:
* time     (time) int64 1955 1956 1957 1958 1959 ... 2011 2012 2013 2014 2015
Data variables:
    SST      (time) float32 ...

- ``metric_kwargs`` can be passed to :py:class:`~climpred.metrics.Metric`.
  (:pr:`264`) `Aaron Spring`_.

    * See ``metric_kwargs`` under `metrics <metrics.html>`_.

Bug Fixes
---------
- :py:meth:`.HindcastEnsemble.compute_metric` doesn't drop coordinates
  from the initialized hindcast ensemble anymore. (:pr:`258`) `Aaron Spring`_.
- Metric ``uacc`` does not crash when ``ppp`` negative anymore. (:pr:`264`)
  `Aaron Spring`_.
- Update ``xskillscore`` to version 0.0.9 to fix all-NaN issue with ``pearson_r`` and
  ``pearson_r_p_value`` when there's missing data. (:pr:`269`) `Riley X. Brady`_.

Internals/Minor Fixes
---------------------
- Rewrote :py:func:`~climpred.stats.varweighted_mean_period` based on ``xrft``.
  Changed ``time_dim`` to ``dim``. Function no longer drops coordinates. (:pr:`258`)
  `Aaron Spring`_
- Add ``dim='time'`` in :py:func:`~climpred.stats.dpp`. (:pr:`258`) `Aaron Spring`_
- Comparisons ``m2m``, ``m2e`` rewritten to not stack dims into supervector because
  this is now done in ``xskillscore``. (:pr:`264`) `Aaron Spring`_
- Add ``tqdm`` progress bar to :py:func:`~climpred.bootstrap.bootstrap_compute`.
  (:pr:`244`) `Aaron Spring`_
- Remove inplace behavior for :py:class:`.HindcastEnsemble` and
  :py:class:`.PerfectModelEnsemble`. (:pr:`243`) `Riley X. Brady`_

    * See `demo page on prediction ensemble objects <prediction-ensemble-object.html>`_

- Added tests for chunking with ``dask``. (:pr:`258`) `Aaron Spring`_
- Fix test issues with esmpy 8.0 by forcing esmpy 7.1 (:pr:`269`). `Riley X. Brady`_
- Rewrote ``metrics`` and ``comparisons`` as classes to accomodate custom metrics and
  comparisons. (:pr:`268`) `Aaron Spring`_

    * See `user-defined-metrics <metrics.html#user-defined-metrics>`_ and
      `user-defined-comparisons <comparisons.html#user-defined-comparisons>`_.

Documentation
-------------
- Add examples notebook for
  `temporal and spatial smoothing <examples/smoothing.html>`_. (:pr:`244`)
  `Aaron Spring`_
- Add documentation for computing a metric over a
  `specified dimension <comparisons.html#compute-over-dimension>`_.
  (:pr:`244`) `Aaron Spring`_
- Update `API <api.html>`_ to be more organized with individual function/class pages.
  (:pr:`243`) `Riley X. Brady`_.
- Add `page <prediction-ensemble-object.html>`_ describing the
  :py:class:`.HindcastEnsemble` and
  :py:class:`.PerfectModelEnsemble` objects more clearly.
  (:pr:`243`) `Riley X. Brady`_
- Add page for `publications <publications.html>`_ and
  `helpful links <helpful-links.html>`_. (:pr:`270`) `Riley X. Brady`_.


climpred v1.1.0 (2019-09-23)
============================

Features
--------
- Write information about skill computation to netcdf attributes(:pr:`213`)
  `Aaron Spring`_
- Temporal and spatial smoothing module (:pr:`224`) `Aaron Spring`_
- Add metrics `brier_score`, `threshold_brier_score` and `crpss_es` (:pr:`232`)
  `Aaron Spring`_
- Allow `compute_hindcast` and `compute_perfect_model` to specify which dimension `dim`
  to calculate metric over (:pr:`232`) `Aaron Spring`_

Bug Fixes
---------
- Correct implementation of probabilistic metrics from `xskillscore` in
  `compute_perfect_model`, `bootstrap_perfect_model`, `compute_hindcast` and
  `bootstrap_hindcast`, now requires xskillscore>=0.05 (:pr:`232`) `Aaron Spring`_

Internals/Minor Fixes
---------------------
- Rename .stats.DPP to dpp (:pr:`232`) `Aaron Spring`_
- Add `matplotlib` as a main dependency so that a direct pip installation works
  (:pr:`211`) `Riley X. Brady`_.
- ``climpred`` is now installable from conda-forge (:pr:`212`) `Riley X. Brady`_.
- Fix erroneous descriptions of sample datasets (:pr:`226`) `Riley X. Brady`_.
- Benchmarking time and peak memory of compute functions with `asv` (:pr:`231`)
  `Aaron Spring`_

Documentation
-------------
- Add scope of package to docs for clarity for users and developers. (:pr:`235`)
  `Riley X. Brady`_.


climpred v1.0.1 (2019-07-04)
============================

Bug Fixes
---------
- Accomodate for lead-zero within the ``lead`` dimension (:pr:`196`) `Riley X. Brady`_.
- Fix issue with adding uninitialized ensemble to
  :py:class:`.HindcastEnsemble` object
  (:pr:`199`) `Riley X. Brady`_.
- Allow ``max_dof`` keyword to be passed to ``compute_metric`` and
  ``compute_persistence`` for :py:class:`.HindcastEnsemble`.
  (:pr:`199`) `Riley X. Brady`_.

Internals/Minor Fixes
---------------------
- Force ``xskillscore`` version 0.0.4 or higher to avoid ``ImportError``
  (:pr:`204`) `Riley X. Brady`_.
- Change ``max_dfs`` keyword to ``max_dof`` (:pr:`199`) `Riley X. Brady`_.
- Add tests for :py:class:`.HindcastEnsemble` and
  ``PerfectModelEnsemble``. (:pr:`199`) `Riley X. Brady`_


climpred v1.0.0 (2019-07-03)
============================

``climpred`` v1.0.0 represents the first stable release of the package. It includes
:py:class:`.HindcastEnsemble` and ``PerfectModelEnsemble`` objects to
perform analysis with.
It offers a suite of deterministic and probabilistic metrics that are optimized to be
run on single time series or grids of data (e.g., lat, lon, and depth). Currently,
``climpred`` only supports annual forecasts.

Features
--------
- Bootstrap prediction skill based on resampling with replacement consistently in
  ``ReferenceEnsemble`` and ``PerfectModelEnsemble``. (:pr:`128`) `Aaron Spring`_
- Consistent bootstrap function for ``climpred.stats`` functions via ``bootstrap_func``
  wrapper. (:pr:`167`) `Aaron Spring`_
- many more metrics: ``_msss_murphy``, ``_less`` and probabilistic ``_crps``,
  ``_crpss`` (:pr:`128`) `Aaron Spring`_

Bug Fixes
---------
- ``compute_uninitialized`` now trims input data to the same time window.
  (:pr:`193`) `Riley X. Brady`_
- ``rm_poly`` now properly interpolates/fills NaNs. (:pr:`192`) `Riley X. Brady`_

Internals/Minor Fixes
---------------------
- The ``climpred`` version can be printed. (:pr:`195`) `Riley X. Brady`_
- Constants are made elegant and pushed to a separate module. (:pr:`184`)
  `Andrew Huang`_
- Checks are consolidated to their own module. (:pr:`173`) `Andrew Huang`_

Documentation
-------------
- Documentation built extensively in multiple PRs.


climpred v0.3 (2019-04-27)
==========================

``climpred`` v0.3 really represents the entire development phase leading up to the
version 1 release. This was done in collaboration between `Riley X. Brady`_,
`Aaron Spring`_, and `Andrew Huang`_. Future releases will have less additions.

Features
--------
- Introduces object-oriented system to ``climpred``, with classes
  ``ReferenceEnsemble`` and ``PerfectModelEnsemble``. (:pr:`86`) `Riley X. Brady`_
- Expands bootstrapping module for perfect-module configurations. (:pr:`78`, :pr:`87`)
  `Aaron Spring`_
- Adds functions for computing Relative Entropy (:pr:`73`) `Aaron Spring`_
- Sets more intelligible dimension expectations for ``climpred``
  (:pr:`98`, :pr:`105`) `Riley X. Brady`_ and `Aaron Spring`_:

    -   ``init``:  initialization dates for the prediction ensemble
    -   ``lead``:  retrospective forecasts from prediction ensemble;
        returned dimension for prediction calculations
    -   ``time``:  time dimension for control runs, references, etc.
    -   ``member``:  ensemble member dimension.
- Updates ``open_dataset`` to display available dataset names when no argument is
  passed. (:pr:`123`) `Riley X. Brady`_
- Change ``ReferenceEnsemble`` to :py:class:`.HindcastEnsemble`.
  (:pr:`124`) `Riley X. Brady`_
- Add probabilistic metrics to ``climpred``. (:pr:`128`) `Aaron Spring`_
- Consolidate separate perfect-model and hindcast functions into singular functions
  (:pr:`128`) `Aaron Spring`_
- Add option to pass proxy through to ``open_dataset`` for firewalled networks.
  (:pr:`138`) `Riley X. Brady`_

Bug Fixes
---------
- ``xr_rm_poly`` can now operate on Datasets and with multiple variables.
  It also interpolates across NaNs in time series. (:pr:`94`) `Andrew Huang`_
- Travis CI, ``treon``, and ``pytest`` all run for automated testing of new features.
  (:pr:`98`, :pr:`105`, :pr:`106`) `Riley X. Brady`_ and `Aaron Spring`_
- Clean up ``check_xarray`` decorators and make sure that they work. (:pr:`142`)
  `Andrew Huang`_
- Ensures that ``help()`` returns proper docstring even with decorators.
  (:pr:`149`) `Andrew Huang`_
- Fixes bootstrap so p values are correct. (:pr:`170`) `Aaron Spring`_

Internals/Minor Fixes
---------------------
- Adds unit testing for all perfect-model comparisons. (:pr:`107`) `Aaron Spring`_
- Updates CESM-LE uninitialized ensemble sample data to have 34 members.
  (:pr:`113`) `Riley X. Brady`_
- Adds MPI-ESM hindcast, historical, and assimilation sample data.
  (:pr:`119`) `Aaron Spring`_
- Replaces ``check_xarray`` with a decorator for checking that input arguments are
  xarray objects. (:pr:`120`) `Andrew Huang`_
- Add custom exceptions for clearer error reporting. (:pr:`139`) `Riley X. Brady`_
- Remove "xr" prefix from stats module. (:pr:`144`) `Riley X. Brady`_
- Add codecoverage for testing. (:pr:`152`) `Riley X. Brady`_
- Update exception messages for more pretty error reporting. (:pr:`156`) `Andrew Huang`_
- Add ``pre-commit`` and ``flake8``/``black`` check in CI. (:pr:`163`) `Riley X. Brady`_
- Change ``loadutils`` module to ``tutorial`` and ``open_dataset`` to
  ``load_dataset``. (:pr:`164`) `Riley X. Brady`_
- Remove predictability horizon function to revisit for v2. (:pr:`165`)
  `Riley X. Brady`_
- Increase code coverage through more testing. (:pr:`167`) `Aaron Spring`_
- Consolidates checks and constants into modules. (:pr:`173`) `Andrew Huang`_


climpred v0.2 (2019-01-11)
==========================

Name changed to ``climpred``, developed enough for basic decadal prediction tasks on a perfect-model ensemble and reference-based ensemble.


climpred v0.1 (2018-12-20)
==========================

Collaboration between Riley Brady and Aaron Spring begins.

.. _`Aaron Spring`: https://github.com/aaronspring
.. _`alibb007`: https://github.com/alibb007
.. _`Anderson Banihirwe`: https://github.com/andersy005
.. _`Andrew Huang`: https://github.com/ahuang11
.. _`Anish Pentyala`: https://github.com/anishpentyala
.. _`Dougie Squire`: https://github.com/dougiesquire
.. _`Kathy Pegion`: https://github.com/kpegion
.. _`klemmeri`: https://github.com/klemmeri
.. _`Mathias Hauser`: https://github.com/mathause
.. _`Ray Bell`: https://github.com/raybellwaves
.. _`Riley X. Brady`: https://github.com/bradyrx
.. _`Roman Claudiu`: https://github.com/RClaudiuM
.. _`Trevor Gamblin`: https://github.com/threexc
.. _`Trevor James Smith`: https://github.com/Zeitsperre
