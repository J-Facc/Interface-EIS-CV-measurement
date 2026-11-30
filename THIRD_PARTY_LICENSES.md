# Third-party licenses

## bayes-drt2

`drt/bayes_drt2/` is a copy of [bayes-drt2](https://github.com/jdhuang-csm/bayes-drt2)
(Jake Huang, Colorado School of Mines) — hierarchical Bayesian inversion of
electrochemical impedance data (DRT) — taken from an **identified** git clone: commit
`99d5b603d98469a6382ddde5210a1bfdc0d76b3d` (branch `main`, cloned 2026-09-30), with two
documented patches (numpy ≥ 2.4 compatibility; `adapt_delta` exposed in `Inverter.fit`).
It is one of the two DRT engines of the app: `drt/engine_bayes.py` (behind the façade
`drt/engine.py`) wraps `drt.bayes_drt2.inversion.Inverter`
(HMC `mode='sample'` and MAP `mode='optimize'`). Provenance, diffs and full license text:
`drt/PROVENANCE.md`.

The former unidentified vendoring (`vendor/bayes_drt2/`) and its wrapper
`fits/drt_fit.py` were removed at step 5 of the refactoring (see `drt/PROVENANCE.md`
for the comparison between both copies).

License: BSD 3-clause — see `drt/bayes_drt2/LICENSE`.

## hybrid-drt

`drt/third_party/hybdrt/` is a copy of [hybrid-drt](https://github.com/jdhuang-csm/hybrid-drt)
(Jake Huang, Colorado School of Mines) — hierarchical Bayesian DRT, PFRT and dual
regression-classification fit — taken from an identified git clone: commit
`e01dba1bf5f02fa6b63c82169c0652a5a695344d` (cloned 2026-11-30), without the unused
`mapping/stan_utils.py` and `mapping/stan_models/`, and with one cosmetic patch (raw string in
`models/elements.py`). It is the second DRT engine of the app: `drt/engine_hybdrt.py` wraps
`hybdrt.models.DRT`. Provenance and patch: `drt/PROVENANCE.md` §6.

License: BSD 3-clause, Copyright (C) 2023, Jake Huang — see `drt/third_party/hybdrt/LICENSE`.

## mittag-leffler (`mitlef`)

`drt/third_party/mitlef/` is a copy of [mittag-leffler](https://github.com/jdhuang-csm/mittag-leffler)
(Python implementation of the Mittag-Leffler function, a dependency of hybrid-drt), commit
`6e875fa3e124d25420fd791e4e742d67599d94a7` (cloned 2026-11-30), unmodified.

License: BSD 3-clause, Copyright (c) 2017, Konrad Hinsen — see `drt/third_party/mitlef/LICENSE`.

