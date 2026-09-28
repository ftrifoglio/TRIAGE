"""
Hyperparameter search maximising a secondary metric under a constraint on the primary.

With `D` search axes, the budget is `30 + 15D` trials: the seed trials, if any, then
`max(20, 10D)` random trials, then TPE.

A trial scores its best admissible secondary value, or -1 if it has no admissible
checkpoint. Admissibility is relative to a running max of the primary. When the
admissibility floor rises, all previous trials are rescored before the next one.

Requires the `search` extra.
"""

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import optuna
from optuna.distributions import (
    BaseDistribution,
    CategoricalDistribution,
    FloatDistribution,
    IntDistribution,
)

INADMISSIBLE = -1.0

# Maps a trial's parameters and the current admissibility floor to its checkpoints, each
# with `epoch`, `selected_metric`, `selected_value`, `primary_metric` and
# `primary_value` keys, and any extra fields to record for the trial in `search.json`.
Evaluate = Callable[[dict[str, Any], float], tuple[list[dict], dict[str, Any]]]


def parse_space(specs: list[str]) -> dict[str, BaseDistribution]:
    """
    Parse search space specifications.

    Parameters
    ----------
    specs : list[str]
        One specification per search axis: `key=float:lo:hi[:log]`,
        `key=int:lo:hi[:log]` or `key=cat:a,b,...`.

    Returns
    -------
    dict[str, BaseDistribution]
        Mapping from parameter name to its Optuna distribution.

    """
    space: dict[str, BaseDistribution] = {}
    for spec in specs:
        key, rhs = spec.split("=", 1)
        kind, *args = rhs.split(":")
        if kind == "cat":
            space[key] = CategoricalDistribution(args[0].split(","))
        elif kind == "int":
            space[key] = IntDistribution(
                int(args[0]), int(args[1]), log=args[2:] == ["log"]
            )
        elif kind == "float":
            space[key] = FloatDistribution(
                float(args[0]), float(args[1]), log=args[2:] == ["log"]
            )
        else:
            raise ValueError(f"unknown axis kind {kind!r} in {spec!r}")
    return space


def parse_seed_trial(spec: str, space: dict[str, BaseDistribution]) -> dict[str, Any]:
    """
    Parse a seed trial specification.

    Parameters
    ----------
    spec : str
        Comma-separated `key=value` pairs, one for each search axis.
    space : dict[str, BaseDistribution]
        Search space.

    Returns
    -------
    dict[str, Any]
        Mapping from parameter name to its value.

    """
    raw = dict(item.split("=", 1) for item in spec.split(","))
    if raw.keys() != space.keys():
        raise ValueError(f"seed trial {spec!r} must set exactly {sorted(space)}")
    cast = {FloatDistribution: float, IntDistribution: int}
    params: dict[str, Any] = {
        k: cast.get(type(space[k]), str)(v) for k, v in raw.items()
    }
    for key, value in params.items():
        dist = space[key]
        if isinstance(dist, CategoricalDistribution):
            valid = value in dist.choices
        else:
            assert isinstance(dist, (FloatDistribution, IntDistribution))
            valid = dist.low <= value <= dist.high
        if not valid:
            raise ValueError(f"seed trial {spec!r} sets {key!r} outside {dist}")
    return params


def run_search(
    evaluate: Evaluate,
    space: dict[str, BaseDistribution],
    seed_trials: list[dict[str, Any]],
    delta: float,
    seed: int,
    out_dir: Path,
) -> None:
    """
    Run the search and write the selected operating point to `search.json`.

    Parameters
    ----------
    evaluate : Evaluate
        Function that evaluates a trial.
    space : dict[str, BaseDistribution]
        Search space.
    seed_trials : list[dict[str, Any]]
        Configurations evaluated before any sampling.
    delta : float
        Fraction of the running max on the primary metric. It sets the admissibility
        floor before every new trial.
    seed : int
        Sampler seed.
    out_dir : Path
        Directory `search.json` is written to.

    """
    n_trials = 30 + 15 * len(space)
    n_random = max(20, 10 * len(space))
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=seed, n_startup_trials=len(seed_trials) + n_random
        ),
    )
    r_bar = -math.inf
    for i in range(n_trials):
        if i < len(seed_trials):
            study.enqueue_trial(seed_trials[i])
        trial = study.ask(space)
        checkpoints, extra = evaluate(trial.params, (1.0 - delta) * r_bar)
        trial.set_user_attr("checkpoints", checkpoints)
        trial.set_user_attr("extra", extra)
        peak = max(c["primary_value"] for c in checkpoints)
        value = _score(checkpoints, (1.0 - delta) * max(r_bar, peak))
        study.tell(trial, value)
        print(
            f"trial {i + 1}/{n_trials} {trial.params} peak={peak:.5f} "
            f"score={value:.5f}",
            flush=True,
        )
        if peak > r_bar:
            r_bar = peak
            study = _rescore(study, (1.0 - delta) * r_bar)

    constraint = (1.0 - delta) * r_bar
    admissible: list[dict[str, Any]] = [
        {"trial": t.number, "params": t.params, **t.user_attrs["extra"], **c}
        for t in study.trials
        for c in t.user_attrs["checkpoints"]
        if c["primary_value"] >= constraint
    ]
    selected = max(admissible, key=lambda c: c["selected_value"])
    summary = {
        "selected": selected,
        "trials": [
            {
                "number": t.number,
                "params": t.params,
                "value": t.value,
                **t.user_attrs["extra"],
            }
            for t in study.trials
        ],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "search.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"selected: {json.dumps(selected, indent=2)}")


def _score(checkpoints: list[dict], floor: float) -> float:
    """
    Return the best admissible secondary value of a trial.

    Parameters
    ----------
    checkpoints : list[dict]
        The trial's checkpoints.
    floor : float
        Lowest admissible primary value.

    Returns
    -------
    float
        Best admissible secondary value, or -1 if no checkpoint is admissible.

    """
    return max(
        (c["selected_value"] for c in checkpoints if c["primary_value"] >= floor),
        default=INADMISSIBLE,
    )


def _rescore(study: optuna.Study, floor: float) -> optuna.Study:
    """
    Copy a study, rescoring its trials under a new floor.

    Parameters
    ----------
    study : optuna.Study
        Study to copy.
    floor : float
        Lowest admissible primary value.

    Returns
    -------
    optuna.Study
        New study with the rescored trials.

    """
    # The sampler is carried over so that its random stream continues. A new sampler
    # with the same seed would repeat earlier draws.
    new = optuna.create_study(direction="maximize", sampler=study.sampler)
    for t in study.trials:
        new.add_trial(
            optuna.trial.create_trial(
                params=t.params,
                distributions=t.distributions,
                value=_score(t.user_attrs["checkpoints"], floor),
                user_attrs=t.user_attrs,
            )
        )
    return new
