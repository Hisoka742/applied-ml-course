"""Looking inside Dawid-Skene decisions and comparing them with the majority vote.

The Dawid-Skene posterior of a task factorizes as

    P(z = k | answers) ∝ rho_k * prod_i pi_i[k, y_i],

so the decision is fully explained by the class prior ``rho`` and by one column
of the confusion matrix of every worker who labelled the task: the probability
of the answer the worker actually gave under every possible true class.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from crowd.aggregation import DawidSkeneResult, vote_scores


def _task_answers(labels: pd.DataFrame, task: int) -> pd.DataFrame:
    answers = labels.loc[labels["task"] == task, ["worker", "label"]]
    if answers.empty:
        raise ValueError(f"Task {task} has no labels.")
    return answers


def _answer_likelihoods(answers: pd.DataFrame, result: DawidSkeneResult) -> np.ndarray:
    """``P(answer of worker i | true class k)``, shape ``(n_answers, n_classes)``."""
    worker_codes = result.workers.get_indexer(answers["worker"])
    if (worker_codes < 0).any():
        raise ValueError("Some workers of the task are unknown to the fitted model.")
    return result.confusions[worker_codes, :, answers["label"].to_numpy()]


def compare_with_majority(
    labels: pd.DataFrame,
    majority: pd.Series,
    result: DawidSkeneResult,
    true_labels: pd.Series,
) -> pd.DataFrame:
    """Tasks from ``true_labels`` on which majority vote and Dawid-Skene disagree.

    ``majority_kind`` is ``unique`` when one class has strictly more votes than
    the others and ``tie`` when majority vote had to break a tie at random.
    The log posterior odds of the Dawid-Skene answer against the majority answer
    are split into the part coming from the class prior and the part coming from
    the workers' answers (``ds_log_odds = prior_log_odds + answers_log_odds``).
    """
    n_classes = len(result.class_prior)
    tasks = true_labels.index
    votes = vote_scores(labels, n_classes).reindex(tasks)
    mv = majority.reindex(tasks).to_numpy()
    ds = result.labels.reindex(tasks).to_numpy()
    posteriors = result.posteriors.reindex(tasks).to_numpy()
    rows = np.arange(len(tasks))

    n_top = votes.eq(votes.max(axis=1), axis=0).sum(axis=1).to_numpy()
    ds_log_odds = np.log(posteriors[rows, ds]) - np.log(posteriors[rows, mv])
    prior_log_odds = np.log(result.class_prior[ds]) - np.log(result.class_prior[mv])
    # Vote pattern such as "3-2" or "2-1-1": sorted class vote counts without zeros.
    patterns = ["-".join(str(int(c)) for c in sorted(row, reverse=True) if c > 0) for row in votes.to_numpy()]

    table = pd.DataFrame(
        {
            "vote_pattern": patterns,
            "majority_kind": np.where(n_top > 1, "tie", "unique"),
            "mv_label": mv,
            "ds_label": ds,
            "true_label": true_labels.to_numpy(),
            "ds_posterior": posteriors[rows, ds],
            "ds_log_odds": ds_log_odds,
            "prior_log_odds": prior_log_odds,
            "answers_log_odds": ds_log_odds - prior_log_odds,
        },
        index=tasks.rename("task"),
    )
    table["mv_correct"] = table["mv_label"] == table["true_label"]
    table["ds_correct"] = table["ds_label"] == table["true_label"]
    return table[table["mv_label"] != table["ds_label"]]


def disagreement_summary(disagreements: pd.DataFrame, by: str | pd.Series = "majority_kind") -> pd.DataFrame:
    """Number of disagreements and accuracy of both methods on them, per group and in total.

    ``by`` is a column of ``disagreements`` or a Series of groups indexed by task.
    """
    outcome = pd.DataFrame(
        {
            "MV accuracy": disagreements["mv_correct"],
            "DS accuracy": disagreements["ds_correct"],
            "both wrong": ~(disagreements["mv_correct"] | disagreements["ds_correct"]),
        }
    )
    groups = disagreements[by] if isinstance(by, str) else by.reindex(disagreements.index)
    grouped = outcome.groupby(groups, observed=True)
    summary = grouped.mean()
    summary.insert(0, "n_tasks", grouped.size())
    # String labels let the total row be appended to a categorical (e.g. binned) index too.
    summary.index = summary.index.astype(str)
    summary.loc["all"] = [len(outcome), *outcome.mean()]
    return summary.astype({"n_tasks": int})


def task_evidence(
    labels: pd.DataFrame, result: DawidSkeneResult, task: int, class_names: Sequence[str]
) -> pd.DataFrame:
    """Every answer to ``task`` with the model's view of the worker who gave it.

    ``P(answer | <class>)`` columns are the column of the worker's estimated
    confusion matrix that corresponds to the given answer; they are the only
    worker parameters that enter the posterior of this task.
    """
    answers = _task_answers(labels, task)
    likelihoods = _answer_likelihoods(answers, result)
    evidence = pd.DataFrame(
        {
            "answer": [class_names[label] for label in answers["label"]],
            "DS accuracy": result.worker_accuracy.reindex(answers["worker"]).to_numpy(),
        },
        index=pd.Index(answers["worker"].to_numpy(), name="worker"),
    )
    for k, name in enumerate(class_names):
        evidence[f"P(answer | {name})"] = likelihoods[:, k]
    return evidence


def task_posterior(
    labels: pd.DataFrame, result: DawidSkeneResult, task: int, class_names: Sequence[str]
) -> pd.DataFrame:
    """Class prior, normalized likelihood of all answers and the resulting posterior of ``task``."""
    log_likelihood = np.log(_answer_likelihoods(_task_answers(labels, task), result)).sum(axis=0)
    likelihood = np.exp(log_likelihood - log_likelihood.max())
    return pd.DataFrame(
        [result.class_prior, likelihood / likelihood.sum(), result.posteriors.loc[task].to_numpy()],
        index=["class prior", "likelihood of answers (normalized)", "posterior"],
        columns=list(class_names),
    )
