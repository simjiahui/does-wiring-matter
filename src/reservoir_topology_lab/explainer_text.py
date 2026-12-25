"""Plain-language results. Every sentence is worded from the saved numbers it describes."""

import numpy as np

NAMES = {"DL": "Line", "SC": "Ring", "CJ": "Ring with shortcuts", "Random": "Random"}
THE = {
    "DL": "the line",
    "SC": "the ring",
    "CJ": "the ring with shortcuts",
    "Random": "the random network",
}


def upper(text):
    return text[0].upper() + text[1:]


def memory_totals(curves):
    return {k: float(np.sum(v, axis=1).mean()) for k, v in curves.items()}


def recall_sentence(kind, after, share):
    steps = "1 step" if after == 1 else f"{after} steps"
    if share > 0.95:
        verdict = "almost perfectly. The dots sit close to the ends of the columns"
    elif share > 0.6:
        verdict = "well, with small misses"
    elif share > 0.2:
        verdict = "only roughly. Many dots miss their columns"
    else:
        verdict = "hardly at all. The dots bunch around zero, which is just a safe guess"
    return f"**After {steps}, {THE[kind]} recalls the numbers {verdict}.**"


def memory_sentence(kind, totals):
    score = {k: f"{v:.0f}" for k, v in totals.items()}
    others = {k: v for k, v in totals.items() if k != kind}
    if all(totals[kind] > v for v in others.values()):
        second = max(others, key=others.get)
        gap = totals[kind] - totals[second]
        close = ", though only just ahead of" if gap < 1 else ", ahead of"
        return f"**{upper(THE[kind])} remembers longest here**{close} {THE[second]}."
    best = max(totals, key=totals.get)
    if kind == "CJ":
        return (
            f"**Adding shortcuts makes the ring forget sooner.** Its score drops from "
            f"{score['SC']} to {score['CJ']}."
        )
    if totals[best] - totals[kind] < 0.12 * totals[best]:
        return f"**{upper(THE[kind])} remembers almost as long as {THE[best]}.**"
    return (
        f"**{upper(THE[kind])} forgets sooner than {THE[best]}.** "
        f"It scores {score[kind]}, against {score[best]}."
    )


def prediction_sentence(kind, horizon, errors):
    median = {k: float(np.median(v)) for k, v in errors.items()}
    if horizon == 1:
        return (
            "**One step ahead, you don’t need a network.** A simple formula does at least as well "
            "as all four, so an impressive one-step score says very little."
        )
    ratio = median["Linear"] / median[kind]
    text = f"**{horizon} steps ahead, the network earns its place.** "
    text += f"The simple formula’s error is {ratio:.1f} times that of {THE[kind]}. "
    networks = {k: median[k] for k in NAMES}
    best = min(networks, key=networks.get)
    if best == kind:
        return text + f"{upper(THE[kind])} does best of the four."
    return text + (
        f"{upper(THE[best])} does best: an error of {median[best]:.1%}, against {median[kind]:.1%}."
    )
