"""Plain-language results. Every sentence is worded from the saved numbers it describes."""

import numpy as np

NAMES = {"DL": "Line", "SC": "Ring", "CJ": "Ring with shortcuts", "Random": "Random"}
THE = {
    "DL": "the line",
    "SC": "the ring",
    "CJ": "the ring with shortcuts",
    "Random": "the random network",
}


CHAOS = (
    "This signal follows a rule that multiplies values together, which a weighted sum cannot copy. "
    "The units in a network bend their input, so a readout can combine them to imitate such rules."
)
# Keyed by the generator's name: plain name, description, and why the results look as they do.
SIGNALS = {
    "Mackey–Glass": (
        "Almost regular",
        "It looks as if it repeats, but it never quite does. It is **chaotic**: tiny differences "
        "grow over time. (The Mackey–Glass equation, first used to model blood cells.)",
        CHAOS,
    ),
    "Lorenz": (
        "Butterfly chaos",
        "It swings around one side, then flips to the other without warning. "
        "(The Lorenz equations, a simplified model of moving air, and the source of the famous "
        "butterfly picture.)",
        CHAOS + " Far ahead, tiny errors have grown so much that every method gets worse.",
    ),
    "Rössler": (
        "Spiral chaos",
        "It winds outwards in a steady rhythm, then folds back in. Its beat is regular, but the "
        "size of each swing is chaotic. (The Rössler equations.)",
        CHAOS,
    ),
    "Noisy sine": (
        "Noisy rhythm",
        "Two smooth waves added together, with a little random noise on top. There is no chaos.",
        "Smooth waves can be continued exactly by a weighted sum of their past values, which is "
        "just what the simple formula is. The noise on top cannot be predicted by anyone, so a "
        "network has nothing extra to find.",
    ),
    "NARMA10": (
        "Mostly chance",
        "Each value depends on the last ten, and on random numbers that we keep hidden. "
        "(Known as NARMA10. It is usually set with those numbers visible, which is much easier.)",
        "The signal is pushed around by random numbers that no method gets to see. The further "
        "ahead we look, the more of those hidden numbers matter, whatever the wiring.",
    ),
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


def percent(value):
    return f"{value:.3%}" if value < 0.001 else f"{value:.2%}" if value < 0.01 else f"{value:.1%}"


def prediction_sentence(kind, horizon, errors):
    """Describe one signal and horizon. `errors[method]` lists repeats in the same order."""
    median = {k: float(np.median(v)) for k, v in errors.items() if k in (*NAMES, "Linear")}
    ahead = "1 step ahead" if horizon == 1 else f"{horizon} steps ahead"
    lowest = min(median.values())
    if lowest > 0.9:
        return (
            f"**{upper(ahead)}, nothing works.** Every method does about as badly as always "
            "guessing the average."
        )
    if lowest > 0.6:
        return (
            f"**{upper(ahead)}, every method struggles.** Even the best error is "
            f"{percent(lowest)}, where always guessing the average scores about 100%."
        )
    first, second = sorted(NAMES, key=median.get)[:2]
    if median["Linear"] <= median[first]:
        simple, network = percent(median["Linear"]), percent(median[kind])
        compared = (
            f"about the same as {THE[kind]}"
            if simple == network
            else f"against {network} for {THE[kind]}"
        )
        return (
            f"**{upper(ahead)}, you don’t need a network.** The simple formula’s error is "
            f"{simple}, {compared}. None of the four does better."
        )
    text = (
        f"**{upper(ahead)}, the network earns its place.** The simple formula’s error is "
        f"{median['Linear'] / median[kind]:.1f} times that of {THE[kind]}. "
    )
    if max(median.values()) < 0.001:
        text += "But every error is tiny, so this is an easy test. "
    # Call a winner only if it wins at least 15 of the 20 paired repeats.
    wins = np.mean(np.less(errors[first], errors[second]))
    if wins < 0.75:
        return text + f"{upper(THE[first])} and {THE[second]} are too close to call."
    if first == kind:
        return text + f"{upper(THE[kind])} does best of the four."
    return text + (
        f"{upper(THE[first])} does best: an error of {percent(median[first])}, "
        f"against {percent(median[kind])}."
    )
