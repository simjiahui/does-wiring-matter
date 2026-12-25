# Does wiring matter?

A reservoir computer learns from signals using a network that never changes. Only a
simple readout at the end is trained. So does it matter how the network is connected?

This interactive explainer lets you pick a wiring, send a pulse through it, and see
what it remembers and how well it predicts.

**[Try the app](https://does-wiring-matter.streamlit.app/)**

![The explainer: pick a wiring, then compare memory and prediction](examples/results/explainer.png)

## The short answer

Yes, but the best wiring depends on the job and the signal.

**Remembering.** With 60 units and matched feedback, the ring scores 33.9 out of 40, the
line 31.1, the random network 22.1 and the ring with shortcuts 13.1. The ring beat the
random network in all 36 combinations of size, feedback and input strength we tried.

**Predicting 10 steps ahead.** Typical error; 100% is no better than guessing the average:

| Signal | Simple formula | Line | Ring | Ring with shortcuts | Random |
|---|---:|---:|---:|---:|---:|
| Almost regular (Mackey–Glass, chaotic) | 29.7% | 10.2% | 10.1% | 13.6% | **4.1%** |
| Butterfly chaos (Lorenz) | 29.7% | 4.8% | 4.7% | 2.8% | **1.7%** |
| Spiral chaos (Rössler) | 26.7% | 2.1% | 2.6% | **1.2%** | 1.5% |
| Noisy rhythm (two waves plus noise) | **6.0%** | 7.0% | 7.5% | 6.7% | 7.7% |
| Mostly chance (NARMA10, hidden input) | 93.1% | 93.2% | 93.4% | 93.9% | 93.0% |

- **Chaotic signals:** from 5 steps ahead, the random network or the ring with shortcuts
  does best, and every network beats the simple formula.
- **Noisy rhythm:** the simple formula beats every network.
- **Mostly chance:** nothing works.

This is a teaching demo, not a benchmark. The signals are made from equations, and the
prediction test uses one network size. The exact protocol is in
[Mathematics](docs/MATHEMATICS.md#explainer-study-and-matched-comparisons).

## Run it

Requires Python 3.12.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

## Advanced lab

The second page is a full workbench: ten rule-based wirings plus a random network, five
datasets, state dynamics, free-running forecasts, comparisons, and downloads of the data
and figures. The wirings follow F. Martinuzzi (2025), *Minimal deterministic echo state
networks outperform random reservoirs in learning chaotic dynamics*, Chaos 35, 091108
([DOI](https://doi.org/10.1063/5.0288751), [arXiv](https://arxiv.org/abs/2507.06050)).

It is an independent implementation, **not a reproduction of the paper's results**. In
particular, free-running forecasts in the lab's paper mode can fail quickly. See the
[implementation audit](docs/IMPLEMENTATION_AUDIT.md) for every known difference.

## Reproduce and test

```sh
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/python examples/run_explainer_study.py   # numbers on the explainer page
.venv/bin/python examples/run_benchmarks.py        # 55 lab demonstrations
.venv/bin/python -m pytest -q
```

The 55 lab demonstrations use one shared connection weight, so feedback differs between
wirings. Don't read them as a ranking; use the explainer study or the lab's matched
comparison. `examples/browser_check.py` tests the running app in Chromium.

## License

MIT, by [Jia Hui Sim](https://simjiahui.github.io/). See [CITATION.cff](CITATION.cff)
to cite this software and [third-party credits](docs/THIRD_PARTY.md).
