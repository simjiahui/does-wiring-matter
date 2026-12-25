# Does wiring matter?

A reservoir computer learns from signals using a network that never changes. Only a
simple readout at the end is trained. So does it matter how the network is connected?

This interactive explainer lets you pick a wiring, send a pulse through it, and see
what it remembers and how well it predicts.

**[Try the app](https://does-wiring-matter.streamlit.app/)**

![The explainer: pick a wiring, then compare memory and prediction](examples/results/explainer.png)

## The short answer

Yes, but there is no single best wiring. With feedback strength matched:

| Network of 60 units | Memory score (of 40) | Error predicting 20 steps ahead |
|---|---:|---:|
| Ring | 33.9 | 4.7% |
| Line | 31.1 | 4.5% |
| Random | 22.1 | 1.8% |
| Ring with shortcuts | 13.1 | 5.5% |
| Linear method, no network | – | 37.7% |

- **A simple ring remembers more than a random network.** This held in all 36
  combinations of network size, feedback and input strength tested.
- **The random network predicts this chaotic signal better,** in all 20 repeats.
- **One step ahead, no network is needed.** A linear method does at least as well.

This is a teaching demo, not a benchmark. The prediction test uses one signal
(Mackey–Glass) and one network size. The exact protocol is in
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
