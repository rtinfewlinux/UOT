# Paper_UOT

```
uot.py               reference implementation in pure Python (interactive demo: python uot.py)
experiments/
  config.py          seeds, sizes and parameters of every experiment
  data.py            instance families A, B1, B2, C1, C2, D
  solvers.py         Algorithm 1 (NumPy), minorant optimization, plan recovery
  baselines.py       Clarabel, POT (MM, L-BFGS-B, Sinkhorn)
  run.py             runs the experiments, writes results/Exx.jsonl, resumes after interruption
  summarize.py       statistics, LaTeX tables, PDF figures, macros.tex
data/                put USA-road-d.NY.gr.gz here
results/             raw results and results/summary/
paper/               manuscript source
```

Setup and smoke test:

```
pip install -r requirements.txt
python -m experiments.run --quick --jobs 2
python -m experiments.summarize --quick
```

Full run (30 seeds, about 18 hours): `run_all.bat`, or

```
python -m experiments.run --exp E1,E2s,E7,E3a,E6 --jobs 8
python -m experiments.run --exp E3b --jobs 6
python -m experiments.run --exp E2,E4 --jobs 4
python -m experiments.summarize
```

Every instance is generated from `SeedSequence([seed, family, n, parameter])`, so any run can be reproduced exactly.
