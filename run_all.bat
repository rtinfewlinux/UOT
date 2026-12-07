@echo off
rem runs all experiments in the order given in KE_HOACH.md
cd /d %~dp0
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
python -m experiments.run --exp E1,E2s,E7,E3a,E6 --jobs 8
python -m experiments.run --exp E3b --jobs 6
python -m experiments.run --exp E2,E4 --jobs 4
python -m experiments.summarize
pause

