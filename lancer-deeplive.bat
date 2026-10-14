@echo off
cd /d "%~dp0"
rem Intel OpenMP (torch) : sans ces variables, ~13 threads tournent a vide a 100% CPU
rem (attente active 200 ms apres chaque calcul, relance a chaque image du live).
rem Doivent etre definies AVANT le lancement de Python (sans effet depuis le code).
set KMP_BLOCKTIME=0
set OMP_WAIT_POLICY=PASSIVE
set OMP_NUM_THREADS=6
venv\Scripts\python.exe run.py --execution-provider cuda
pause
