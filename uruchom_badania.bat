@echo off
rem =====================================================================
rem  Seria eksperymentow PPO vs NEAT (fizyka v2) - uruchomienie lokalne.
rem  1) tworzy srodowisko Pythona .venv w tym folderze (tylko za pierwszym razem),
rem  2) instaluje biblioteki, jesli ich brakuje (PyTorch CPU, Stable-Baselines3, neat-python...),
rem  3) ROWNOLEGLE: seria A (nominalna przyczepnosc -> experiments\v2)
rem                i seria B (losowa przyczepnosc x0.5-1.0 -> experiments\v2_mu), po 5 ziaren.
rem  Postep: STATUS_BADAN.txt, log_seria_A.txt, log_seria_B.txt, logi w experiments\*\logs.
rem  Gotowe treningi sa pomijane (--resume), wiec po przerwaniu mozna uruchomic ponownie.
rem =====================================================================
chcp 65001 > nul
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set SDL_VIDEODRIVER=dummy

echo [1/3] Srodowisko Python (.venv)...
if not exist ".venv\Scripts\python.exe" (
    py -3.10 -m venv .venv 2> nul || python -m venv .venv
)
if not exist ".venv\Scripts\python.exe" (
    echo BLAD: nie udalo sie utworzyc srodowiska Python. > STATUS_BADAN.txt
    echo Nie znaleziono Pythona. & pause & exit /b 1
)
call ".venv\Scripts\activate.bat"

echo [2/3] Biblioteki...
python -c "import torch, stable_baselines3, neat, gymnasium, matplotlib" > nul 2>&1
if errorlevel 1 (
    echo INSTALACJA > STATUS_BADAN.txt
    echo Instalacja bibliotek - pierwszy raz kilka minut...
    python -m pip install --upgrade pip > log_instalacja.txt 2>&1
    python -m pip install torch --index-url https://download.pytorch.org/whl/cpu >> log_instalacja.txt 2>&1
    python -m pip install "gymnasium==1.4.0" "neat-python==2.0.0" "numpy<2.3" "Pillow>=11" "pygame==2.6.1" "stable-baselines3>=2.4" matplotlib tensorboard >> log_instalacja.txt 2>&1
)
python -c "import torch, stable_baselines3, neat, gymnasium; print('OK biblioteki', torch.__version__)" >> log_instalacja.txt 2>&1
if errorlevel 1 (
    echo BLAD instalacji - szczegoly w log_instalacja.txt > STATUS_BADAN.txt
    echo Blad instalacji, zobacz log_instalacja.txt & pause & exit /b 1
)

rem po polowie watkow na kazda serie, jeden watek wolny
set /a JOBS=(%NUMBER_OF_PROCESSORS%-2)/2
if %JOBS% LSS 1 set JOBS=1
echo Rdzenie: %NUMBER_OF_PROCESSORS%, zadania na serie: %JOBS%

echo [3/3] Serie A i B rownolegle (ok. 40-60 min). Nie zamykaj tego okna.
python -m simulation.run_all_series --seeds 0 1 2 3 4 --jobs %JOBS%

echo.
type STATUS_BADAN.txt
echo Wyniki: experiments\v2\summary.md i experiments\v2_mu\summary.md
pause
