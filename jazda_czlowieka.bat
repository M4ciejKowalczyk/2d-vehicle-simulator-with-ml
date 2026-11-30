@echo off
rem =====================================================================
rem  Przejazd czlowieka (punkt odniesienia do rozdzialu 7).
rem  Trasa track_02, przyczepnosc nominalna, 3 przejazdy po 2 okrazenia, limit 160 s.
rem  Sterowanie: strzalki lub W/A/S/D (gaz, hamulec, skret); pad tez dziala.
rem  Przejazd zaczyna sie po pierwszym nacisnieciu klawisza.
rem  Wyniki dopisywane sa do experiments\czlowiek.csv.
rem =====================================================================
chcp 65001 > nul
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist ".venv\Scripts\python.exe" (
    echo Najpierw uruchom uruchom_badania.bat - tworzy srodowisko Python.
    pause & exit /b 1
)
call ".venv\Scripts\activate.bat"
echo Sterowanie: strzalki lub W/A/S/D. Start po nacisnieciu klawisza. Zamknij okno, aby przerwac.
python -m simulation.evaluate --algo human --render --scenario track_02 --mu-scale 1.0 --episodes 3 --max-laps 2 --max-steps 4000 --out experiments\czlowiek.csv
echo.
echo Wyniki zapisane w experiments\czlowiek.csv
pause
