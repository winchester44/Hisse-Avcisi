@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set "PY=python"
py --version >nul 2>&1 && set "PY=py"
echo En guclu 5 hisse testi basliyor. Pencereyi kapatmayin.
%PY% momentum_testi.py
echo.
echo Sonuc dosyasi: momentum_testi_sonuc.txt
pause
