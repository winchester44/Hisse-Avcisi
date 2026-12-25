@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set "PY=python"
py --version >nul 2>&1 && set "PY=py"
echo ABD kural testi basliyor. Pencereyi kapatmayin.
%PY% abd_testi.py
echo.
echo Sonuc dosyasi: abd_testi_sonuc.txt
pause
