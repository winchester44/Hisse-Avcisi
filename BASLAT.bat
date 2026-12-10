@echo off
chcp 65001 >nul 2>&1
setlocal enabledelayedexpansion

echo ==================================================
echo       Finansal Yapay Zeka Baslatiliyor
echo ==================================================
echo.

REM Proje dizinine git
cd /d "%~dp0"

REM ---- Python Kontrol ----
echo [+] Python kontrol ediliyor...

REM Oncelikle 'py' launcher'i dene (Python Launcher for Windows)
py --version >nul 2>&1
if %errorlevel% equ 0 (
    echo [OK] Python Launcher bulundu:
    py --version
    set "PYTHON_CMD=py"
    goto :python_found
)

REM Sonra 'python' komutunu dene
python --version >nul 2>&1
if %errorlevel% equ 0 (
    REM Microsoft Store alias mi yoksa gercek Python mi kontrol et
    python -c "import sys; print(sys.executable)" >nul 2>&1
    if %errorlevel% equ 0 (
        echo [OK] Python bulundu:
        python --version
        set "PYTHON_CMD=python"
        goto :python_found
    )
)

REM Python bulunamadi
echo.
echo [!!!] HATA: Python bulunamadi!
echo.
echo Python kurulu degilse asagidaki adresten indirip kurun:
echo     https://www.python.org/downloads/
echo.
echo ONEMLI: Kurulum sirasinda "Add Python to PATH" kutucugunu
echo         isaretlemeyi UNUTMAYIN!
echo.
echo Kurdukten sonra bu pencereyi kapatip BASLAT.bat'i tekrar calistirin.
echo.
pause
exit /b 1

:python_found
echo.

REM ---- Eski Surecleri Temizle ----
echo [+] Eski Streamlit ve Nginx surecleri temizleniyor...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr :8501 2^>nul') do (
    if not "%%a"=="0" (
        taskkill /f /pid %%a >nul 2>&1
    )
)
taskkill /f /im nginx.exe >nul 2>&1

REM ---- Internet Kontrol ----
echo [+] Internet baglantisi kontrol ediliyor...
ping -n 1 google.com >nul 2>&1
if %errorlevel% neq 0 (
    echo [!] UYARI: Internet baglantisi yok gibi gorunuyor.
    echo [!] Online veri cekimi veya ilk model kurulumu sirasinda hata alabilirsiniz.
    echo.
)

REM ---- requirements.txt Kontrol ----
if not exist requirements.txt (
    echo [!!!] requirements.txt bulunamadi. Proje dizininde oldugunuzdan emin olun.
    pause
    exit /b 1
)

REM ---- Bagimliliklari Kur ----
echo [+] Gerekli kutuphaneler yukleniyor/guncelleniyor...
%PYTHON_CMD% -m pip install --upgrade pip >nul 2>&1
if %errorlevel% neq 0 (
    echo [!] UYARI: pip guncellemesi basarisiz oldu, devam ediliyor...
)

%PYTHON_CMD% -m pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo.
    echo [!!!] Kutuphane kurulumu basarisiz oldu!
    echo [!] Yukaridaki hata mesajlarini kontrol edin.
    pause
    exit /b 1
)

echo.
echo [OK] Tum kutuphaneler hazir.
echo.

REM ---- Uygulamayi Baslat ----
set PORT=8501

if exist nginx\nginx.exe (
    echo [+] Nginx Guvenlik Katmani baslatiliyor...
    pushd nginx
    start nginx.exe
    popd
    echo [+] Uygulama HTTPS proxy ile baslatiliyor...
    echo [+] Erisim adresi: https://localhost
    start "" "https://localhost"
) else (
    echo [!] Nginx bulunamadi, dogrudan Streamlit baslatiliyor.
    echo [+] Erisim adresi: http://127.0.0.1:%PORT%
    start "" "http://127.0.0.1:%PORT%"
)

echo.
echo [+] Streamlit baslatiliyor... (Kapatmak icin bu pencerede Ctrl+C basin)
echo.

%PYTHON_CMD% -m streamlit run app.py --server.port %PORT% --server.address 127.0.0.1 --browser.gatherUsageStats false
if %errorlevel% neq 0 (
    echo.
    echo [!!!] Streamlit beklenmedik bir sekilde kapandi!
    echo [!] Yukaridaki hata mesajlarini kontrol edin.
    pause
    exit /b 1
)

pause
exit /b 0
