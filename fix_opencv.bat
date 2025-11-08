@echo off
echo ========================================
echo Solucionando problema de OpenCV GUI
echo ========================================
echo.

echo Desinstalando versiones antiguas de OpenCV...
pip uninstall -y opencv-python opencv-python-headless

echo.
echo Instalando opencv-contrib-python (con soporte GUI)...
pip install opencv-contrib-python

echo.
echo ========================================
echo Instalacion completada!
echo ========================================
echo.
echo Ahora puedes ejecutar:
echo   cd src
echo   python realtime.py
echo.
pause

