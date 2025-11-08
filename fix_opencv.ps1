Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Solucionando problema de OpenCV GUI" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

Write-Host "Desinstalando versiones antiguas de OpenCV..." -ForegroundColor Yellow
pip uninstall -y opencv-python opencv-python-headless

Write-Host ""
Write-Host "Instalando opencv-contrib-python (con soporte GUI)..." -ForegroundColor Yellow
pip install opencv-contrib-python

Write-Host ""
Write-Host "========================================" -ForegroundColor Green
Write-Host "Instalacion completada!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
Write-Host ""
Write-Host "Ahora puedes ejecutar:" -ForegroundColor Cyan
Write-Host "  cd src" -ForegroundColor White
Write-Host "  python realtime.py" -ForegroundColor White
Write-Host ""

