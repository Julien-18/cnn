@echo off
REM Script de lancement pour Windows
REM Détection de Pneumonie - PyTorch CNN

echo ========================================
echo  DETECTION DE PNEUMONIE - PyTorch CNN
echo ========================================
echo.

REM Menu principal
:menu
echo Que voulez-vous faire ?
echo.
echo [1] Tester l'installation
echo [2] Visualiser le dataset
echo [3] Entraîner le modele (rapide - 5 epoques)
echo [4] Entraîner le modele (complet - 30 epoques)
echo [5] Evaluer un modele
echo [6] Faire une prediction
echo [0] Quitter
echo.

set /p choice="Votre choix (0-6) : "

if "%choice%"=="0" goto end
if "%choice%"=="1" goto test
if "%choice%"=="2" goto visualize
if "%choice%"=="3" goto train_quick
if "%choice%"=="4" goto train_full
if "%choice%"=="5" goto evaluate
if "%choice%"=="6" goto predict

echo Choix invalide !
goto menu

:test
echo.
echo ========================================
echo  Test d'installation
echo ========================================
python test_installation.py
pause
goto menu

:visualize
echo.
echo ========================================
echo  Visualisation du dataset
echo ========================================
python visualize_dataset.py
pause
goto menu

:train_quick
echo.
echo ========================================
echo  Entraînement rapide (5 epoques)
echo ========================================
python main.py --epochs 5 --batch_size 16
pause
goto menu

:train_full
echo.
echo ========================================
echo  Entraînement complet (30 epoques)
echo ========================================
python main.py --epochs 30 --batch_size 32
pause
goto menu

:evaluate
echo.
echo ========================================
echo  Evaluation du modele
echo ========================================
set /p checkpoint="Chemin du checkpoint (defaut: best_model.pth) : "
if "%checkpoint%"=="" set checkpoint=best_model.pth
python main.py --mode eval --checkpoint %checkpoint%
pause
goto menu

:predict
echo.
echo ========================================
echo  Prediction sur une image
echo ========================================
set /p image="Chemin de l'image : "
set /p checkpoint="Chemin du checkpoint (defaut: best_model.pth) : "
if "%checkpoint%"=="" set checkpoint=best_model.pth
python predict.py --image "%image%" --checkpoint %checkpoint%
pause
goto menu

:end
echo.
echo Au revoir !
pause
