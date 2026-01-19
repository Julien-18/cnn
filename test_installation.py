"""
Script de test pour vérifier que tout est correctement installé
"""
import sys
import os


def check_python_version():
    """Vérifie la version de Python"""
    print("🐍 Vérification de Python...")
    version = sys.version_info
    if version.major == 3 and version.minor >= 8:
        print(f"   ✓ Python {version.major}.{version.minor}.{version.micro}")
        return True
    else:
        print(f"   ✗ Python {version.major}.{version.minor}.{version.micro}")
        print(f"   Requis: Python 3.8 ou supérieur")
        return False


def check_imports():
    """Vérifie que toutes les dépendances sont installées"""
    print("\n📦 Vérification des dépendances...")
    
    modules = {
        'torch': 'PyTorch',
        'torchvision': 'TorchVision',
        'numpy': 'NumPy',
        'PIL': 'Pillow',
        'sklearn': 'scikit-learn',
        'matplotlib': 'Matplotlib',
        'seaborn': 'Seaborn',
        'tqdm': 'tqdm'
    }
    
    all_ok = True
    for module, name in modules.items():
        try:
            if module == 'PIL':
                import PIL
                version = PIL.__version__
            elif module == 'sklearn':
                import sklearn
                version = sklearn.__version__
            else:
                mod = __import__(module)
                version = mod.__version__
            
            print(f"   ✓ {name:15s} {version}")
        except ImportError:
            print(f"   ✗ {name:15s} NON INSTALLÉ")
            all_ok = False
        except AttributeError:
            print(f"   ✓ {name:15s} installé")
    
    return all_ok


def check_cuda():
    """Vérifie la disponibilité de CUDA"""
    print("\n🎮 Vérification de CUDA...")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"   ✓ CUDA disponible")
            print(f"   ✓ Device: {torch.cuda.get_device_name(0)}")
            print(f"   ✓ CUDA version: {torch.version.cuda}")
            print(f"   ✓ Mémoire GPU: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
            return True
        else:
            print(f"   ℹ CUDA non disponible (CPU sera utilisé)")
            return False
    except Exception as e:
        print(f"   ✗ Erreur lors de la vérification CUDA: {e}")
        return False


def check_dataset():
    """Vérifie que le dataset existe"""
    print("\n📂 Vérification du dataset...")
    
    data_dir = 'chest_Xray'
    required_dirs = [
        os.path.join(data_dir, 'train', 'NORMAL'),
        os.path.join(data_dir, 'train', 'PNEUMONIA'),
        os.path.join(data_dir, 'val', 'NORMAL'),
        os.path.join(data_dir, 'val', 'PNEUMONIA'),
        os.path.join(data_dir, 'test', 'NORMAL'),
        os.path.join(data_dir, 'test', 'PNEUMONIA'),
    ]
    
    all_ok = True
    for dir_path in required_dirs:
        if os.path.exists(dir_path):
            num_files = len([f for f in os.listdir(dir_path) 
                           if f.endswith(('.jpg', '.jpeg', '.png'))])
            print(f"   ✓ {dir_path:40s} ({num_files} images)")
        else:
            print(f"   ✗ {dir_path:40s} MANQUANT")
            all_ok = False
    
    return all_ok


def check_project_files():
    """Vérifie que tous les fichiers du projet existent"""
    print("\n📄 Vérification des fichiers du projet...")
    
    required_files = [
        'dataset.py',
        'model.py',
        'train.py',
        'evaluate.py',
        'main.py',
        'config.py',
        'visualize_dataset.py',
        'requirements.txt',
        'README.md'
    ]
    
    all_ok = True
    for file in required_files:
        if os.path.exists(file):
            size = os.path.getsize(file) / 1024  # Ko
            print(f"   ✓ {file:30s} ({size:.1f} Ko)")
        else:
            print(f"   ✗ {file:30s} MANQUANT")
            all_ok = False
    
    return all_ok


def test_model_creation():
    """Teste la création du modèle"""
    print("\n🏗️ Test de création du modèle...")
    try:
        import torch
        from model import create_model
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = create_model(device=device, dropout_rate=0.5)
        
        # Test forward pass
        x = torch.randn(2, 3, 224, 224).to(device)
        with torch.no_grad():
            output = model(x)
        
        print(f"   ✓ Modèle créé avec succès")
        print(f"   ✓ Forward pass OK: {x.shape} -> {output.shape}")
        print(f"   ✓ Nombre de paramètres: {model.get_num_params():,}")
        return True
    except Exception as e:
        print(f"   ✗ Erreur lors de la création du modèle: {e}")
        return False


def main():
    """Fonction principale de test"""
    print("\n" + "="*70)
    print(" TEST D'INSTALLATION - DÉTECTION DE PNEUMONIE")
    print("="*70 + "\n")
    
    results = []
    
    # Tests
    results.append(("Version Python", check_python_version()))
    results.append(("Dépendances", check_imports()))
    results.append(("CUDA", check_cuda()))
    results.append(("Fichiers du projet", check_project_files()))
    results.append(("Dataset", check_dataset()))
    results.append(("Création du modèle", test_model_creation()))
    
    # Résumé
    print("\n" + "="*70)
    print(" RÉSUMÉ")
    print("="*70)
    
    for name, result in results:
        status = "✓ OK" if result else "✗ ÉCHEC"
        print(f"{status:8s} {name}")
    
    all_passed = all(result for _, result in results)
    
    print("\n" + "="*70)
    if all_passed:
        print("✓ Tous les tests sont passés !")
        print("  Vous pouvez commencer l'entraînement avec: python main.py")
    else:
        print("✗ Certains tests ont échoué")
        print("  Installez les dépendances manquantes avec: pip install -r requirements.txt")
    print("="*70 + "\n")
    
    return all_passed


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
