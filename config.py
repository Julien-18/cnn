"""
Configuration centralisée pour le projet de détection de pneumonie
"""

class Config:
    """Classe de configuration pour tous les paramètres du projet"""
    
    # ========== Chemins ==========
    DATA_DIR = 'chest_Xray'
    CHECKPOINT_PATH = 'best_model.pth'
    
    # ========== Dataset ==========
    BATCH_SIZE = 32
    NUM_WORKERS = 4  # Nombre de workers pour le DataLoader
    IMG_SIZE = 224  # Taille de redimensionnement des images
    
    # ========== Normalisation ImageNet ==========
    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]
    
    # ========== Augmentation de données ==========
    RANDOM_FLIP_PROB = 0.5  # Probabilité de flip horizontal
    ROTATION_DEGREES = 15  # Rotation maximale en degrés
    COLOR_JITTER_BRIGHTNESS = 0.2  # Variation de luminosité
    COLOR_JITTER_CONTRAST = 0.2  # Variation de contraste
    TRANSLATE = (0.1, 0.1)  # Translation aléatoire (fraction de l'image)
    
    # ========== Architecture du modèle ==========
    DROPOUT_RATE = 0.5  # Taux de dropout
    
    # Nombre de filtres par bloc de convolution
    CONV_FILTERS = [32, 64, 128, 256, 512]
    
    # Taille des fully connected layers
    FC_SIZES = [256, 128]
    
    # ========== Entraînement ==========
    NUM_EPOCHS = 30
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 1e-4  # Régularisation L2
    
    # ========== Scheduler ==========
    SCHEDULER_FACTOR = 0.5  # Facteur de réduction du LR
    SCHEDULER_PATIENCE = 3  # Patience avant réduction du LR
    
    # ========== Early Stopping ==========
    EARLY_STOPPING_PATIENCE = 7  # Nombre d'époques sans amélioration
    
    # ========== Device ==========
    DEVICE = 'auto'  # 'auto', 'cuda', ou 'cpu'
    
    # ========== Visualisation ==========
    PLOT_DPI = 300  # DPI pour les graphiques sauvegardés
    
    # ========== Seuils d'évaluation ==========
    CLASSIFICATION_THRESHOLD = 0.5  # Seuil pour la classification binaire
    
    # Seuils minimums recommandés pour les métriques médicales
    MIN_RECALL = 0.85  # Minimum acceptable pour la sensibilité
    MIN_SPECIFICITY = 0.75  # Minimum acceptable pour la spécificité
    MIN_AUC = 0.80  # Minimum acceptable pour l'AUC-ROC
    
    @classmethod
    def print_config(cls):
        """Affiche la configuration actuelle"""
        print("\n" + "="*70)
        print(" CONFIGURATION DU PROJET")
        print("="*70)
        
        print("\n📁 CHEMINS")
        print(f"  Data directory: {cls.DATA_DIR}")
        print(f"  Checkpoint: {cls.CHECKPOINT_PATH}")
        
        print("\n📊 DATASET")
        print(f"  Batch size: {cls.BATCH_SIZE}")
        print(f"  Num workers: {cls.NUM_WORKERS}")
        print(f"  Image size: {cls.IMG_SIZE}x{cls.IMG_SIZE}")
        
        print("\n🔄 AUGMENTATION")
        print(f"  Flip probability: {cls.RANDOM_FLIP_PROB}")
        print(f"  Rotation: ±{cls.ROTATION_DEGREES}°")
        print(f"  Brightness: ±{cls.COLOR_JITTER_BRIGHTNESS}")
        print(f"  Contrast: ±{cls.COLOR_JITTER_CONTRAST}")
        
        print("\n🏗️ MODÈLE")
        print(f"  Dropout: {cls.DROPOUT_RATE}")
        print(f"  Conv filters: {cls.CONV_FILTERS}")
        print(f"  FC sizes: {cls.FC_SIZES}")
        
        print("\n🎓 ENTRAÎNEMENT")
        print(f"  Epochs: {cls.NUM_EPOCHS}")
        print(f"  Learning rate: {cls.LEARNING_RATE}")
        print(f"  Weight decay: {cls.WEIGHT_DECAY}")
        print(f"  Scheduler factor: {cls.SCHEDULER_FACTOR}")
        print(f"  Scheduler patience: {cls.SCHEDULER_PATIENCE}")
        print(f"  Early stopping patience: {cls.EARLY_STOPPING_PATIENCE}")
        
        print("\n🎯 SEUILS RECOMMANDÉS")
        print(f"  Recall minimum: {cls.MIN_RECALL*100}%")
        print(f"  Specificity minimum: {cls.MIN_SPECIFICITY*100}%")
        print(f"  AUC-ROC minimum: {cls.MIN_AUC}")
        
        print("\n" + "="*70 + "\n")


# Configuration pour différents scénarios
class QuickConfig(Config):
    """Configuration rapide pour tester le code"""
    NUM_EPOCHS = 5
    BATCH_SIZE = 16
    EARLY_STOPPING_PATIENCE = 3


class ProductionConfig(Config):
    """Configuration pour un entraînement complet"""
    NUM_EPOCHS = 50
    BATCH_SIZE = 64
    LEARNING_RATE = 0.0005
    EARLY_STOPPING_PATIENCE = 10


class GPUConfig(Config):
    """Configuration optimisée pour GPU"""
    BATCH_SIZE = 64
    NUM_WORKERS = 8
    DEVICE = 'cuda'


if __name__ == '__main__':
    # Afficher la configuration par défaut
    Config.print_config()
    
    print("\nConfigurations disponibles:")
    print("  - Config: Configuration par défaut")
    print("  - QuickConfig: Pour tester rapidement")
    print("  - ProductionConfig: Pour un entraînement complet")
    print("  - GPUConfig: Optimisée pour GPU")
