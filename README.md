# Détection de Pneumonie par CNN avec PyTorch

Projet de détection automatique de pneumonie à partir de radiographies pulmonaires utilisant un CNN personnalisé avec PyTorch.

## 📋 Structure du Projet

```
pneumonie/
│
├── chest_Xray/              # Dataset
│   ├── train/
│   │   ├── NORMAL/
│   │   └── PNEUMONIA/
│   ├── val/
│   │   ├── NORMAL/
│   │   └── PNEUMONIA/
│   └── test/
│       ├── NORMAL/
│       └── PNEUMONIA/
│
├── dataset.py               # Dataset et prétraitement
├── model.py                 # Architecture CNN personnalisée
├── train.py                 # Logique d'entraînement
├── evaluate.py              # Évaluation et métriques
├── main.py                  # Script principal
└── requirements.txt         # Dépendances
```

## 🚀 Installation

### 1. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 2. Vérifier la structure des données

Assurez-vous que vos données sont organisées comme suit :
- `chest_Xray/train/NORMAL/` et `chest_Xray/train/PNEUMONIA/`
- `chest_Xray/val/NORMAL/` et `chest_Xray/val/PNEUMONIA/`
- `chest_Xray/test/NORMAL/` et `chest_Xray/test/PNEUMONIA/`

## 🎯 Utilisation

### Entraînement du modèle

```bash
python main.py --mode train --epochs 30 --batch_size 32 --lr 0.001
```

**Paramètres principaux :**
- `--epochs` : Nombre d'époques (défaut: 30)
- `--batch_size` : Taille du batch (défaut: 32)
- `--lr` : Learning rate (défaut: 0.001)
- `--dropout` : Taux de dropout (défaut: 0.5)
- `--patience` : Patience pour l'early stopping (défaut: 7)
- `--device` : Device à utiliser ('auto', 'cuda', 'cpu')

### Évaluation d'un modèle entraîné

```bash
python main.py --mode eval --checkpoint best_model.pth
```

### Prédiction

```bash
python main.py --mode predict --checkpoint best_model.pth
```

## 🏗️ Architecture du Modèle

Le modèle CNN personnalisé comprend :

### Couches de Convolution
- **5 blocs de convolution** avec :
  - 2 couches convolutives par bloc
  - Batch Normalization après chaque convolution
  - Activation ReLU
  - Max Pooling

### Architecture détaillée
```
Input (3, 224, 224)
↓
Conv Block 1: 3 → 32 channels
Conv Block 2: 32 → 64 channels
Conv Block 3: 64 → 128 channels
Conv Block 4: 128 → 256 channels
Conv Block 5: 256 → 512 channels
↓
Global Average Pooling
↓
FC: 512 → 256 → 128 → 1
↓
Output (sigmoid) → Probabilité de pneumonie
```

### Régularisation
- Batch Normalization après chaque convolution et FC
- Dropout (défaut: 0.5)
- Weight Decay (L2 regularization)

## 📊 Prétraitement des Données

### Entraînement (avec augmentation)
- Redimensionnement : 224×224
- Rotation aléatoire : ±15°
- Flip horizontal : 50%
- Color Jitter : brightness et contrast ±20%
- Translation aléatoire : ±10%
- Normalisation ImageNet

### Validation/Test
- Redimensionnement : 224×224
- Normalisation ImageNet

## 📈 Métriques d'Évaluation

Le modèle est évalué selon les métriques suivantes :

### Métriques de base
- **Accuracy** : Précision globale
- **Precision** : Précision sur les positifs
- **Recall (Sensibilité)** : Capacité à détecter les malades
- **Specificity** : Capacité à identifier les sains
- **F1-Score** : Moyenne harmonique de Precision et Recall

### Métriques médicales
- **AUC-ROC** : Aire sous la courbe ROC (très important en médical)
- **Matrice de confusion** : TP, TN, FP, FN

### Visualisations générées
- `confusion_matrix.png` : Matrice de confusion
- `roc_curve.png` : Courbe ROC avec AUC
- `training_history.png` : Évolution de la loss et accuracy

## 🔧 Techniques d'Optimisation

### Gestion du déséquilibre des classes
- **Weighted Loss** : Pondération automatique selon la distribution des classes
- Les poids sont calculés comme : `weight = total / (2 * classe_count)`

### Entraînement
- **Optimizer** : Adam
- **Learning Rate Scheduler** : ReduceLROnPlateau
  - Réduit le LR de 50% si pas d'amélioration pendant 3 époques
- **Early Stopping** : Arrêt si pas d'amélioration pendant 7 époques
- **Best Model Saving** : Sauvegarde automatique du meilleur modèle

## 📁 Sorties du Programme

### Fichiers générés
- `best_model.pth` : Meilleur modèle sauvegardé
- `training_history.png` : Courbes d'entraînement
- `confusion_matrix.png` : Matrice de confusion
- `roc_curve.png` : Courbe ROC

### Structure du checkpoint
```python
{
    'epoch': numéro_époque,
    'model_state_dict': poids_du_modèle,
    'optimizer_state_dict': état_optimiseur,
    'val_loss': loss_validation,
    'val_acc': accuracy_validation,
    'history': historique_complet
}
```

## 💡 Interprétation des Résultats

### Métriques critiques en médical

**Recall (Sensibilité)** - Le plus important !
- Mesure la capacité à détecter les vrais malades
- Un recall faible = beaucoup de faux négatifs (dangereux !)
- Objectif : > 85% minimum

**Specificity**
- Mesure la capacité à identifier les personnes saines
- Un specificity faible = beaucoup de faux positifs (examens inutiles)
- Objectif : > 75%

**AUC-ROC**
- Mesure globale de performance
- > 0.90 : Excellent
- > 0.80 : Bon
- < 0.80 : À améliorer

## 🛠️ Personnalisation

### Modifier l'architecture
Éditez [model.py](model.py) pour :
- Ajouter/supprimer des couches de convolution
- Changer le nombre de filtres
- Modifier le taux de dropout

### Modifier l'augmentation de données
Éditez [dataset.py](dataset.py) dans la fonction `get_transforms()` pour :
- Ajuster les transformations
- Ajouter de nouvelles augmentations

### Modifier les hyperparamètres
Utilisez les arguments en ligne de commande ou éditez [main.py](main.py)

## 📝 Exemples de Commandes

```bash
# Entraînement basique
python main.py

# Entraînement avec GPU et plus d'époques
python main.py --device cuda --epochs 50 --batch_size 64

# Entraînement avec learning rate plus faible
python main.py --lr 0.0001 --weight_decay 1e-5

# Évaluation d'un modèle sauvegardé
python main.py --mode eval --checkpoint best_model.pth

# Tester le dataset seul
python dataset.py

# Tester le modèle seul
python model.py
```

## ⚠️ Notes Importantes

1. **Pas de modèle pré-entraîné** : Ce projet n'utilise pas de transfer learning
2. **Dataset médical** : Assurez-vous d'avoir les autorisations nécessaires
3. **GPU recommandé** : L'entraînement peut être long sur CPU
4. **Résultats** : Ce modèle est à but éducatif, pas pour usage médical réel

## 📊 Résultats Attendus

Avec un bon entraînement, vous devriez obtenir :
- Accuracy : 85-95%
- Recall : 90-98%
- Specificity : 75-90%
- AUC-ROC : 0.90-0.98

## 🤝 Contribution

Ce projet est un outil éducatif pour comprendre :
- Les CNNs en PyTorch
- Le preprocessing d'images médicales
- L'évaluation de modèles en contexte médical
- La gestion du déséquilibre des classes

## 📄 Licence

Projet éducatif - EPITECH

---

**Auteur** : Projet de détection de pneumonie
**Date** : Janvier 2026
