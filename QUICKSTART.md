# 🚀 Guide de Démarrage Rapide

## Installation en 3 étapes

### 1️⃣ Installer les dépendances
```bash
pip install -r requirements.txt
```

### 2️⃣ Vérifier l'installation
```bash
python test_installation.py
```

### 3️⃣ Visualiser le dataset (optionnel)
```bash
python visualize_dataset.py
```

---

## 🎯 Utilisation Rapide

### Entraînement complet
```bash
# Entraînement avec paramètres par défaut
python main.py

# Entraînement avec GPU et 50 époques
python main.py --device cuda --epochs 50 --batch_size 64
```

### Évaluation d'un modèle
```bash
python main.py --mode eval --checkpoint best_model.pth
```

### Prédiction sur une image
```bash
python predict.py --image chemin/vers/image.jpg --checkpoint best_model.pth
```

### Prédiction sur plusieurs images
```bash
python predict.py --images image1.jpg image2.jpg image3.jpg --checkpoint best_model.pth
```

---

## 📊 Fichiers Générés

Après l'entraînement, vous obtiendrez :

- `best_model.pth` - Meilleur modèle sauvegardé
- `training_history.png` - Courbes d'entraînement (loss et accuracy)
- `confusion_matrix.png` - Matrice de confusion
- `roc_curve.png` - Courbe ROC avec AUC

---

## 🔧 Paramètres Importants

| Paramètre | Description | Défaut |
|-----------|-------------|--------|
| `--epochs` | Nombre d'époques | 30 |
| `--batch_size` | Taille du batch | 32 |
| `--lr` | Learning rate | 0.001 |
| `--dropout` | Taux de dropout | 0.5 |
| `--patience` | Early stopping patience | 7 |
| `--device` | Device (auto/cuda/cpu) | auto |

---

## 📈 Pipeline Complet

```bash
# 1. Tester l'installation
python test_installation.py

# 2. Visualiser les données
python visualize_dataset.py

# 3. Entraîner le modèle
python main.py --epochs 30 --batch_size 32

# 4. Évaluer sur le test set (déjà fait automatiquement)
python main.py --mode eval

# 5. Prédire sur une nouvelle image
python predict.py --image nouvelle_image.jpg
```

---

## ⚡ Configurations Prédéfinies

### Test Rapide (5 époques)
```python
from config import QuickConfig
# Utilisez cette config pour tester rapidement
```

### Production (50 époques)
```python
from config import ProductionConfig
# Pour un entraînement complet
```

### GPU Optimisé
```python
from config import GPUConfig
# Optimisé pour GPU avec batch size plus grand
```

---

## 🎓 Comprendre les Résultats

### Métriques Importantes

**Recall (Sensibilité)** ⭐ CRITIQUE
- Mesure : Capacité à détecter les vrais malades
- Objectif : > 85%
- Impact : Faux négatifs = patients malades non détectés

**Specificity**
- Mesure : Capacité à identifier les sains
- Objectif : > 75%
- Impact : Faux positifs = examens inutiles

**AUC-ROC**
- Mesure : Performance globale
- > 0.90 : Excellent
- > 0.80 : Bon
- < 0.80 : À améliorer

---

## ⚠️ Troubleshooting

### Problème : CUDA out of memory
```bash
# Solution : Réduire le batch size
python main.py --batch_size 16
```

### Problème : Entraînement trop long
```bash
# Solution : Utiliser QuickConfig pour tester
python main.py --epochs 5
```

### Problème : Mauvaise accuracy
- Augmenter le nombre d'époques
- Ajuster le learning rate
- Vérifier la distribution des classes
- Augmenter l'augmentation de données

---

## 📚 Structure des Fichiers

```
pneumonie/
├── main.py                 # 🚀 Script principal
├── predict.py              # 🔮 Prédictions
├── test_installation.py    # ✅ Tests
├── visualize_dataset.py    # 👁️ Visualisation
├── dataset.py              # 📊 Dataset
├── model.py                # 🏗️ Modèle CNN
├── train.py                # 🎓 Entraînement
├── evaluate.py             # 📈 Évaluation
├── config.py               # ⚙️ Configuration
├── requirements.txt        # 📦 Dépendances
└── README.md               # 📖 Documentation
```

---

## 🎯 Exemples Complets

### Exemple 1 : Entraînement Standard
```bash
python main.py \
    --epochs 30 \
    --batch_size 32 \
    --lr 0.001 \
    --device cuda
```

### Exemple 2 : Entraînement avec Early Stopping Rapide
```bash
python main.py \
    --epochs 50 \
    --patience 5 \
    --lr 0.0005
```

### Exemple 3 : Évaluation Détaillée
```bash
# D'abord entraîner
python main.py --epochs 20

# Puis évaluer
python main.py --mode eval --checkpoint best_model.pth
```

### Exemple 4 : Prédictions en Batch
```bash
python predict.py \
    --images image1.jpg image2.jpg image3.jpg \
    --checkpoint best_model.pth \
    --threshold 0.5 \
    --save_dir mes_predictions
```

---

## 💡 Tips & Astuces

1. **GPU recommandé** : L'entraînement sera 10-20x plus rapide
2. **Testez d'abord** : Utilisez `--epochs 5` pour vérifier que tout fonctionne
3. **Surveillez le recall** : C'est la métrique la plus importante en médical
4. **Sauvegardez régulièrement** : Le meilleur modèle est auto-sauvegardé
5. **Visualisez les données** : Utilisez `visualize_dataset.py` pour comprendre vos données

---

## 🆘 Support

Pour plus d'informations, consultez :
- `README.md` - Documentation complète
- `config.py` - Tous les paramètres configurables
- Code source - Bien commenté et documenté

---

**Bon entraînement ! 🎉**
