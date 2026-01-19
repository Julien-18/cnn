"""
Évaluation du modèle avec métriques complètes
"""
import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, confusion_matrix, roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm


class Evaluator:
    """Classe pour évaluer le modèle"""
    
    def __init__(self, model, test_loader, device):
        """
        Args:
            model: Modèle PyTorch
            test_loader: DataLoader pour le test
            device: Device ('cuda' ou 'cpu')
        """
        self.model = model
        self.test_loader = test_loader
        self.device = device
        
    def predict(self):
        """
        Fait des prédictions sur l'ensemble de test
        
        Returns:
            tuple: (y_true, y_pred, y_proba)
        """
        self.model.eval()
        
        all_labels = []
        all_preds = []
        all_probs = []
        
        with torch.no_grad():
            pbar = tqdm(self.test_loader, desc='Prédiction')
            for inputs, labels in pbar:
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)
                
                # Forward
                outputs = self.model(inputs)
                probs = torch.sigmoid(outputs).squeeze()
                preds = (probs > 0.5).float()
                
                # Collecter les résultats
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        y_true = np.array(all_labels)
        y_pred = np.array(all_preds)
        y_proba = np.array(all_probs)
        
        return y_true, y_pred, y_proba
    
    def evaluate(self, save_plots=True):
        """
        Évalue le modèle et calcule toutes les métriques
        
        Args:
            save_plots (bool): Sauvegarder les graphiques
        
        Returns:
            dict: Dictionnaire contenant toutes les métriques
        """
        print("\n" + "="*60)
        print("ÉVALUATION DU MODÈLE")
        print("="*60 + "\n")
        
        # Prédictions
        y_true, y_pred, y_proba = self.predict()
        
        # Calculer les métriques
        metrics = {}
        
        # Accuracy
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        
        # Precision, Recall, F1
        metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
        metrics['f1_score'] = f1_score(y_true, y_pred, zero_division=0)
        
        # Specificité (True Negative Rate)
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        # AUC-ROC
        metrics['auc_roc'] = roc_auc_score(y_true, y_proba)
        
        # Matrice de confusion
        metrics['confusion_matrix'] = cm
        metrics['true_negatives'] = int(tn)
        metrics['false_positives'] = int(fp)
        metrics['false_negatives'] = int(fn)
        metrics['true_positives'] = int(tp)
        
        # Afficher les résultats
        self._print_metrics(metrics)
        
        # Sauvegarder les graphiques
        if save_plots:
            self._plot_confusion_matrix(cm)
            self._plot_roc_curve(y_true, y_proba, metrics['auc_roc'])
        
        return metrics
    
    def _print_metrics(self, metrics):
        """Affiche les métriques de manière formatée"""
        print("MÉTRIQUES PRINCIPALES")
        print("-" * 60)
        print(f"Accuracy:    {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
        print(f"Precision:   {metrics['precision']:.4f} ({metrics['precision']*100:.2f}%)")
        print(f"Recall:      {metrics['recall']:.4f} ({metrics['recall']*100:.2f}%)")
        print(f"Specificity: {metrics['specificity']:.4f} ({metrics['specificity']*100:.2f}%)")
        print(f"F1-Score:    {metrics['f1_score']:.4f}")
        print(f"AUC-ROC:     {metrics['auc_roc']:.4f}")
        
        print("\n" + "MATRICE DE CONFUSION")
        print("-" * 60)
        print(f"True Negatives (TN):  {metrics['true_negatives']:5d}")
        print(f"False Positives (FP): {metrics['false_positives']:5d}")
        print(f"False Negatives (FN): {metrics['false_negatives']:5d}")
        print(f"True Positives (TP):  {metrics['true_positives']:5d}")
        
        print("\n" + "INTERPRÉTATION MÉDICALE")
        print("-" * 60)
        print(f"Sensibilité (Recall): {metrics['recall']*100:.2f}%")
        print("  → Capacité à détecter les malades")
        print(f"Spécificité:          {metrics['specificity']*100:.2f}%")
        print("  → Capacité à identifier les sains")
        print(f"Valeur prédictive positive (Precision): {metrics['precision']*100:.2f}%")
        print("  → Si le modèle dit 'malade', quelle probabilité qu'il le soit vraiment")
        
        # Recommandations
        print("\n" + "RECOMMANDATIONS")
        print("-" * 60)
        if metrics['recall'] < 0.85:
            print("⚠ Recall faible: Le modèle rate des cas de pneumonie")
            print("  → Critique en médical (faux négatifs dangereux)")
        if metrics['specificity'] < 0.75:
            print("⚠ Spécificité faible: Beaucoup de faux positifs")
            print("  → Peut causer des examens inutiles")
        if metrics['auc_roc'] > 0.90:
            print("✓ Excellent AUC-ROC: Modèle très performant")
        elif metrics['auc_roc'] > 0.80:
            print("✓ Bon AUC-ROC: Modèle performant")
        else:
            print("⚠ AUC-ROC à améliorer")
        
        print("\n" + "="*60 + "\n")
    
    def _plot_confusion_matrix(self, cm):
        """Trace la matrice de confusion"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            xticklabels=['Normal', 'Pneumonie'],
            yticklabels=['Normal', 'Pneumonie']
        )
        plt.title('Matrice de Confusion', fontsize=16, fontweight='bold')
        plt.ylabel('Vraie classe', fontsize=12)
        plt.xlabel('Classe prédite', fontsize=12)
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        print("✓ Matrice de confusion sauvegardée: confusion_matrix.png")
        plt.close()
    
    def _plot_roc_curve(self, y_true, y_proba, auc):
        """Trace la courbe ROC"""
        fpr, tpr, thresholds = roc_curve(y_true, y_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC curve (AUC = {auc:.4f})')
        plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Taux de Faux Positifs (1 - Spécificité)', fontsize=12)
        plt.ylabel('Taux de Vrais Positifs (Sensibilité)', fontsize=12)
        plt.title('Courbe ROC', fontsize=16, fontweight='bold')
        plt.legend(loc='lower right', fontsize=10)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig('roc_curve.png', dpi=300, bbox_inches='tight')
        print("✓ Courbe ROC sauvegardée: roc_curve.png")
        plt.close()


def plot_training_history(history, save_path='training_history.png'):
    """
    Trace l'historique d'entraînement
    
    Args:
        history (dict): Historique retourné par le Trainer
        save_path (str): Chemin de sauvegarde
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss
    axes[0].plot(history['train_loss'], label='Train Loss', linewidth=2)
    axes[0].plot(history['val_loss'], label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Époque', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Évolution de la Loss', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Accuracy
    axes[1].plot(history['train_acc'], label='Train Accuracy', linewidth=2)
    axes[1].plot(history['val_acc'], label='Val Accuracy', linewidth=2)
    axes[1].set_xlabel('Époque', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].set_title('Évolution de l\'Accuracy', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Historique d'entraînement sauvegardé: {save_path}")
    plt.close()


if __name__ == '__main__':
    # Ce script sera appelé depuis main.py
    pass
