"""
Script d'entraînement pour le modèle de détection de pneumonie
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import time
import copy
from tqdm import tqdm


class Trainer:
    """Classe pour gérer l'entraînement du modèle"""
    
    def __init__(self, model, train_loader, val_loader, device, 
                 learning_rate=0.001, weight_decay=1e-4):
        """
        Args:
            model: Modèle PyTorch
            train_loader: DataLoader pour l'entraînement
            val_loader: DataLoader pour la validation
            device: Device ('cuda' ou 'cpu')
            learning_rate: Taux d'apprentissage initial
            weight_decay: Régularisation L2
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        # Critère de perte avec gestion du déséquilibre
        # Calculer les poids des classes
        train_dataset = train_loader.dataset
        num_normal = sum(1 for label in train_dataset.labels if label == 0)
        num_pneumonia = sum(1 for label in train_dataset.labels if label == 1)
        total = num_normal + num_pneumonia
        
        # Poids inversement proportionnel à la fréquence
        weight_pneumonia = total / (2 * num_pneumonia)
        weight_normal = total / (2 * num_normal)
        
        pos_weight = torch.tensor([weight_pneumonia / weight_normal]).to(device)
        self.criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        
        # Optimiseur Adam
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Scheduler pour réduire le learning rate
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=3
        )
        
        # Historique
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': []
        }
        
        self.best_model_wts = None
        self.best_val_loss = float('inf')
        self.best_val_acc = 0.0
        
    def train_one_epoch(self):
        """Entraîne le modèle pour une époque"""
        self.model.train()
        running_loss = 0.0
        running_corrects = 0
        total_samples = 0
        
        pbar = tqdm(self.train_loader, desc='Training')
        for inputs, labels in pbar:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device).float().unsqueeze(1)
            
            # Zero gradient
            self.optimizer.zero_grad()
            
            # Forward
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            
            # Backward
            loss.backward()
            self.optimizer.step()
            
            # Statistiques
            running_loss += loss.item() * inputs.size(0)
            preds = (torch.sigmoid(outputs) > 0.5).float()
            running_corrects += (preds == labels).sum().item()
            total_samples += inputs.size(0)
            
            # Mise à jour de la barre de progression
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{running_corrects/total_samples:.4f}'
            })
        
        epoch_loss = running_loss / total_samples
        epoch_acc = running_corrects / total_samples
        
        return epoch_loss, epoch_acc
    
    def validate(self):
        """Valide le modèle"""
        self.model.eval()
        running_loss = 0.0
        running_corrects = 0
        total_samples = 0
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc='Validation')
            for inputs, labels in pbar:
                inputs = inputs.to(self.device)
                labels = labels.to(self.device).float().unsqueeze(1)
                
                # Forward
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                
                # Statistiques
                running_loss += loss.item() * inputs.size(0)
                preds = (torch.sigmoid(outputs) > 0.5).float()
                running_corrects += (preds == labels).sum().item()
                total_samples += inputs.size(0)
                
                # Mise à jour de la barre de progression
                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{running_corrects/total_samples:.4f}'
                })
        
        epoch_loss = running_loss / total_samples
        epoch_acc = running_corrects / total_samples
        
        return epoch_loss, epoch_acc
    
    def train(self, num_epochs, save_path='best_model.pth', early_stopping_patience=7):
        """
        Entraîne le modèle pour plusieurs époques
        
        Args:
            num_epochs (int): Nombre d'époques
            save_path (str): Chemin pour sauvegarder le meilleur modèle
            early_stopping_patience (int): Patience pour l'early stopping
        
        Returns:
            dict: Historique de l'entraînement
        """
        print(f"\n{'='*60}")
        print(f"Début de l'entraînement - {num_epochs} époques")
        print(f"Device: {self.device}")
        print(f"{'='*60}\n")
        
        start_time = time.time()
        epochs_without_improvement = 0
        
        for epoch in range(num_epochs):
            epoch_start = time.time()
            print(f"\nÉpoque {epoch+1}/{num_epochs}")
            print('-' * 60)
            
            # Entraînement
            train_loss, train_acc = self.train_one_epoch()
            
            # Validation
            val_loss, val_acc = self.validate()
            
            # Mise à jour du scheduler
            self.scheduler.step(val_loss)
            
            # Sauvegarder l'historique
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            
            # Afficher les résultats
            epoch_time = time.time() - epoch_start
            print(f"\nRésultats époque {epoch+1}:")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")
            print(f"  Temps: {epoch_time:.2f}s")
            
            # Sauvegarder le meilleur modèle (priorité à val_acc, puis val_loss)
            is_best = False
            if val_acc > self.best_val_acc:
                is_best = True
                improvement = "Val Acc: {:.4f} → {:.4f}".format(self.best_val_acc, val_acc)
            elif val_acc == self.best_val_acc and val_loss < self.best_val_loss:
                is_best = True
                improvement = "Val Loss: {:.4f} → {:.4f}".format(self.best_val_loss, val_loss)
            
            if is_best:
                print(f"  ✓ Nouveau meilleur modèle ({improvement})")
                self.best_val_loss = val_loss
                self.best_val_acc = val_acc
                self.best_model_wts = copy.deepcopy(self.model.state_dict())
                epochs_without_improvement = 0
                
                # Sauvegarder sur disque
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': self.best_model_wts,
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_loss': val_loss,
                    'val_acc': val_acc,
                    'history': self.history
                }, save_path)
            else:
                epochs_without_improvement += 1
            
            # Early stopping
            if epochs_without_improvement >= early_stopping_patience:
                print(f"\n⚠ Early stopping après {epoch+1} époques")
                break
        
        # Temps total
        total_time = time.time() - start_time
        print(f"\n{'='*60}")
        print(f"Entraînement terminé en {total_time/60:.2f} minutes")
        print(f"Meilleure Val Acc: {self.best_val_acc:.4f} ({self.best_val_acc*100:.2f}%)")
        print(f"Meilleure Val Loss: {self.best_val_loss:.4f}")
        print(f"Modèle sauvegardé: {save_path}")
        print(f"{'='*60}\n")
        
        # Charger les meilleurs poids
        if self.best_model_wts is not None:
            self.model.load_state_dict(self.best_model_wts)
        
        return self.history


def load_checkpoint(model, checkpoint_path, device):
    """
    Charge un checkpoint sauvegardé
    
    Args:
        model: Modèle PyTorch
        checkpoint_path: Chemin vers le checkpoint
        device: Device
    
    Returns:
        dict: Informations du checkpoint
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Modèle chargé depuis {checkpoint_path}")
    print(f"Époque: {checkpoint['epoch']}")
    print(f"Val Loss: {checkpoint['val_loss']:.4f}")
    print(f"Val Acc: {checkpoint['val_acc']:.4f}")
    return checkpoint


if __name__ == '__main__':
    # Ce script sera appelé depuis main.py
    pass
