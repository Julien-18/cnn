"""
Modèle avec Transfer Learning utilisant EfficientNet pour la détection de pneumonie
"""
import torch
import torch.nn as nn
from torchvision import models
try:
    from torchvision.models import EfficientNet_B0_Weights
    WEIGHTS_AVAILABLE = True
except ImportError:
    WEIGHTS_AVAILABLE = False


class PneumoniaEfficientNet(nn.Module):
    """
    Modèle de transfer learning basé sur EfficientNet-B0
    Utilise les poids pré-entraînés sur ImageNet
    """
    
    def __init__(self, freeze_backbone=True, dropout_rate=0.3):
        """
        Args:
            freeze_backbone (bool): Si True, freeze les couches pré-entraînées
            dropout_rate (float): Taux de dropout pour la régularisation
        """
        super(PneumoniaEfficientNet, self).__init__()
        
        # Charger EfficientNet-B0 pré-entraîné
        if WEIGHTS_AVAILABLE:
            weights = EfficientNet_B0_Weights.IMAGENET1K_V1
            self.backbone = models.efficientnet_b0(weights=weights)
        else:
            # Pour les versions plus anciennes de torchvision
            self.backbone = models.efficientnet_b0(pretrained=True)
        
        # Freeze les couches du backbone si demandé
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # Récupérer la taille de sortie du backbone
        num_features = self.backbone.classifier[1].in_features
        
        # Remplacer le classifier par notre propre tête
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate, inplace=True),
            nn.Linear(num_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, 1)  # Sortie binaire
        )
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x (torch.Tensor): Batch d'images (B, 3, 224, 224)
        
        Returns:
            torch.Tensor: Prédictions (B, 1)
        """
        return self.backbone(x)
    
    def unfreeze_backbone(self, num_layers=None):
        """
        Unfreeze les couches du backbone pour fine-tuning
        
        Args:
            num_layers (int, optional): Nombre de couches à unfreeze depuis la fin
                                        Si None, unfreeze tout
        """
        if num_layers is None:
            # Unfreeze tout
            for param in self.backbone.parameters():
                param.requires_grad = True
        else:
            # Unfreeze les dernières couches
            layers = list(self.backbone.features.children())
            for layer in layers[-num_layers:]:
                for param in layer.parameters():
                    param.requires_grad = True
    
    def get_num_params(self):
        """Retourne le nombre de paramètres entraînables"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_total_params(self):
        """Retourne le nombre total de paramètres"""
        return sum(p.numel() for p in self.parameters())


class PneumoniaResNet(nn.Module):
    """
    Modèle de transfer learning basé sur ResNet50
    Alternative à EfficientNet
    """
    
    def __init__(self, freeze_backbone=True, dropout_rate=0.3):
        """
        Args:
            freeze_backbone (bool): Si True, freeze les couches pré-entraînées
            dropout_rate (float): Taux de dropout pour la régularisation
        """
        super(PneumoniaResNet, self).__init__()
        
        # Charger ResNet50 pré-entraîné
        self.backbone = models.resnet50(pretrained=True)
        
        # Freeze les couches du backbone si demandé
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # Récupérer la taille de sortie
        num_features = self.backbone.fc.in_features
        
        # Remplacer la dernière couche
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(num_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, 1)  # Sortie binaire
        )
    
    def forward(self, x):
        return self.backbone(x)
    
    def unfreeze_backbone(self):
        """Unfreeze toutes les couches pour fine-tuning"""
        for param in self.backbone.parameters():
            param.requires_grad = True
    
    def get_num_params(self):
        """Retourne le nombre de paramètres entraînables"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_total_params(self):
        """Retourne le nombre total de paramètres"""
        return sum(p.numel() for p in self.parameters())


def create_transfer_model(model_type='efficientnet', device='cuda', 
                         freeze_backbone=True, dropout_rate=0.3):
    """
    Crée un modèle de transfer learning
    
    Args:
        model_type (str): 'efficientnet' ou 'resnet'
        device (str): Device ('cuda' ou 'cpu')
        freeze_backbone (bool): Freeze les couches pré-entraînées
        dropout_rate (float): Taux de dropout
    
    Returns:
        nn.Module: Modèle initialisé
    """
    if model_type == 'efficientnet':
        model = PneumoniaEfficientNet(
            freeze_backbone=freeze_backbone,
            dropout_rate=dropout_rate
        )
        model_name = "EfficientNet-B0"
    elif model_type == 'resnet':
        model = PneumoniaResNet(
            freeze_backbone=freeze_backbone,
            dropout_rate=dropout_rate
        )
        model_name = "ResNet50"
    else:
        raise ValueError(f"Model type '{model_type}' non supporté. Utilisez 'efficientnet' ou 'resnet'")
    
    model = model.to(device)
    
    print(f"Modèle {model_name} créé (Transfer Learning)")
    print(f"  Paramètres entraînables: {model.get_num_params():,}")
    print(f"  Paramètres totaux: {model.get_total_params():,}")
    print(f"  Backbone freezé: {freeze_backbone}")
    print(f"  Device: {device}")
    
    return model


if __name__ == '__main__':
    # Test du modèle
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("="*70)
    print("TEST EFFICIENTNET")
    print("="*70)
    model_eff = create_transfer_model('efficientnet', device=device)
    
    print("\n" + "="*70)
    print("TEST RESNET50")
    print("="*70)
    model_res = create_transfer_model('resnet', device=device)
    
    # Test forward pass
    batch_size = 4
    x = torch.randn(batch_size, 3, 224, 224).to(device)
    
    print("\n" + "="*70)
    print("TEST FORWARD PASS")
    print("="*70)
    
    with torch.no_grad():
        output_eff = model_eff(x)
        output_res = model_res(x)
    
    print(f"Input shape: {x.shape}")
    print(f"EfficientNet output shape: {output_eff.shape}")
    print(f"ResNet output shape: {output_res.shape}")
