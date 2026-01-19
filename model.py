"""
Modèle CNN personnalisé pour la détection de pneumonie
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PneumoniaCNN(nn.Module):
    """
    CNN personnalisé pour la classification binaire (Normal vs Pneumonie)
    Architecture inspirée des CNNs classiques mais adaptée au problème médical
    """
    
    def __init__(self, dropout_rate=0.5):
        """
        Args:
            dropout_rate (float): Taux de dropout pour la régularisation
        """
        super(PneumoniaCNN, self).__init__()
        
        # Bloc de convolution 1
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Bloc de convolution 2
        self.conv3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Bloc de convolution 3
        self.conv5 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(128)
        self.conv6 = nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1)
        self.bn6 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Bloc de convolution 4
        self.conv7 = nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1)
        self.bn7 = nn.BatchNorm2d(256)
        self.conv8 = nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, padding=1)
        self.bn8 = nn.BatchNorm2d(256)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Bloc de convolution 5
        self.conv9 = nn.Conv2d(in_channels=256, out_channels=512, kernel_size=3, padding=1)
        self.bn9 = nn.BatchNorm2d(512)
        self.conv10 = nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1)
        self.bn10 = nn.BatchNorm2d(512)
        self.pool5 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Global Average Pooling
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Couches fully connected
        self.dropout = nn.Dropout(dropout_rate)
        self.fc1 = nn.Linear(512, 256)
        self.bn_fc1 = nn.BatchNorm1d(256)
        self.fc2 = nn.Linear(256, 128)
        self.bn_fc2 = nn.BatchNorm1d(128)
        self.fc3 = nn.Linear(128, 1)  # Sortie binaire
        
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x (torch.Tensor): Batch d'images (B, 3, 224, 224)
        
        Returns:
            torch.Tensor: Prédictions (B, 1)
        """
        # Bloc 1: 224x224 -> 112x112
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool1(x)
        
        # Bloc 2: 112x112 -> 56x56
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool2(x)
        
        # Bloc 3: 56x56 -> 28x28
        x = F.relu(self.bn5(self.conv5(x)))
        x = F.relu(self.bn6(self.conv6(x)))
        x = self.pool3(x)
        
        # Bloc 4: 28x28 -> 14x14
        x = F.relu(self.bn7(self.conv7(x)))
        x = F.relu(self.bn8(self.conv8(x)))
        x = self.pool4(x)
        
        # Bloc 5: 14x14 -> 7x7
        x = F.relu(self.bn9(self.conv9(x)))
        x = F.relu(self.bn10(self.conv10(x)))
        x = self.pool5(x)
        
        # Global Average Pooling: 7x7 -> 1x1
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        x = self.dropout(x)
        x = F.relu(self.bn_fc1(self.fc1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn_fc2(self.fc2(x)))
        x = self.dropout(x)
        x = self.fc3(x)
        
        return x
    
    def get_num_params(self):
        """Retourne le nombre de paramètres du modèle"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_model(device='cuda', dropout_rate=0.5):
    """
    Crée et initialise le modèle
    
    Args:
        device (str): Device ('cuda' ou 'cpu')
        dropout_rate (float): Taux de dropout
    
    Returns:
        PneumoniaCNN: Modèle initialisé
    """
    model = PneumoniaCNN(dropout_rate=dropout_rate)
    model = model.to(device)
    
    print(f"Modèle créé avec {model.get_num_params():,} paramètres")
    print(f"Device: {device}")
    
    return model


if __name__ == '__main__':
    # Test du modèle
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = create_model(device=device)
    
    # Test avec un batch aléatoire
    batch_size = 4
    x = torch.randn(batch_size, 3, 224, 224).to(device)
    
    with torch.no_grad():
        output = model(x)
    
    print(f"\nTest forward pass:")
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output values: {output.squeeze()}")
    
    # Afficher l'architecture
    print(f"\nArchitecture du modèle:")
    print(model)
