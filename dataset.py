"""
Dataset et prétraitement pour la détection de pneumonie
"""
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os


class PneumoniaDataset(Dataset):
    """Dataset personnalisé pour les radiographies pulmonaires"""
    
    def __init__(self, root_dir, transform=None):
        """
        Args:
            root_dir (string): Répertoire contenant NORMAL/ et PNEUMONIA/
            transform (callable, optional): Transformations à appliquer
        """
        self.root_dir = root_dir
        self.transform = transform
        self.images = []
        self.labels = []
        
        # Charger les images NORMAL (label 0)
        normal_dir = os.path.join(root_dir, 'NORMAL')
        if os.path.exists(normal_dir):
            for img_name in os.listdir(normal_dir):
                if img_name.endswith(('.jpeg', '.jpg', '.png')):
                    self.images.append(os.path.join(normal_dir, img_name))
                    self.labels.append(0)
        
        # Charger les images PNEUMONIA (label 1)
        pneumonia_dir = os.path.join(root_dir, 'PNEUMONIA')
        if os.path.exists(pneumonia_dir):
            for img_name in os.listdir(pneumonia_dir):
                if img_name.endswith(('.jpeg', '.jpg', '.png')):
                    self.images.append(os.path.join(pneumonia_dir, img_name))
                    self.labels.append(1)
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


def get_transforms(mode='train'):
    """
    Retourne les transformations selon le mode (train, val, test)
    
    Args:
        mode (str): 'train', 'val', ou 'test'
    
    Returns:
        transforms.Compose: Composition de transformations
    """
    if mode == 'train':
        # Augmentation de données pour l'entraînement
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    else:
        # Pas d'augmentation pour validation et test
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])


def get_dataloaders(data_dir, batch_size=32, num_workers=4):
    """
    Crée les dataloaders pour train, val et test
    
    Args:
        data_dir (str): Répertoire racine contenant train/, val/, test/
        batch_size (int): Taille du batch
        num_workers (int): Nombre de workers pour le chargement
    
    Returns:
        dict: Dictionnaire contenant les dataloaders et les datasets
    """
    # Créer les datasets
    train_dataset = PneumoniaDataset(
        root_dir=os.path.join(data_dir, 'train'),
        transform=get_transforms('train')
    )
    
    val_dataset = PneumoniaDataset(
        root_dir=os.path.join(data_dir, 'val'),
        transform=get_transforms('val')
    )
    
    test_dataset = PneumoniaDataset(
        root_dir=os.path.join(data_dir, 'test'),
        transform=get_transforms('test')
    )
    
    # pin_memory seulement si CUDA est disponible
    use_pin_memory = torch.cuda.is_available()
    
    # Créer les dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin_memory
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory
    )
    
    print(f"Nombre d'images - Train: {len(train_dataset)}, "
          f"Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    
    # Calculer la distribution des classes
    train_normal = sum(1 for label in train_dataset.labels if label == 0)
    train_pneumonia = sum(1 for label in train_dataset.labels if label == 1)
    print(f"Distribution Train - Normal: {train_normal}, Pneumonie: {train_pneumonia}")
    
    return {
        'train_loader': train_loader,
        'val_loader': val_loader,
        'test_loader': test_loader,
        'train_dataset': train_dataset,
        'val_dataset': val_dataset,
        'test_dataset': test_dataset
    }


if __name__ == '__main__':
    # Test du dataset
    data_dir = 'chest_Xray'
    dataloaders = get_dataloaders(data_dir, batch_size=8)
    
    # Afficher un batch
    images, labels = next(iter(dataloaders['train_loader']))
    print(f"Batch shape: {images.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Labels: {labels}")
