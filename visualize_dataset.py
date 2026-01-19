"""
Script utilitaire pour visualiser des exemples du dataset
"""
import matplotlib.pyplot as plt
import numpy as np
from dataset import get_dataloaders
import torch


def denormalize(tensor):
    """Dénormalise une image normalisée avec ImageNet stats"""
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return tensor * std + mean


def visualize_batch(dataloader, num_images=8, save_path='dataset_samples.png'):
    """
    Visualise un batch d'images du dataset
    
    Args:
        dataloader: DataLoader PyTorch
        num_images: Nombre d'images à afficher
        save_path: Chemin de sauvegarde
    """
    # Récupérer un batch
    images, labels = next(iter(dataloader))
    
    # Limiter au nombre demandé
    num_images = min(num_images, len(images))
    
    # Créer la figure
    fig, axes = plt.subplots(2, num_images // 2, figsize=(16, 6))
    axes = axes.flatten()
    
    for idx in range(num_images):
        # Dénormaliser l'image
        img = denormalize(images[idx])
        img = img.permute(1, 2, 0).cpu().numpy()
        img = np.clip(img, 0, 1)
        
        # Afficher
        axes[idx].imshow(img)
        label_name = 'PNEUMONIE' if labels[idx] == 1 else 'NORMAL'
        color = 'red' if labels[idx] == 1 else 'green'
        axes[idx].set_title(label_name, fontsize=12, fontweight='bold', color=color)
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Exemples sauvegardés: {save_path}")
    plt.close()


def display_dataset_info(dataloaders):
    """
    Affiche des informations détaillées sur le dataset
    
    Args:
        dataloaders: Dictionnaire contenant les dataloaders
    """
    print("\n" + "="*70)
    print(" INFORMATIONS SUR LE DATASET")
    print("="*70 + "\n")
    
    for split in ['train', 'val', 'test']:
        dataset = dataloaders[f'{split}_dataset']
        
        # Compter les classes
        num_normal = sum(1 for label in dataset.labels if label == 0)
        num_pneumonia = sum(1 for label in dataset.labels if label == 1)
        total = len(dataset)
        
        print(f"{split.upper()}")
        print("-" * 70)
        print(f"  Total d'images: {total}")
        print(f"  Normal:         {num_normal:5d} ({num_normal/total*100:.1f}%)")
        print(f"  Pneumonie:      {num_pneumonia:5d} ({num_pneumonia/total*100:.1f}%)")
        print(f"  Ratio:          {num_pneumonia/num_normal:.2f} (Pneumonie/Normal)")
        print()
    
    print("="*70 + "\n")


def analyze_image_sizes(dataset, num_samples=100):
    """
    Analyse les tailles originales des images
    
    Args:
        dataset: Dataset PyTorch
        num_samples: Nombre d'échantillons à analyser
    """
    from PIL import Image
    
    sizes = []
    num_samples = min(num_samples, len(dataset))
    
    print(f"Analyse de {num_samples} images...")
    for i in range(num_samples):
        img_path = dataset.images[i]
        with Image.open(img_path) as img:
            sizes.append(img.size)
    
    sizes = np.array(sizes)
    widths = sizes[:, 0]
    heights = sizes[:, 1]
    
    print("\nTailles originales des images:")
    print(f"  Largeur  - Min: {widths.min()}, Max: {widths.max()}, Moyenne: {widths.mean():.0f}")
    print(f"  Hauteur  - Min: {heights.min()}, Max: {heights.max()}, Moyenne: {heights.mean():.0f}")
    print(f"  Ratio moyen (W/H): {(widths/heights).mean():.2f}")


if __name__ == '__main__':
    # Charger les données
    print("Chargement du dataset...")
    dataloaders = get_dataloaders(
        data_dir='chest_Xray',
        batch_size=16,
        num_workers=0  # 0 pour éviter les problèmes sur certains systèmes
    )
    
    # Afficher les informations
    display_dataset_info(dataloaders)
    
    # Analyser les tailles d'images
    print("Analyse des tailles d'images...")
    analyze_image_sizes(dataloaders['train_dataset'], num_samples=100)
    print()
    
    # Visualiser des exemples de chaque split
    print("\nGénération des visualisations...")
    visualize_batch(dataloaders['train_loader'], num_images=8, save_path='train_samples.png')
    visualize_batch(dataloaders['val_loader'], num_images=8, save_path='val_samples.png')
    visualize_batch(dataloaders['test_loader'], num_images=8, save_path='test_samples.png')
    
    print("\n✓ Visualisations terminées!")
    print("Fichiers générés:")
    print("  - train_samples.png")
    print("  - val_samples.png")
    print("  - test_samples.png")
