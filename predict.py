"""
Script pour faire une prédiction sur une seule image
"""
import torch
from PIL import Image
import argparse
import matplotlib.pyplot as plt
import numpy as np

from model import create_model
from train import load_checkpoint
from dataset import get_transforms


def predict_single_image(model, image_path, device, threshold=0.5):
    """
    Fait une prédiction sur une seule image
    
    Args:
        model: Modèle PyTorch
        image_path: Chemin vers l'image
        device: Device
        threshold: Seuil de classification
    
    Returns:
        dict: Résultats de la prédiction
    """
    # Charger et prétraiter l'image
    transform = get_transforms('test')
    image = Image.open(image_path).convert('RGB')
    original_size = image.size
    
    # Appliquer les transformations
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    # Prédiction
    model.eval()
    with torch.no_grad():
        output = model(input_tensor)
        probability = torch.sigmoid(output).item()
        prediction = 1 if probability > threshold else 0
    
    return {
        'image': image,
        'prediction': prediction,
        'probability': probability,
        'label': 'PNEUMONIE' if prediction == 1 else 'NORMAL',
        'confidence': probability if prediction == 1 else (1 - probability),
        'original_size': original_size
    }


def visualize_prediction(result, save_path=None):
    """
    Visualise le résultat de la prédiction
    
    Args:
        result: Dictionnaire retourné par predict_single_image
        save_path: Chemin de sauvegarde (optionnel)
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Afficher l'image
    ax.imshow(result['image'])
    ax.axis('off')
    
    # Titre avec prédiction
    color = 'red' if result['prediction'] == 1 else 'green'
    title = f"Prédiction: {result['label']}\n"
    title += f"Confiance: {result['confidence']*100:.1f}%\n"
    title += f"Probabilité Pneumonie: {result['probability']*100:.1f}%"
    
    ax.set_title(title, fontsize=16, fontweight='bold', color=color, pad=20)
    
    # Ajouter une barre de probabilité
    fig.text(0.5, 0.05, 
             f"Taille originale: {result['original_size'][0]}x{result['original_size'][1]}", 
             ha='center', fontsize=10, style='italic')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Prédiction sauvegardée: {save_path}")
    else:
        plt.show()
    
    plt.close()


def predict_batch_images(model, image_paths, device, threshold=0.5, save_dir='predictions'):
    """
    Fait des prédictions sur plusieurs images
    
    Args:
        model: Modèle PyTorch
        image_paths: Liste de chemins d'images
        device: Device
        threshold: Seuil de classification
        save_dir: Répertoire de sauvegarde
    """
    import os
    
    # Créer le répertoire de sauvegarde
    os.makedirs(save_dir, exist_ok=True)
    
    results = []
    print(f"\nPrédiction sur {len(image_paths)} images...\n")
    
    for i, img_path in enumerate(image_paths):
        print(f"[{i+1}/{len(image_paths)}] {img_path}")
        
        try:
            result = predict_single_image(model, img_path, device, threshold)
            results.append(result)
            
            print(f"  → {result['label']} (confiance: {result['confidence']*100:.1f}%)")
            
            # Sauvegarder la visualisation
            save_path = os.path.join(save_dir, f"prediction_{i+1}.png")
            visualize_prediction(result, save_path)
            
        except Exception as e:
            print(f"  ✗ Erreur: {e}")
    
    # Résumé
    print(f"\n{'='*60}")
    print(f"RÉSUMÉ")
    print(f"{'='*60}")
    print(f"Total d'images: {len(results)}")
    print(f"Normal prédits: {sum(1 for r in results if r['prediction'] == 0)}")
    print(f"Pneumonie prédits: {sum(1 for r in results if r['prediction'] == 1)}")
    print(f"Confiance moyenne: {np.mean([r['confidence'] for r in results])*100:.1f}%")
    print(f"Résultats sauvegardés dans: {save_dir}")
    print(f"{'='*60}\n")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Prédiction sur une ou plusieurs images')
    parser.add_argument('--image', type=str, help='Chemin vers une image')
    parser.add_argument('--images', type=str, nargs='+', help='Chemins vers plusieurs images')
    parser.add_argument('--checkpoint', type=str, default='best_model.pth',
                       help='Chemin du checkpoint')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Seuil de classification')
    parser.add_argument('--device', type=str, default='auto',
                       choices=['auto', 'cuda', 'cpu'],
                       help='Device à utiliser')
    parser.add_argument('--save', type=str, help='Chemin de sauvegarde de la visualisation')
    parser.add_argument('--save_dir', type=str, default='predictions',
                       help='Répertoire de sauvegarde pour plusieurs images')
    
    args = parser.parse_args()
    
    # Device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    print(f"\n{'='*60}")
    print(f" PRÉDICTION DE PNEUMONIE")
    print(f"{'='*60}")
    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Seuil: {args.threshold}")
    print(f"{'='*60}\n")
    
    # Charger le modèle
    print("Chargement du modèle...")
    model = create_model(device=device)
    checkpoint = load_checkpoint(model, args.checkpoint, device)
    print()
    
    # Prédiction sur une image
    if args.image:
        print(f"Prédiction sur: {args.image}")
        result = predict_single_image(model, args.image, device, args.threshold)
        
        print(f"\nRÉSULTAT:")
        print(f"  Prédiction: {result['label']}")
        print(f"  Confiance: {result['confidence']*100:.1f}%")
        print(f"  Probabilité Pneumonie: {result['probability']*100:.1f}%")
        
        visualize_prediction(result, args.save)
    
    # Prédiction sur plusieurs images
    elif args.images:
        results = predict_batch_images(
            model, args.images, device, args.threshold, args.save_dir
        )
    
    else:
        print("❌ Erreur: Vous devez spécifier --image ou --images")
        parser.print_help()


if __name__ == '__main__':
    main()
