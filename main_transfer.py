"""
Script principal pour l'entraînement avec Transfer Learning
"""
import torch
import argparse
import os

from dataset import get_dataloaders
from model_transfer import create_transfer_model
from train import Trainer, load_checkpoint
from evaluate import Evaluator, plot_training_history


def main(args):
    """Fonction principale"""
    
    # Configuration
    print("\n" + "="*70)
    print(" DÉTECTION DE PNEUMONIE - TRANSFER LEARNING")
    print("="*70)
    print(f"\nConfiguration:")
    print(f"  Modèle: {args.model_type.upper()}")
    print(f"  Data directory: {args.data_dir}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Freeze backbone: {args.freeze}")
    print(f"  Device: {args.device}")
    print(f"  Mode: {args.mode}")
    print("="*70 + "\n")
    
    # Vérifier que le répertoire de données existe
    if not os.path.exists(args.data_dir):
        print(f"❌ Erreur: Le répertoire {args.data_dir} n'existe pas")
        return
    
    # Device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    print(f"Device utilisé: {device}")
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA version: {torch.version.cuda}")
    print()
    
    # Charger les données
    print("Chargement des données...")
    dataloaders = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    print()
    
    # Créer le modèle
    print("Création du modèle...")
    model = create_transfer_model(
        model_type=args.model_type,
        device=device,
        freeze_backbone=args.freeze,
        dropout_rate=args.dropout
    )
    print()
    
    # Mode entraînement
    if args.mode == 'train':
        # Utiliser test_loader pour validation (plus d'images)
        print("ℹ️  Utilisation du test set pour la validation (plus d'images)")
        print()
        
        # Créer le trainer
        trainer = Trainer(
            model=model,
            train_loader=dataloaders['train_loader'],
            val_loader=dataloaders['test_loader'],
            device=device,
            learning_rate=args.lr,
            weight_decay=args.weight_decay
        )
        
        # Entraîner
        history = trainer.train(
            num_epochs=args.epochs,
            save_path=args.checkpoint,
            early_stopping_patience=args.patience
        )
        
        # Fine-tuning si demandé
        if args.finetune and args.freeze:
            print("\n" + "="*70)
            print(" PHASE 2: FINE-TUNING (Unfreeze backbone)")
            print("="*70 + "\n")
            
            # Unfreeze le backbone
            if hasattr(model, 'unfreeze_backbone'):
                model.unfreeze_backbone()
                print(f"✓ Backbone unfreezé")
                print(f"  Nouveaux paramètres entraînables: {model.get_num_params():,}")
            
            # Réduire le learning rate pour le fine-tuning
            finetune_lr = args.lr / 10
            print(f"  Learning rate réduit: {finetune_lr}")
            print()
            
            # Nouveau trainer avec LR réduit
            trainer_ft = Trainer(
                model=model,
                train_loader=dataloaders['train_loader'],
                val_loader=dataloaders['test_loader'],
                device=device,
                learning_rate=finetune_lr,
                weight_decay=args.weight_decay
            )
            
            # Continuer l'entraînement
            history_ft = trainer_ft.train(
                num_epochs=args.finetune_epochs,
                save_path=args.checkpoint.replace('.pth', '_finetuned.pth'),
                early_stopping_patience=args.patience
            )
            
            # Fusionner les historiques
            for key in history:
                history[key].extend(history_ft[key])
        
        # Tracer l'historique
        plot_training_history(history, 'training_history_transfer.png')
        
        # Évaluer sur le test set
        print("\nÉvaluation sur l'ensemble de test...")
        evaluator = Evaluator(model, dataloaders['test_loader'], device)
        metrics = evaluator.evaluate(save_plots=True)
    
    # Mode évaluation seulement
    elif args.mode == 'eval':
        # Charger le checkpoint
        if not os.path.exists(args.checkpoint):
            print(f"❌ Erreur: Le checkpoint {args.checkpoint} n'existe pas")
            return
        
        checkpoint = load_checkpoint(model, args.checkpoint, device)
        
        # Évaluer
        evaluator = Evaluator(model, dataloaders['test_loader'], device)
        metrics = evaluator.evaluate(save_plots=True)
    
    # Mode prédiction
    elif args.mode == 'predict':
        # Charger le checkpoint
        if not os.path.exists(args.checkpoint):
            print(f"❌ Erreur: Le checkpoint {args.checkpoint} n'existe pas")
            return
        
        checkpoint = load_checkpoint(model, args.checkpoint, device)
        
        # Faire des prédictions sur le test set
        evaluator = Evaluator(model, dataloaders['test_loader'], device)
        y_true, y_pred, y_proba = evaluator.predict()
        
        print(f"\nPrédictions effectuées sur {len(y_true)} images")
        print(f"  Normal prédits: {(y_pred == 0).sum()}")
        print(f"  Pneumonie prédits: {(y_pred == 1).sum()}")
    
    print("\n" + "="*70)
    print(" TERMINÉ")
    print("="*70 + "\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Détection de pneumonie avec Transfer Learning')
    
    # Modèle
    parser.add_argument('--model_type', type=str, default='efficientnet',
                        choices=['efficientnet', 'resnet'],
                        help='Type de modèle pré-entraîné')
    parser.add_argument('--freeze', action='store_true', default=True,
                        help='Freeze le backbone pré-entraîné')
    parser.add_argument('--no-freeze', dest='freeze', action='store_false',
                        help='Ne pas freeze le backbone')
    parser.add_argument('--finetune', action='store_true',
                        help='Faire du fine-tuning après le training initial')
    parser.add_argument('--finetune_epochs', type=int, default=10,
                        help='Nombre d\'époques pour le fine-tuning')
    
    # Données
    parser.add_argument('--data_dir', type=str, default='chest_Xray',
                        help='Répertoire contenant les données')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Taille du batch')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Nombre de workers pour le chargement')
    
    # Modèle
    parser.add_argument('--dropout', type=float, default=0.3,
                        help='Taux de dropout')
    
    # Entraînement
    parser.add_argument('--mode', type=str, default='train',
                        choices=['train', 'eval', 'predict'],
                        help='Mode: train, eval ou predict')
    parser.add_argument('--epochs', type=int, default=20,
                        help='Nombre d\'époques (moins que from scratch)')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='Weight decay (L2 regularization)')
    parser.add_argument('--patience', type=int, default=5,
                        help='Patience pour l\'early stopping')
    
    # Sauvegarde
    parser.add_argument('--checkpoint', type=str, default='best_model_transfer.pth',
                        help='Chemin du checkpoint')
    
    # Device
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cuda', 'cpu'],
                        help='Device à utiliser')
    
    args = parser.parse_args()
    main(args)
