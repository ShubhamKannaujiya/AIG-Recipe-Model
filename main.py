import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import random_split
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from models import AIGRecipeModel
from dataset import AIGRecipeDataset, create_dataloader, generate_vocabulary_from_csv, save_vocabulary, load_vocabulary
from train import train, evaluate, save_checkpoint
from utils import visualize_loss, evaluate_predictions, save_predictions
from config import MODEL_CONFIG, TRAIN_CONFIG, DATASET_CONFIG, PATHS

def main():
    # Parse arguments
    parser = argparse.ArgumentParser(description='AIG-Recipe model training and inference')
    parser.add_argument('--mode', type=str, choices=['train', 'test', 'predict'], default='train',
                        help='Mode: train, test, or predict')
    parser.add_argument('--bench_file', type=str, default=PATHS['bench_file'],
                        help='Path to the .bench file')
    parser.add_argument('--csv_file', type=str, default=PATHS['csv_file'],
                        help='CSV file with recipes and targets')
    parser.add_argument('--target_col', type=str, default='delay',
                        help='Target column (delay or area)')
    parser.add_argument('--vocab_path', type=str, default=PATHS['vocab_path'],
                        help='Path to save/load vocabulary')
    parser.add_argument('--model_path', type=str, default=None,
                        help='Path to the trained model (for test and predict modes)')
    parser.add_argument('--output_file', type=str, default=None,
                        help='File to save predictions (for predict mode)')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume training from')
    args = parser.parse_args()
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create directories if they don't exist
    os.makedirs(PATHS['save_dir'], exist_ok=True)
    os.makedirs(os.path.join(PATHS['save_dir'], 'checkpoints'), exist_ok=True)
    os.makedirs(PATHS['log_dir'], exist_ok=True)
    os.makedirs(os.path.dirname(args.vocab_path), exist_ok=True)
    
    # Check if data paths exist
    if not os.path.exists(args.bench_file):
        raise ValueError(f"Bench file '{args.bench_file}' does not exist")
    
    if not os.path.exists(args.csv_file):
        raise ValueError(f"CSV file '{args.csv_file}' does not exist")
    
    # Generate vocabulary from CSV or load existing one
    if os.path.exists(args.vocab_path):
        try:
            vocabulary = load_vocabulary(args.vocab_path)
        except Exception as e:
            print(f"Error loading vocabulary: {e}")
            print("Generating new vocabulary...")
            vocabulary = generate_vocabulary_from_csv(args.csv_file)
            save_vocabulary(vocabulary, args.vocab_path)
    else:
        vocabulary = generate_vocabulary_from_csv(args.csv_file)
        save_vocabulary(vocabulary, args.vocab_path)
    
    # Create dataset
    try:
        dataset = AIGRecipeDataset(args.bench_file, args.csv_file, args.target_col, vocabulary)
        print(f"Dataset size: {len(dataset)}")
        
        if len(dataset) == 0:
            raise ValueError("Dataset is empty")
    except Exception as e:
        print(f"Error creating dataset: {e}")
        return
    
    if args.mode == 'train':
        # Split dataset into train, validation, and test sets
        train_size = int(DATASET_CONFIG['train_ratio'] * len(dataset))
        val_size = int(DATASET_CONFIG['val_ratio'] * len(dataset))
        test_size = len(dataset) - train_size - val_size
        
        if train_size == 0 or val_size == 0 or test_size == 0:
            raise ValueError(f"Dataset too small to split: train={train_size}, val={val_size}, test={test_size}")
        
        train_dataset, val_dataset, test_dataset = random_split(
            dataset, [train_size, val_size, test_size])
        
        # Create data loaders
        train_loader = create_dataloader(train_dataset, TRAIN_CONFIG['batch_size'], shuffle=True)
        val_loader = create_dataloader(val_dataset, TRAIN_CONFIG['batch_size'])
        test_loader = create_dataloader(test_dataset, TRAIN_CONFIG['batch_size'])
        
        # Initialize model
        model = AIGRecipeModel(
            node_feature_dim=MODEL_CONFIG['node_feature_dim'],
            node_hidden_dim=MODEL_CONFIG['node_hidden_dim'],
            recipe_dim=MODEL_CONFIG['recipe_dim'],
            recipe_embed_dim=MODEL_CONFIG['recipe_embed_dim']
        ).to(device)
        
        # Define loss function and optimizer
        criterion = nn.MSELoss()
        optimizer = optim.Adam(
            model.parameters(),
            lr=TRAIN_CONFIG['learning_rate'],
            weight_decay=TRAIN_CONFIG['weight_decay']
        )
        
        # Initialize training variables
        start_epoch = 0
        train_losses = []
        val_losses = []
        best_val_loss = float('inf')
        
        # Resume training from checkpoint if specified
        if args.resume:
            if os.path.exists(args.resume):
                print(f"Loading checkpoint from {args.resume}")
                checkpoint = torch.load(args.resume, map_location=device)
                model.load_state_dict(checkpoint['model_state_dict'])
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                start_epoch = checkpoint['epoch'] + 1
                train_losses = checkpoint.get('train_losses', [])
                val_losses = checkpoint.get('val_losses', [])
                best_val_loss = checkpoint.get('best_val_loss', float('inf'))
                print(f"Resuming from epoch {start_epoch}")
            else:
                print(f"Checkpoint {args.resume} not found, starting from scratch")
        
        # Training loop
        for epoch in range(start_epoch, TRAIN_CONFIG['epochs']):
            # Train
            train_loss = train(model, train_loader, optimizer, criterion, device)
            train_losses.append(train_loss)
            
            # Validate
            val_loss = evaluate(model, val_loader, criterion, device)
            val_losses.append(val_loss)
            
            # Print progress
            print(f'Epoch {epoch+1}/{TRAIN_CONFIG["epochs"]}, Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}')
            
            # Save checkpoint for every epoch
            checkpoint_path = os.path.join(PATHS['save_dir'], 'checkpoints', f'checkpoint_epoch_{epoch+1}.pth')
            save_checkpoint(model, optimizer, epoch, train_loss, val_loss, checkpoint_path)
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), os.path.join(PATHS['save_dir'], 'best_model.pth'))
                print(f"New best model saved with validation loss: {val_loss:.6f}")
        
        # Visualize losses
        visualize_loss(train_losses, val_losses, os.path.join(PATHS['log_dir'], 'loss_plot.png'))
        
        # Load best model and evaluate on test set
        model.load_state_dict(torch.load(os.path.join(PATHS['save_dir'], 'best_model.pth')))
        test_loss = evaluate(model, test_loader, criterion, device)
        print(f'Test Loss: {test_loss:.6f}')
    
    elif args.mode == 'test':
        # Load model
        model_path = args.model_path or os.path.join(PATHS['save_dir'], 'best_model.pth')
        
        if not os.path.exists(model_path):
            raise ValueError(f"Model file '{model_path}' does not exist")
        
        model = AIGRecipeModel(
            node_feature_dim=MODEL_CONFIG['node_feature_dim'],
            node_hidden_dim=MODEL_CONFIG['node_hidden_dim'],
            recipe_dim=MODEL_CONFIG['recipe_dim'],
            recipe_embed_dim=MODEL_CONFIG['recipe_embed_dim']
        ).to(device)
        
        # Check if it's a checkpoint or just model state dict
        try:
            checkpoint = torch.load(model_path, map_location=device)
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
                print(f"Loaded model from checkpoint at epoch {checkpoint['epoch']+1}")
            else:
                model.load_state_dict(checkpoint)
                print("Loaded model state dict")
        except Exception as e:
            print(f"Error loading model: {e}")
            return
        
        # Create test loader
        test_loader = create_dataloader(dataset, TRAIN_CONFIG['batch_size'])
        
        # Evaluate on test set
        criterion = nn.MSELoss()
        test_loss = evaluate(model, test_loader, criterion, device)
        print(f'Test Loss: {test_loss:.6f}')
    
    elif args.mode == 'predict':
        # Load model
        model_path = args.model_path or os.path.join(PATHS['save_dir'], 'best_model.pth')
        
        if not os.path.exists(model_path):
            raise ValueError(f"Model file '{model_path}' does not exist")
        
        model = AIGRecipeModel(
            node_feature_dim=MODEL_CONFIG['node_feature_dim'],
            node_hidden_dim=MODEL_CONFIG['node_hidden_dim'],
            recipe_dim=MODEL_CONFIG['recipe_dim'],
            recipe_embed_dim=MODEL_CONFIG['recipe_embed_dim']
        ).to(device)
        
        # Check if it's a checkpoint or just model state dict
        try:
            checkpoint = torch.load(model_path, map_location=device)
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
                print(f"Loaded model from checkpoint at epoch {checkpoint['epoch']+1}")
            else:
                model.load_state_dict(checkpoint)
                print("Loaded model state dict")
        except Exception as e:
            print(f"Error loading model: {e}")
            return
        
        # Create test loader with batch size 1 for predictions
        test_loader = create_dataloader(dataset, 1, shuffle=False)
        
        # Make predictions
        model.eval()
        predictions = []
        true_values = []
        recipes = []
        
        with torch.no_grad():
            for i, (graph_data, recipe, target) in enumerate(test_loader):
                # Move data to device
                graph_data = graph_data.to(device)
                recipe = recipe.to(device)
                
                # Make prediction
                output = model(graph_data, recipe)
                
                # Store prediction and true value
                predictions.append(output.item())
                true_values.append(target.item())
                recipes.append(dataset.recipes_df['command'].iloc[i])
                
                if (i + 1) % 100 == 0:
                    print(f"Processed {i + 1}/{len(test_loader)} samples")
        
        # Evaluate predictions
        metrics = evaluate_predictions(true_values, predictions)
        for metric, value in metrics.items():
            print(f"{metric}: {value:.6f}")
        
        # Save predictions
        if args.output_file:
            results = pd.DataFrame({
                'recipe': recipes,
                'true_value': true_values,
                'prediction': predictions
            })
            results.to_csv(args.output_file, index=False)
            print(f"Predictions saved to {args.output_file}")

if __name__ == '__main__':
    main()
