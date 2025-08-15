import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import random_split
import os
import argparse
import json
from models import AIGRecipeModel
from dataset import AIGRecipeDataset, create_dataloader, generate_vocabulary_from_csv, save_vocabulary, load_vocabulary

def train(model, train_loader, optimizer, criterion, device):
    """
    Train the model for one epoch.
    Modified to handle a single graph for all samples.
    """
    model.train()
    total_loss = 0
    total_samples = 0
    
    for batch in train_loader:
        # Unpack the batch
        graph_data, recipe, target = batch
        
        # Move data to device
        graph_data = graph_data.to(device)
        recipe = recipe.to(device)
        target = target.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        output = model(graph_data, recipe)
        
        # Calculate loss
        loss = criterion(output, target)
        
        # Backward pass and optimization
        loss.backward()
        optimizer.step()
        
        batch_size = recipe.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size
    
    return total_loss / total_samples

def evaluate(model, data_loader, criterion, device):
    """
    Evaluate the model on a dataset.
    Modified to handle a single graph for all samples.
    """
    model.eval()
    total_loss = 0
    total_samples = 0
    
    with torch.no_grad():
        for batch in data_loader:
            # Unpack the batch
            graph_data, recipe, target = batch
            
            # Move data to device
            graph_data = graph_data.to(device)
            recipe = recipe.to(device)
            target = target.to(device)
            
            # Forward pass
            output = model(graph_data, recipe)
            
            # Calculate loss
            loss = criterion(output, target)
            
            batch_size = recipe.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
    
    return total_loss / total_samples

def save_checkpoint(model, optimizer, epoch, train_loss, val_loss, save_path):
    """
    Save a checkpoint of the model.
    
    Args:
        model: The model to save
        optimizer: The optimizer state
        epoch: Current epoch number
        train_loss: Training loss for the epoch
        val_loss: Validation loss for the epoch
        save_path: Path to save the checkpoint
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss': train_loss,
        'val_loss': val_loss
    }
    torch.save(checkpoint, save_path)
    print(f"Checkpoint saved to {save_path}")

def main():
    # Parse arguments
    parser = argparse.ArgumentParser(description='Train AIG-Recipe model')
    parser.add_argument('--bench_file', type=str, required=True, help='Path to the .bench file')
    parser.add_argument('--csv_file', type=str, required=True, help='CSV file with recipes and targets')
    parser.add_argument('--target_col', type=str, default='qor', help='Target column (qor, delay, or area)')
    parser.add_argument('--vocab_path', type=str, default='models/vocabulary.json', help='Path to save/load vocabulary')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--save_dir', type=str, default='models', help='Directory to save models')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume training from')
    args = parser.parse_args()
    
    # Create save directory if it doesn't exist
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(os.path.join(args.save_dir, 'checkpoints'), exist_ok=True)
    os.makedirs(os.path.dirname(args.vocab_path), exist_ok=True)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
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
    
    # Create dataset with the vocabulary
    try:
        dataset = AIGRecipeDataset(args.bench_file, args.csv_file, args.target_col, vocabulary)
        print(f"Dataset size: {len(dataset)}")
        
        if len(dataset) == 0:
            raise ValueError("Dataset is empty")
    except Exception as e:
        print(f"Error creating dataset: {e}")
        return
    
    # Split dataset into train, validation, and test sets
    train_size = int(0.7 * len(dataset))
    val_size = int(0.15 * len(dataset))
    test_size = len(dataset) - train_size - val_size
    
    if train_size == 0 or val_size == 0 or test_size == 0:
        raise ValueError(f"Dataset too small to split: train={train_size}, val={val_size}, test={test_size}")
    
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size])
    
    # Create data loaders
    train_loader = create_dataloader(train_dataset, args.batch_size, shuffle=True)
    val_loader = create_dataloader(val_dataset, args.batch_size)
    test_loader = create_dataloader(test_dataset, args.batch_size)
    
    # Initialize model
    model = AIGRecipeModel().to(device)
    
    # Define loss function and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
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
    for epoch in range(start_epoch, args.epochs):
        # Train
        train_loss = train(model, train_loader, optimizer, criterion, device)
        train_losses.append(train_loss)
        
        # Validate
        val_loss = evaluate(model, val_loader, criterion, device)
        val_losses.append(val_loss)
        
        # Print progress
        print(f'Epoch {epoch+1}/{args.epochs}, Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}')
        
        # Save checkpoint for every epoch
        checkpoint_path = os.path.join(args.save_dir, 'checkpoints', f'checkpoint_epoch_{epoch+1}.pth')
        save_checkpoint(model, optimizer, epoch, train_loss, val_loss, checkpoint_path)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(args.save_dir, 'best_model.pth'))
            print(f"New best model saved with validation loss: {val_loss:.6f}")
    
    # Save training history
    history = {
        'train_loss': train_losses,
        'val_loss': val_losses
    }
    with open(os.path.join(args.save_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f)
    
    # Load best model and evaluate on test set
    model.load_state_dict(torch.load(os.path.join(args.save_dir, 'best_model.pth')))
    test_loss = evaluate(model, test_loader, criterion, device)
    print(f'Test Loss: {test_loss:.6f}')

if __name__ == '__main__':
    main()
