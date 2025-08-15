import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def visualize_loss(train_losses, val_losses, save_path=None):
    """
    Visualize training and validation losses.
    
    Args:
        train_losses: List of training losses
        val_losses: List of validation losses
        save_path: Path to save the plot
    """
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    
    if save_path:
        plt.savefig(save_path)
    
    plt.show()

def evaluate_predictions(true_values, predictions):
    """
    Evaluate predictions using various metrics.
    
    Args:
        true_values: True values
        predictions: Predicted values
        
    Returns:
        dict: Dictionary of evaluation metrics
    """
    mse = mean_squared_error(true_values, predictions)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(true_values, predictions)
    r2 = r2_score(true_values, predictions)
    
    return {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2
    }

def save_predictions(bench_files, recipes, predictions, output_file):
    """
    Save predictions to a CSV file.
    
    Args:
        bench_files: List of bench file paths
        recipes: List of recipe commands
        predictions: List of predictions
        output_file: Path to save the predictions
    """
    # Create DataFrame
    df = pd.DataFrame({
        'recipe': recipes,
        'prediction': predictions
    })
    
    # Save to CSV
    df.to_csv(output_file, index=False)
    
    print(f"Predictions saved to {output_file}")

def load_model(model_path, model_class, device=None):
    """
    Load a trained model.
    
    Args:
        model_path: Path to the trained model
        model_class: Model class
        device: Device to load the model on
        
    Returns:
        torch.nn.Module: Loaded model
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = model_class().to(device)
    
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
        return None
    
    return model

def list_checkpoints(checkpoint_dir):
    """
    List all available checkpoints in a directory.
    
    Args:
        checkpoint_dir: Directory containing checkpoints
        
    Returns:
        list: List of checkpoint paths sorted by epoch
    """
    if not os.path.exists(checkpoint_dir):
        print(f"Checkpoint directory {checkpoint_dir} does not exist")
        return []
    
    checkpoints = [f for f in os.listdir(checkpoint_dir) if f.startswith('checkpoint_epoch_') and f.endswith('.pth')]
    
    # Sort by epoch number
    checkpoints.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))
    
    return [os.path.join(checkpoint_dir, cp) for cp in checkpoints]

def get_latest_checkpoint(checkpoint_dir):
    """
    Get the latest checkpoint from a directory.
    
    Args:
        checkpoint_dir: Directory containing checkpoints
        
    Returns:
        str: Path to the latest checkpoint
    """
    checkpoints = list_checkpoints(checkpoint_dir)
    
    if not checkpoints:
        return None
    
    return checkpoints[-1]
