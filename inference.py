import os
import argparse
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from models import AIGRecipeModel
from aig_parser import bench_to_pytorch_geometric
from dataset import load_vocabulary
from utils import evaluate_predictions
from config import MODEL_CONFIG, PATHS

def parse_recipe_command(command_str, vocabulary):
    """
    Parse a synthesis recipe command string into a numerical representation.
    
    Args:
        command_str: String representation of the synthesis command
        vocabulary: Dictionary mapping commands to indices
        
    Returns:
        torch.Tensor: Numerical representation of the recipe (1x20)
    """
    # Handle NaN values
    if pd.isna(command_str):
        return torch.zeros(20)
        
    # Split command string into individual commands
    commands = str(command_str).strip().split(';')
    commands = [cmd.strip() for cmd in commands if cmd.strip()]
    
    # Create a fixed-length representation (1x20)
    recipe_vector = torch.zeros(20)
    
    # Fill the vector with command indices from the vocabulary
    for i, cmd in enumerate(commands[:20]):  # Limit to 20 commands
        if cmd in vocabulary:
            recipe_vector[i] = vocabulary[cmd]
        else:
            print(f"Warning: Command '{cmd}' not in vocabulary")
    
    return recipe_vector

def predict_single(model, graph_data, recipe, device):
    """
    Make a prediction for a single recipe.
    
    Args:
        model: Trained model
        graph_data: Graph data
        recipe: Recipe tensor
        device: Device to run inference on
        
    Returns:
        float: Predicted QoR
    """
    model.eval()
    
    # Move data to device
    graph_data = graph_data.to(device)
    recipe = recipe.unsqueeze(0).to(device)  # Add batch dimension
    
    # Make prediction
    with torch.no_grad():
        output = model(graph_data, recipe)
    
    return output.item()

def batch_predict(model, graph_data, recipes, device, batch_size=64):
    """
    Make predictions for multiple recipes in batches.
    """
    model.eval()
    predictions = []
    
    # Move graph data to device
    graph_data = graph_data.to(device)
    
    # Process recipes individually to avoid batch size mismatch
    for recipe in recipes:
        recipe_tensor = recipe.unsqueeze(0).to(device)  # Add batch dimension (1, 20)
        
        # Make prediction
        with torch.no_grad():
            output = model(graph_data, recipe_tensor)
        
        # Add prediction to list
        predictions.append(output.item())
    
    return predictions

def main():
    parser = argparse.ArgumentParser(description='Inference with AIG-Recipe model')
    parser.add_argument('--model_path', type=str, required=True, help='Path to the trained model')
    parser.add_argument('--bench_file', type=str, default=PATHS['bench_file'], help='Path to the bench file')
    parser.add_argument('--csv_file', type=str, required=True, help='CSV file with recipes for inference')
    parser.add_argument('--vocab_path', type=str, default=PATHS['vocab_path'], help='Path to vocabulary file')
    parser.add_argument('--output_file', type=str, required=True, help='Path to save predictions')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size for inference')
    parser.add_argument('--target_col', type=str, default='qor', help='Target column name (for evaluation if available)')
    args = parser.parse_args()
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Check if files exist
    if not os.path.exists(args.model_path):
        raise ValueError(f"Model file '{args.model_path}' does not exist")
    
    if not os.path.exists(args.bench_file):
        raise ValueError(f"Bench file '{args.bench_file}' does not exist")
    
    if not os.path.exists(args.csv_file):
        raise ValueError(f"CSV file '{args.csv_file}' does not exist")
    
    if not os.path.exists(args.vocab_path):
        raise ValueError(f"Vocabulary file '{args.vocab_path}' does not exist")
    
    # Load vocabulary
    vocabulary = load_vocabulary(args.vocab_path)
    
    # Load model
    model = AIGRecipeModel(
        node_feature_dim=MODEL_CONFIG['node_feature_dim'],
        node_hidden_dim=MODEL_CONFIG['node_hidden_dim'],
        recipe_dim=MODEL_CONFIG['recipe_dim'],
        recipe_embed_dim=MODEL_CONFIG['recipe_embed_dim']
    ).to(device)
    
    # Check if it's a checkpoint or just model state dict
    try:
        checkpoint = torch.load(args.model_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded model from checkpoint at epoch {checkpoint['epoch']+1}")
        else:
            model.load_state_dict(checkpoint)
            print("Loaded model state dict")
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    # Process bench file
    try:
        print(f"Processing bench file: {args.bench_file}")
        graph_data = bench_to_pytorch_geometric(args.bench_file)
        print("Successfully processed bench file")
    except Exception as e:
        print(f"Error processing bench file: {e}")
        return
    
    # Load CSV with recipes
    try:
        recipes_df = pd.read_csv(args.csv_file)
        print(f"Loaded {len(recipes_df)} recipes from CSV")
        print(f"CSV columns: {recipes_df.columns.tolist()}")
    except Exception as e:
        print(f"Error loading CSV file: {e}")
        return
    
    # Check if 'command' column exists
    if 'command' not in recipes_df.columns:
        raise ValueError(f"CSV file must contain a 'command' column. Available columns: {recipes_df.columns.tolist()}")
    
    # Process recipes
    recipe_tensors = []
    print("Processing recipes...")
    for cmd in tqdm(recipes_df['command']):
        recipe_tensors.append(parse_recipe_command(cmd, vocabulary))
    
    # Make predictions
    print("Making predictions...")
    predictions = batch_predict(model, graph_data, recipe_tensors, device, args.batch_size)
    
    # Add predictions to DataFrame
    recipes_df['predicted_qor'] = predictions
    
    # Evaluate if target column exists
    if args.target_col in recipes_df.columns:
        true_values = recipes_df[args.target_col].values
        metrics = evaluate_predictions(true_values, predictions)
        print("\nEvaluation Metrics:")
        for metric, value in metrics.items():
            print(f"{metric}: {value:.6f}")
    
    # Save predictions
    recipes_df.to_csv(args.output_file, index=False)
    print(f"Predictions saved to {args.output_file}")
    
    # Print some example predictions
    print("\nExample Predictions:")
    num_examples = min(5, len(recipes_df))
    for i in range(num_examples):
        cmd = recipes_df['command'].iloc[i]
        pred = recipes_df['predicted_qor'].iloc[i]
        true_val = recipes_df[args.target_col].iloc[i] if args.target_col in recipes_df.columns else "N/A"
        print(f"Recipe: {cmd[:50]}{'...' if len(cmd) > 50 else ''}")
        print(f"Predicted QoR: {pred:.6f}")
        print(f"True QoR: {true_val}")
        print("-" * 80)

if __name__ == '__main__':
    main()
