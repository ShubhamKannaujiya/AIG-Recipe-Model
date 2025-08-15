"""
Configuration file for AIG-Recipe model.
"""

# Model configuration
MODEL_CONFIG = {
    'node_feature_dim': 4,  # 3 for node type + 1 for inverter information
    'node_hidden_dim': 64,
    'recipe_dim': 20,
    'recipe_embed_dim': 60
}

# Training configuration
TRAIN_CONFIG = {
    'batch_size': 1,  # Increased batch size for faster training
    'epochs': 100,
    'learning_rate': 0.001,
    'weight_decay': 1e-5
}

# Dataset configuration
DATASET_CONFIG = {
    'train_ratio': 0.7,
    'val_ratio': 0.15,
    'test_ratio': 0.15,
    'target_col': 'qor'  # Updated default target column
}

# Paths
PATHS = {
    'bench_file': 'data/circuit.bench',  # Path to the single bench file
    'csv_file': 'data/recipes.csv',
    'save_dir': 'models',
    'log_dir': 'logs',
    'vocab_path': 'models/vocabulary.json'
}
