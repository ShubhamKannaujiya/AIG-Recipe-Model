import os
import torch
import pandas as pd
import json
from collections import Counter
from torch_geometric.data import Dataset, DataLoader
from aig_parser import bench_to_pytorch_geometric

def generate_vocabulary_from_csv(csv_file_path):
    """
    Dynamically generate a vocabulary dictionary from commands in a CSV file.
    
    Args:
        csv_file_path: Path to the CSV file containing synthesis commands
        
    Returns:
        dict: A dictionary mapping commands to indices
    """
    # Read the CSV file
    df = pd.read_csv(csv_file_path)
    
    # Check if 'command' column exists
    if 'command' not in df.columns:
        raise ValueError(f"CSV file must contain a 'command' column. Available columns: {df.columns.tolist()}")
    
    # Extract commands from the 'command' column
    all_commands = []
    for cmd_str in df['command']:
        # Skip NaN values
        if pd.isna(cmd_str):
            continue
            
        # Split command string into individual commands
        commands = str(cmd_str).strip().split(';')
        # Add each command to the list
        all_commands.extend([cmd.strip() for cmd in commands if cmd.strip()])
    
    # Count frequency of each command
    command_counter = Counter(all_commands)
    
    # Create vocabulary dictionary, sorted by frequency (most common first)
    vocabulary = {cmd: idx for idx, (cmd, _) in enumerate(command_counter.most_common())}
    
    print(f"Generated vocabulary with {len(vocabulary)} unique commands")
    return vocabulary

def save_vocabulary(vocabulary, save_path):
    """
    Save the vocabulary to a JSON file.
    
    Args:
        vocabulary: Dictionary mapping commands to indices
        save_path: Path to save the vocabulary
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w') as f:
        json.dump(vocabulary, f, indent=2)
    print(f"Vocabulary saved to {save_path}")

def load_vocabulary(load_path):
    """
    Load the vocabulary from a JSON file.
    
    Args:
        load_path: Path to load the vocabulary from
        
    Returns:
        dict: A dictionary mapping commands to indices
    """
    with open(load_path, 'r') as f:
        vocabulary = json.load(f)
    print(f"Loaded vocabulary with {len(vocabulary)} commands")
    return vocabulary

class AIGRecipeDataset(Dataset):
    """
    Dataset class for AIG graphs and synthesis recipes.
    Modified to use a single graph for all recipes and support QoR target.
    """
    def __init__(self, bench_file, csv_file, target_col='qor', vocabulary=None, transform=None, pre_transform=None):
        super(AIGRecipeDataset, self).__init__(None, transform, pre_transform)
        self.bench_file = bench_file
        self.csv_file = csv_file
        self.target_col = target_col
        
        # Check if bench_file exists
        if not os.path.exists(bench_file):
            raise ValueError(f"Bench file '{bench_file}' does not exist")
        
        # Check if csv_file exists
        if not os.path.exists(csv_file):
            raise ValueError(f"CSV file '{csv_file}' does not exist")
        
        # Load CSV data
        self.recipes_df = pd.read_csv(csv_file)
        print(f"CSV columns: {self.recipes_df.columns.tolist()}")
        print(f"Total recipes: {len(self.recipes_df)}")
        
        # Check if target column exists
        if self.target_col not in self.recipes_df.columns:
            # Try to find similar columns
            similar_cols = [col for col in self.recipes_df.columns if self.target_col.lower() in col.lower()]
            if similar_cols:
                print(f"Target column '{target_col}' not found, but similar columns exist: {similar_cols}")
                # Rename the first similar column
                self.recipes_df.rename(columns={similar_cols[0]: self.target_col}, inplace=True)
                print(f"Renamed column '{similar_cols[0]}' to '{self.target_col}'")
            else:
                raise ValueError(f"Target column '{target_col}' not found in CSV file. Available columns: {self.recipes_df.columns.tolist()}")
        
        # Check if 'command' column exists
        if 'command' not in self.recipes_df.columns:
            raise ValueError(f"CSV file must contain a 'command' column. Available columns: {self.recipes_df.columns.tolist()}")
        
        # Generate or use provided vocabulary
        if vocabulary is None:
            self.vocabulary = generate_vocabulary_from_csv(csv_file)
        else:
            self.vocabulary = vocabulary
        
        # Process the single bench file to PyTorch Geometric Data object
        try:
            print(f"Processing bench file: {bench_file}")
            self.graph_data = bench_to_pytorch_geometric(bench_file)
            print("Successfully processed bench file")
        except Exception as e:
            raise ValueError(f"Error processing bench file: {e}")
        
        # Extract recipes and targets
        self.recipes = []
        for cmd in self.recipes_df['command']:
            self.recipes.append(self.parse_recipe_command(cmd))
        
        if not self.recipes:
            raise ValueError("Failed to process any recipes")
        
        self.recipes = torch.stack(self.recipes)
        
        # Ensure we have target values for all samples
        self.targets = torch.tensor(self.recipes_df[target_col].values, dtype=torch.float32).unsqueeze(1)
        
        print(f"Dataset created with {len(self.recipes)} recipes")
    
    def parse_recipe_command(self, command_str):
        """
        Parse a synthesis recipe command string into a numerical representation.
        
        Args:
            command_str: String representation of the synthesis command
            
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
            if cmd in self.vocabulary:
                recipe_vector[i] = self.vocabulary[cmd]
            else:
                print(f"Warning: Command '{cmd}' not in vocabulary")
        
        return recipe_vector
    
    def len(self):
        return len(self.recipes)
    
    def get(self, idx):
        # Return the same graph for all indices, but different recipes and targets
        return self.graph_data, self.recipes[idx], self.targets[idx]

def create_dataloader(dataset, batch_size, shuffle=True):
    """
    Create a DataLoader for the AIGRecipeDataset.
    
    Args:
        dataset: AIGRecipeDataset instance
        batch_size: Batch size for the DataLoader
        shuffle: Whether to shuffle the data
        
    Returns:
        torch_geometric.data.DataLoader: DataLoader for the dataset
    """
    # Verify dataset is not empty
    if len(dataset) == 0:
        raise ValueError("Cannot create DataLoader with empty dataset")
    
    # Custom collate function to handle the same graph for all samples
    def collate_fn(batch):
        # All items in the batch have the same graph
        graph_data = batch[0][0]
        recipes = torch.stack([item[1] for item in batch])
        targets = torch.stack([item[2] for item in batch])
        return graph_data, recipes, targets
    
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
