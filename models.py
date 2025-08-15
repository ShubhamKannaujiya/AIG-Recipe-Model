import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_max_pool, global_mean_pool

class NodeEmbeddingNetwork(nn.Module):
    """
    Node embedding network that processes node features and creates embeddings.
    As shown in part (b) of the architecture diagram.
    """
    def __init__(self, input_dim=4, hidden_dim=64):
        super(NodeEmbeddingNetwork, self).__init__()
        # FC layer for initial node embedding
        self.fc = nn.Linear(input_dim, hidden_dim)
        
        # GCN layers with batch normalization
        self.gcn1 = GCNConv(hidden_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        
        self.gcn2 = GCNConv(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
    
    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        
        # If batch is None (for a single graph), create a dummy batch
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        
        # Initial node embedding through FC layer
        x = self.fc(x)
        
        # First GCN layer with batch normalization and ReLU
        x = self.gcn1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        
        # Second GCN layer with batch normalization
        x = self.gcn2(x, edge_index)
        x = self.bn2(x)
        
        # Learning node embeddings
        # Max pooling and mean pooling as shown in the diagram
        x_max = global_max_pool(x, batch)  # (batch_size, hidden_dim)
        x_mean = global_mean_pool(x, batch)  # (batch_size, hidden_dim)
        
        # Concatenate max and mean pooled features
        x_combined = torch.cat([x_max, x_mean], dim=1)  # (batch_size, 2*hidden_dim = 128)
        
        return x_combined

class SelfAttentionLayer(nn.Module):
    """
    Self-attention layer for processing AIG embeddings with different K values.
    """
    def __init__(self, input_dim, output_dim, k):
        super(SelfAttentionLayer, self).__init__()
        self.k = k
        self.query = nn.Linear(input_dim, output_dim)
        self.key = nn.Linear(input_dim, output_dim)
        self.value = nn.Linear(input_dim, output_dim)
        
        # Scaling factor for dot product attention
        self.scale = torch.sqrt(torch.tensor(output_dim, dtype=torch.float32))
    
    def forward(self, x):
        # Generate query, key, and value
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        
        # Calculate attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale
        
        # Apply softmax to get attention weights
        attention_weights = F.softmax(scores, dim=-1)
        
        # Apply attention weights to values
        output = torch.matmul(attention_weights, v)
        
        return output

class AIGRecipeModel(nn.Module):
    """
    Complete model that processes both AIG graphs and synthesis recipes.
    """
    def __init__(self, node_feature_dim=4, node_hidden_dim=64, recipe_dim=20, recipe_embed_dim=60):
        super(AIGRecipeModel, self).__init__()
        
        # Node embedding network
        self.node_embedding = NodeEmbeddingNetwork(node_feature_dim, node_hidden_dim)
        
        # AIG embedding size after node embedding network (max_pool + mean_pool)
        aig_embed_dim = 2 * node_hidden_dim  # 2*64 = 128
        
        # Self-attention layers with different K values and output dimensions as per diagram
        self.sat_k12 = SelfAttentionLayer(aig_embed_dim, 17, k=12)  # 1x17 output
        self.sat_k15 = SelfAttentionLayer(aig_embed_dim, 16, k=15)  # 1x16 output
        self.sat_k18 = SelfAttentionLayer(aig_embed_dim, 15, k=18)  # 1x15 output
        self.sat_k21 = SelfAttentionLayer(aig_embed_dim, 14, k=21)  # 1x14 output
        
        # Recipe embedding
        self.recipe_fc = nn.Linear(recipe_dim, recipe_embed_dim)  # 1x20 -> 1x60
        
        # Combined embedding size
        combined_dim = 17 + 16 + 15 + 14 + recipe_embed_dim  # 62 (SAT layers) + 60 (recipe) = 122
        
        # Graph-based regression layers (all 1x512 as per diagram)
        self.fc1 = nn.Linear(combined_dim, 512)
        self.fc2 = nn.Linear(512, 512)
        self.fc3 = nn.Linear(512, 512)
        self.fc_out = nn.Linear(512, 1)  # Output for regression (delay or area)
    
    def forward(self, graph_data, recipe):
        # Process AIG through node embedding network
        aig_embed = self.node_embedding(graph_data)  # (batch_size, 128)
        
        # Process through self-attention layers with different K values
        sat_k12 = self.sat_k12(aig_embed)  # (batch_size, 17)
        sat_k15 = self.sat_k15(aig_embed)  # (batch_size, 16)
        sat_k18 = self.sat_k18(aig_embed)  # (batch_size, 15)
        sat_k21 = self.sat_k21(aig_embed)  # (batch_size, 14)
        
        # Concatenate outputs from different K values
        sat_combined = torch.cat([sat_k12, sat_k15, sat_k18, sat_k21], dim=1)  # (batch_size, 62)
        
        # Process recipe through FC layer
        recipe_embed = F.relu(self.recipe_fc(recipe))  # (batch_size, 60)
        
        # Combine AIG and recipe embeddings
        combined = torch.cat([sat_combined, recipe_embed], dim=1)  # (batch_size, 122)
        
        # Graph-based regression
        x = F.relu(self.fc1(combined))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        output = self.fc_out(x)
        
        return output
