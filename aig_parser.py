import os
import networkx as nx
import torch
from torch_geometric.data import Data

def parse_bench_file(bench_file_path):
    """
    Parse a .bench file and convert it to a graph representation.
    
    Args:
        bench_file_path: Path to the .bench file
        
    Returns:
        networkx.DiGraph: Graph representation of the AIG
    """
    G = nx.DiGraph()
    node_types = {}  # Store node types (input, gate, output)
    inverters = {}   # Store inverter information
    
    with open(bench_file_path, 'r') as f:
        lines = f.readlines()
    
    # First pass: identify all nodes
    for line in lines:
        line = line.strip()
        if line.startswith('#') or not line:  # Skip comments and empty lines
            continue
            
        if '=' in line:
            # This is a gate definition
            output, expression = line.split('=')
            output = output.strip()
            expression = expression.strip()
            
            # Add the output node
            if output not in G:
                G.add_node(output)
                
            # Determine gate type (AND, OR, NOT, etc.)
            if 'AND' in expression:
                node_types[output] = [1, 0, 0]  # One-hot encoding for AND
            elif 'OR' in expression:
                node_types[output] = [0, 1, 0]  # One-hot encoding for OR
            else:
                node_types[output] = [0, 0, 1]  # One-hot encoding for other gates
                
            # Extract inputs to this gate
            inputs = expression.split('(')[1].split(')')[0].split(',')
            inputs = [inp.strip() for inp in inputs]
            
            for inp in inputs:
                # Check for inverters
                if inp.startswith('!'):
                    actual_inp = inp[1:]
                    inverters[(actual_inp, output)] = 1
                    inp = actual_inp
                else:
                    inverters[(inp, output)] = 0
                
                # Add the input node if it doesn't exist
                if inp not in G:
                    G.add_node(inp)
                    node_types[inp] = [0, 0, 1]  # Default type for inputs
                
                # Add edge from input to output
                G.add_edge(inp, output)
        
        elif line.startswith('INPUT'):
            node = line.split('(')[1].split(')')[0].strip()
            if node not in G:
                G.add_node(node)
            node_types[node] = [0, 0, 1]  # Input nodes
            
        elif line.startswith('OUTPUT'):
            node = line.split('(')[1].split(')')[0].strip()
            # The output node might already be in the graph
            if node not in G:
                G.add_node(node)
                node_types[node] = [0, 0, 1]  # Output nodes are treated as special nodes
    
    # Set node features
    for node in G.nodes():
        # Default node type if not specified
        if node not in node_types:
            node_types[node] = [0, 0, 1]
        
        # Set node features
        G.nodes[node]['type'] = node_types[node]
        
        # Count incoming inverters
        incoming_inverters = sum(inverters.get((pred, node), 0) for pred in G.predecessors(node))
        G.nodes[node]['inverters'] = incoming_inverters
        
        # Combine features: 1) Node type (1x3), 2) # inverters
        G.nodes[node]['features'] = node_types[node] + [incoming_inverters]
    
    return G

def bench_to_pytorch_geometric(bench_file_path):
    """
    Convert a .bench file to a PyTorch Geometric Data object.
    
    Args:
        bench_file_path: Path to the .bench file
        
    Returns:
        torch_geometric.data.Data: PyTorch Geometric representation of the AIG
    """
    G = parse_bench_file(bench_file_path)
    
    # Create node mapping
    node_mapping = {node: i for i, node in enumerate(G.nodes())}
    
    # Extract edges
    edge_index = []
    for src, dst in G.edges():
        edge_index.append([node_mapping[src], node_mapping[dst]])
    
    if not edge_index:  # Handle empty graphs
        edge_index = torch.zeros((2, 0), dtype=torch.long)
    else:
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    
    # Extract node features
    node_features = []
    for node in G.nodes():
        # Node type (1x3) and inverter information
        node_type = G.nodes[node]['type']
        inverters = G.nodes[node]['inverters']
        features = node_type + [inverters]
        node_features.append(features)
    
    node_features = torch.tensor(node_features, dtype=torch.float)
    
    # Create PyTorch Geometric Data object
    data = Data(x=node_features, edge_index=edge_index)
    
    return data
