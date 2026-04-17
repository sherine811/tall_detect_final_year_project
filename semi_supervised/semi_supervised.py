"""
SEMI-RALD: Semi-Supervised Learning Module
Incremenal learning using pseudo-labels to address concept drift (Section 3.10)
"""

import numpy as np
import logging
from typing import List, Dict, Tuple
import os
import json

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class AutoEncoder(nn.Module):
    """
    Autoencoder for learning normal log manifold.
    Architecture: Input -> Hidden -> Latent -> Hidden -> Output
    """
    def __init__(self, input_dim: int = 384, hidden_dim: int = 128, latent_dim: int = 32):
        super(AutoEncoder, self).__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
            nn.ReLU()
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
            # No final activation (embeddings can be negative)
        )
        
    def forward(self, x):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed


class SemiSupervisedLearner:
    """
    Manages incremental training of the Autoencoder using pseudo-labels.
    """
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.logger = logging.getLogger(__name__)
        
        self.enabled = self.config.get("semi_supervised", {}).get("enabled", False)
        self.model_path = os.path.join(self.config.get("paths", {}).get("models", "models"), "autoencoder.pth")
        
        # Model params
        params = self.config.get("semi_supervised", {}).get("autoencoder", {})
        self.input_dim = 384 # Default embedding dim
        self.hidden_dim = params.get("hidden_dim", 128)
        self.latent_dim = params.get("latent_dim", 32)
        self.epochs = params.get("epochs", 50)
        self.lr = params.get("learning_rate", 0.001)
        self.batch_size = 32
        
        self.model = None
        self.optimizer = None
        
        if HAS_TORCH and self.enabled:
            self._init_model()
    
    def _init_model(self):
        """Initialize or load the model"""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoEncoder(self.input_dim, self.hidden_dim, self.latent_dim).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        
        # Load existing weights if available
        if os.path.exists(self.model_path):
            try:
                self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
                self.logger.info(f"Loaded existing Autoencoder model from {self.model_path}")
            except Exception as e:
                self.logger.warning(f"Failed to load model: {e}")
    
    def train(self, embeddings: np.ndarray, log_indices: List[int] = None):
        """
        Train the model on embeddings (Pseudo-Labeled as Normal).
        """
        if not HAS_TORCH or not self.enabled or len(embeddings) == 0:
            return
        
        self.logger.info(f"SEMI-RALD: Training Autoencoder on {len(embeddings)} pseudo-labeled samples...")
        
        # Prepare data
        tensor_x = torch.Tensor(embeddings).to(self.device)
        dataset = TensorDataset(tensor_x)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        
        self.model.train()
        
        initial_loss = 0
        final_loss = 0
        
        for epoch in range(self.epochs):
            total_loss = 0
            for batch in loader:
                x = batch[0]
                
                # Forward
                reconstructed = self.model(x)
                loss = nn.MSELoss()(reconstructed, x)
                
                # Backward
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item()
            
            avg_loss = total_loss / len(loader)
            if epoch == 0:
                initial_loss = avg_loss
            final_loss = avg_loss
            
            # if epoch % 10 == 0:
            #     self.logger.debug(f"Epoch {epoch}: Loss {avg_loss:.4f}")
        
        self.logger.info(f"SEMI-RALD: Training complete. Loss: {initial_loss:.4f} -> {final_loss:.4f}")
        
        # Save model
        self._save_model()
        
    def _save_model(self):
        """Save model weights"""
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        torch.save(self.model.state_dict(), self.model_path)
        self.logger.info(f"Saved Autoencoder model to {self.model_path}")

    def get_reconstruction_errors(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Get reconstruction errors for embeddings.
        High error = Anomaly (Concept Drift or Attack)
        """
        if not HAS_TORCH or not self.enabled or self.model is None or len(embeddings) == 0:
            return np.zeros(len(embeddings))
            
        self.model.eval()
        with torch.no_grad():
            tensor_x = torch.Tensor(embeddings).to(self.device)
            reconstructed = self.model(tensor_x)
            # MSE per sample
            loss = torch.mean((tensor_x - reconstructed) ** 2, dim=1)
            return loss.cpu().numpy()
