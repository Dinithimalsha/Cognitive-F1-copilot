"""
LSTM-based tire degradation prediction model.

Implements a deep learning approach to forecast tire performance degradation
based on historical telemetry patterns. Complements the physics-based model
with data-driven pattern recognition.

Architecture based on Mercedes F1 team's approach and LSTM best practices.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import pickle
from pathlib import Path


@dataclass
class LSTMConfig:
    """Configuration for LSTM model architecture and training."""
    # Model architecture
    input_dim: int = 5  # [tire_energy, temp, lap, compound_idx, stint_lap]

    hidden_dim: int = 128  # Based on research: 128-256 optimal
    num_layers: int = 2  # Stacked LSTM for deeper representation
    dropout: float = 0.3  # 0.2-0.5 recommended for regularization
    
    # Training hyperparameters
    learning_rate: float = 0.001  # Standard Adam LR
    batch_size: int = 32  # Multiples of 8/32 for efficiency
    epochs: int = 100
    early_stopping_patience: int = 15
    
    # Data parameters
    sequence_length: int = 10  # Lookback window (laps)
    target_horizon: int = 1  # Predict next lap
    
    # Device
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'


class LSTMTireDegradationModel(nn.Module):
    """
    LSTM model for tire performance prediction.
    
    Architecture:
        Input → LSTM(hidden_dim, num_layers, dropout) → FC(64) → ReLU → FC(1) → Sigmoid → Output
    
    Input: Sequence of telemetry features [batch, seq_len, input_dim]
    Output: Predicted tire performance [batch, 1] in range [0, 1]
    """
    
    def __init__(self, config: LSTMConfig):
        """
        Initialize LSTM model.
        
        Args:
            config: Model configuration
        """
        super().__init__()
        self.config = config
        
        # LSTM layers
        # Note: For stacked LSTMs, intermediate layers need return_sequences=True (implicit in PyTorch)
        self.lstm = nn.LSTM(
            input_size=config.input_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            dropout=config.dropout if config.num_layers > 1 else 0.0,  # Dropout between LSTM layers
            batch_first=True  # Input shape: [batch, seq, features]
        )
        
        # Fully connected output layers
        self.fc1 = nn.Linear(config.hidden_dim, 64)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(config.dropout)
        self.fc_out = nn.Linear(64, 1)
        self.sigmoid = nn.Sigmoid()  # Normalize output to [0, 1]
        
        # Move to device
        self.to(config.device)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor [batch, seq_len, input_dim]
        
        Returns:
            Predicted performance [batch, 1]
        """
        # LSTM forward pass
        # lstm_out shape: [batch, seq_len, hidden_dim]
        # We only need the last timestep output
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Take the last timestep output
        last_output = lstm_out[:, -1, :]  # [batch, hidden_dim]
        
        # Fully connected layers
        out = self.fc1(last_output)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc_out(out)
        out = self.sigmoid(out)
        
        return out
    
    def predict(self, x: np.ndarray) -> np.ndarray:
        """
        Make predictions on numpy arrays.
        
        Args:
            x: Input features [batch, seq_len, input_dim] or [seq_len, input_dim]
        
        Returns:
            Predictions [batch,] or scalar (float)
        """
        self.eval()
        with torch.no_grad():
            # Handle single sequence input
            was_single = False
            if x.ndim == 2:
                x = x[np.newaxis, ...]  # Add batch dimension
                was_single = True
            
            x_tensor = torch.tensor(x, dtype=torch.float32, device=self.config.device)
            predictions = self.forward(x_tensor)
            result = predictions.cpu().numpy().squeeze()
            
            # Return scalar for single input
            if was_single:
                return float(result)
            return result


class LSTMTrainer:
    """Trainer for LSTM tire degradation model with best practices."""
    
    def __init__(self, model: LSTMTireDegradationModel, config: LSTMConfig):
        """
        Initialize trainer.
        
        Args:
            model: LSTM model to train
            config: Training configuration
        """
        self.model = model
        self.config = config
        
        # Loss and optimizer (industry standard for regression)
        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.learning_rate
        )
        
        # Learning rate scheduler (decay on plateau)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True
        )
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_rmse': [],
            'val_rmse': []
        }
        
        self.best_val_loss = float('inf')
        self.patience_counter = 0
    
    def train_epoch(
        self,
        train_loader: torch.utils.data.DataLoader
    ) -> Tuple[float, float]:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
        
        Returns:
            Tuple of (average_loss, average_rmse)
        """
        self.model.train()
        total_loss = 0.0
        total_samples = 0
        
        for batch_x, batch_y in train_loader:
            # Move to device
            batch_x = batch_x.to(self.config.device)
            batch_y = batch_y.to(self.config.device)
            
            # Forward pass
            predictions = self.model(batch_x)
            loss = self.criterion(predictions, batch_y)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping (prevent exploding gradients)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Track metrics
            total_loss += loss.item() * len(batch_x)
            total_samples += len(batch_x)
        
        avg_loss = total_loss / total_samples
        avg_rmse = np.sqrt(avg_loss)
        
        return avg_loss, avg_rmse
    
    def validate(
        self,
        val_loader: torch.utils.data.DataLoader
    ) -> Tuple[float, float]:
        """
        Validate model performance.
        
        Args:
            val_loader: Validation data loader
        
        Returns:
            Tuple of (average_loss, average_rmse)
        """
        self.model.eval()
        total_loss = 0.0
        total_samples = 0
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                # Move to device
                batch_x = batch_x.to(self.config.device)
                batch_y = batch_y.to(self.config.device)
                
                # Forward pass
                predictions = self.model(batch_x)
                loss = self.criterion(predictions, batch_y)
                
                # Track metrics
                total_loss += loss.item() * len(batch_x)
                total_samples += len(batch_x)
        
        avg_loss = total_loss / total_samples
        avg_rmse = np.sqrt(avg_loss)
        
        return avg_loss, avg_rmse
    
    def train(
        self,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        verbose: bool = True
    ) -> Dict[str, List[float]]:
        """
        Full training loop with early stopping.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            verbose: Print progress
        
        Returns:
            Training history
        """
        for epoch in range(self.config.epochs):
            # Train
            train_loss, train_rmse = self.train_epoch(train_loader)
            
            # Validate
            val_loss, val_rmse = self.validate(val_loader)
            
            # Update scheduler
            self.scheduler.step(val_loss)
            
            # Record history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_rmse'].append(train_rmse)
            self.history['val_rmse'].append(val_rmse)
            
            if verbose:
                print(f"Epoch {epoch+1}/{self.config.epochs} - "
                      f"Train Loss: {train_loss:.4f}, Train RMSE: {train_rmse:.4f}, "
                      f"Val Loss: {val_loss:.4f}, Val RMSE: {val_rmse:.4f}")
            
            # Early stopping check
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                # Save best model
                self.save_checkpoint('best_model.pth')
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.config.early_stopping_patience:
                    if verbose:
                        print(f"Early stopping triggered at epoch {epoch+1}")
                    break
        
        return self.history
    
    def save_checkpoint(self, filepath: str):
        """Save model checkpoint."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'history': self.history,
            'best_val_loss': self.best_val_loss
        }, filepath)
    
    def load_checkpoint(self, filepath: str):
        """Load model checkpoint."""
        checkpoint = torch.load(filepath, map_location=self.config.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.history = checkpoint.get('history', self.history)
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
