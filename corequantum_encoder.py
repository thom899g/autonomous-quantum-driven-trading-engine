"""
Quantum State Encoding Module
Encodes classical market data into quantum states using amplitude encoding
Architecture Choice: Amplitude encoding preserves probability distributions
which is ideal for financial time series data representation
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import structlog
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit.library import ZZFeatureMap
import pennylane as qml

logger = structlog.get_logger()

@dataclass
class QuantumEncodingConfig:
    """Configuration for quantum encoding parameters"""
    method: str = "amplitude"
    normalization: str = "minmax"
    n_qubits: int = 8
    depth: int = 2
    
class QuantumDataEncoder:
    """Encodes classical financial data into quantum states"""
    
    def __init__(self, config: QuantumEncodingConfig):
        self.config = config
        self.n_qubits = config.n_qubits
        self.logger = logger.bind(module="quantum_encoder")
        self._validate_config()
        
    def _validate_config(self):
        """Validate encoding configuration"""
        if self.n_qubits <= 0:
            raise ValueError(f"Invalid number of qubits: {self.n_qubits}")
        if self.config.method not in ["amplitude", "angle", "dense"]:
            raise ValueError(f"Unsupported encoding method: {self.config.method}")
            
    def _normalize_data(self, data: np.ndarray) -> np.ndarray:
        """Normalize data for quantum encoding"""
        try:
            if self.config.normalization == "minmax":
                min_val = np.min(data, axis=0, keepdims=True)
                max_val = np.max(data, axis=0, keepdims=True)
                range_val = max_val - min_val
                range_val[range_val == 0] = 1  # Avoid division by zero
                return (data - min_val) / range_val
            elif self.config.normalization == "zscore":
                mean = np.mean(data, axis=0, keepdims=True)
                std = np.std(data, axis=0, keepdims=True)
                std[std == 0] = 1  # Avoid division by zero
                return (data - mean) / std
            else:
                return data / np.linalg.norm(data, axis=0, keepdims=True)
        except Exception as e:
            self.logger.error("normalization_failed", error=str(e))
            raise
            
    def amplitude_encode(self, data: np.ndarray) -> QuantumCircuit:
        """
        Amplitude encoding: Encode normalized data into quantum state amplitudes
        Returns: QuantumCircuit with encoded state
        """
        try:
            # Normalize and prepare amplitude vector
            normalized = self._normalize_data(data)
            amplitudes = normalized.flatten()
            
            # Ensure amplitudes sum to 1
            norm = np.linalg.norm(amplitudes)
            if norm == 0:
                raise ValueError("Zero norm in amplitude