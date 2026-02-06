"""
Hypothesis clustering using HDBSCAN.

Clusters similar hypotheses to identify consensus and minority views.
"""

import numpy as np
from typing import List, Optional, Dict, Any, Tuple
from collections import Counter

import hdbscan
from sklearn.preprocessing import StandardScaler

from ..config import get_config, AegisConfig


class HypothesisClusterer:
    """
    Clusters hypothesis embeddings using HDBSCAN.
    """
    
    def __init__(self, config: Optional[AegisConfig] = None):
        """
        Initialize clusterer.
        
        Args:
            config: Optional config. If None, uses global config.
        """
        self.config = config or get_config()
        self.min_cluster_size = self.config.analysis.min_cluster_size
        
        self._clusterer = None
        self._labels = None
        self._probabilities = None
    
    def fit(
        self,
        embeddings: np.ndarray,
        min_cluster_size: Optional[int] = None,
        min_samples: Optional[int] = None,
    ) -> np.ndarray:
        """
        Fit clustering on embeddings.
        
        Args:
            embeddings: Array of shape (n_samples, embedding_dim)
            min_cluster_size: Override minimum cluster size
            min_samples: Minimum samples for core points
        
        Returns:
            Cluster labels (-1 indicates noise/outlier)
        """
        if len(embeddings) == 0:
            self._labels = np.array([])
            return self._labels
        
        if min_cluster_size is None:
            min_cluster_size = self.min_cluster_size
        
        # Adjust min_cluster_size if we have few samples
        if len(embeddings) < min_cluster_size * 2:
            min_cluster_size = max(2, len(embeddings) // 4)
        
        if min_samples is None:
            min_samples = max(1, min_cluster_size // 2)
        
        # Normalize embeddings
        scaler = StandardScaler()
        normalized = scaler.fit_transform(embeddings)
        
        # Run HDBSCAN
        self._clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric='euclidean',
            cluster_selection_method='eom',
            prediction_data=True
        )
        
        self._labels = self._clusterer.fit_predict(normalized)
        self._probabilities = self._clusterer.probabilities_
        
        return self._labels
    
    @property
    def labels(self) -> Optional[np.ndarray]:
        """Get cluster labels from last fit."""
        return self._labels
    
    @property
    def n_clusters(self) -> int:
        """Get number of clusters (excluding noise)."""
        if self._labels is None:
            return 0
        return len(set(self._labels)) - (1 if -1 in self._labels else 0)
    
    def get_cluster_sizes(self) -> Dict[int, int]:
        """
        Get size of each cluster.
        
        Returns:
            Dictionary mapping cluster label to size
        """
        if self._labels is None:
            return {}
        
        return dict(Counter(self._labels))
    
    def get_cluster_members(self, cluster_label: int) -> List[int]:
        """
        Get indices of members in a cluster.
        
        Args:
            cluster_label: Cluster label
        
        Returns:
            List of indices
        """
        if self._labels is None:
            return []
        
        return [i for i, label in enumerate(self._labels) if label == cluster_label]
    
    def compute_centroid(
        self,
        embeddings: np.ndarray,
        cluster_label: int
    ) -> Optional[np.ndarray]:
        """
        Compute centroid of a cluster.
        
        Args:
            embeddings: All embeddings
            cluster_label: Cluster to compute centroid for
        
        Returns:
            Centroid embedding or None
        """
        member_indices = self.get_cluster_members(cluster_label)
        
        if not member_indices:
            return None
        
        cluster_embeddings = embeddings[member_indices]
        return np.mean(cluster_embeddings, axis=0)
    
    def find_representative(
        self,
        embeddings: np.ndarray,
        cluster_label: int
    ) -> Optional[int]:
        """
        Find the most representative member of a cluster (closest to centroid).
        
        Args:
            embeddings: All embeddings
            cluster_label: Cluster label
        
        Returns:
            Index of representative member or None
        """
        member_indices = self.get_cluster_members(cluster_label)
        
        if not member_indices:
            return None
        
        centroid = self.compute_centroid(embeddings, cluster_label)
        
        if centroid is None:
            return member_indices[0]
        
        # Find member closest to centroid
        cluster_embeddings = embeddings[member_indices]
        distances = np.linalg.norm(cluster_embeddings - centroid, axis=1)
        closest_idx = np.argmin(distances)
        
        return member_indices[closest_idx]
    
    def get_cluster_statistics(
        self,
        embeddings: np.ndarray,
        responses: List[Any]
    ) -> List[Dict[str, Any]]:
        """
        Compute statistics for all clusters.
        
        Args:
            embeddings: All embeddings
            responses: List of Response objects
        
        Returns:
            List of cluster statistics dictionaries
        """
        if self._labels is None:
            return []
        
        total_count = len(responses)
        cluster_stats = []
        
        # Get unique cluster labels (excluding noise)
        unique_labels = sorted(set(self._labels))
        
        for label in unique_labels:
            member_indices = self.get_cluster_members(label)
            member_count = len(member_indices)
            
            # Count model families in cluster
            model_family_counts = Counter(
                responses[i].model_family for i in member_indices
                if i < len(responses)
            )
            
            # Find representative
            representative_idx = self.find_representative(embeddings, label)
            representative_hypothesis = None
            if representative_idx is not None and representative_idx < len(responses):
                representative_hypothesis = responses[representative_idx].hypothesis
            
            # Compute centroid
            centroid = self.compute_centroid(embeddings, label)
            
            cluster_stats.append({
                "cluster_label": label,
                "member_count": member_count,
                "agreement_pct": member_count / total_count * 100 if total_count > 0 else 0,
                "model_family_counts": dict(model_family_counts),
                "representative_idx": representative_idx,
                "representative_hypothesis": representative_hypothesis,
                "centroid": centroid.tolist() if centroid is not None else None,
                "is_noise": label == -1,
            })
        
        # Sort by member count (largest first), but put noise last
        cluster_stats.sort(key=lambda x: (x["is_noise"], -x["member_count"]))
        
        return cluster_stats


def cluster_responses_by_question(
    responses: List[Any],
    embeddings: np.ndarray,
    config: Optional[AegisConfig] = None
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """
    Cluster responses and return labels and statistics.
    
    Args:
        responses: List of Response objects
        embeddings: Embeddings for responses
        config: Optional config
    
    Returns:
        Tuple of (labels, cluster_statistics)
    """
    clusterer = HypothesisClusterer(config)
    labels = clusterer.fit(embeddings)
    stats = clusterer.get_cluster_statistics(embeddings, responses)
    
    return labels, stats
