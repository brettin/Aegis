"""
Calibration analysis for hypothesis confidence.

Computes calibration curves that map agreement levels to accuracy,
allowing us to assign calibrated confidence to hypothesis clusters.
"""

import numpy as np
from typing import List, Optional, Dict, Any, Tuple
from collections import defaultdict
from dataclasses import dataclass

from scipy import stats
from sklearn.isotonic import IsotonicRegression

from ..config import get_config, AegisConfig


@dataclass
class CalibrationPoint:
    """A point on the calibration curve."""
    agreement_bucket: float  # 0.0, 0.1, 0.2, ..., 1.0
    accuracy: float
    sample_count: int
    accuracy_ci_low: float
    accuracy_ci_high: float


@dataclass
class CalibrationCurve:
    """A complete calibration curve."""
    points: List[CalibrationPoint]
    r_squared: float
    model_family: Optional[str]  # None for aggregate


class CalibrationAnalyzer:
    """
    Analyzes calibration between agreement and accuracy.
    """
    
    def __init__(self, config: Optional[AegisConfig] = None):
        """
        Initialize analyzer.
        
        Args:
            config: Optional config. If None, uses global config.
        """
        self.config = config or get_config()
        self.n_bins = self.config.analysis.calibration_bins
        
        self._isotonic_model = None
    
    def compute_calibration_curve(
        self,
        responses: List[Any],
        by_model_family: bool = False
    ) -> Dict[Optional[str], CalibrationCurve]:
        """
        Compute calibration curve(s) from responses.
        
        Args:
            responses: List of Response objects with is_correct field
            by_model_family: If True, compute separate curves per model family
        
        Returns:
            Dictionary mapping model_family (or None for aggregate) to CalibrationCurve
        """
        # Filter to calibration questions with correctness labels
        valid_responses = [r for r in responses if r.is_correct is not None]
        
        if not valid_responses:
            return {}
        
        # Group responses by question for computing agreement
        by_question: Dict[int, List[Any]] = defaultdict(list)
        for r in valid_responses:
            by_question[r.question_id].append(r)
        
        # Compute agreement for each response
        # Agreement = fraction of responses to same question that selected the same option
        response_agreement = []
        for q_id, q_responses in by_question.items():
            total = len(q_responses)
            
            # Group by selected option (using hypothesis as proxy if no selected_option)
            if hasattr(q_responses[0], 'selected_option') and q_responses[0].selected_option is not None:
                option_counts = defaultdict(int)
                for r in q_responses:
                    option_counts[r.selected_option] += 1
                
                for r in q_responses:
                    agreement = option_counts[r.selected_option] / total
                    response_agreement.append((r, agreement))
            else:
                # Use correctness as proxy - agreement among correct/incorrect groups
                correct_count = sum(1 for r in q_responses if r.is_correct)
                incorrect_count = total - correct_count
                
                for r in q_responses:
                    if r.is_correct:
                        agreement = correct_count / total
                    else:
                        agreement = incorrect_count / total
                    response_agreement.append((r, agreement))
        
        # Compute curves
        results = {}
        
        # Aggregate curve
        results[None] = self._compute_single_curve(response_agreement)
        
        # Per-family curves if requested
        if by_model_family:
            by_family: Dict[str, List[Tuple[Any, float]]] = defaultdict(list)
            for r, agreement in response_agreement:
                by_family[r.model_family].append((r, agreement))
            
            for family, family_data in by_family.items():
                if len(family_data) >= 10:  # Need enough samples
                    results[family] = self._compute_single_curve(family_data)
        
        return results
    
    def _compute_single_curve(
        self,
        response_agreement: List[Tuple[Any, float]]
    ) -> CalibrationCurve:
        """
        Compute a single calibration curve.
        
        Args:
            response_agreement: List of (response, agreement) tuples
        
        Returns:
            CalibrationCurve
        """
        # Bin by agreement
        bin_edges = np.linspace(0, 1, self.n_bins + 1)
        bins = defaultdict(list)
        
        for r, agreement in response_agreement:
            # Find bin
            bin_idx = min(int(agreement * self.n_bins), self.n_bins - 1)
            bins[bin_idx].append(r.is_correct)
        
        # Compute accuracy per bin
        points = []
        agreements = []
        accuracies = []
        
        for bin_idx in range(self.n_bins):
            bucket_center = (bin_edges[bin_idx] + bin_edges[bin_idx + 1]) / 2
            correct_list = bins[bin_idx]
            
            if not correct_list:
                continue
            
            n_correct = sum(correct_list)
            n_total = len(correct_list)
            accuracy = n_correct / n_total
            
            # Wilson score interval for confidence
            ci_low, ci_high = self._wilson_score_interval(n_correct, n_total)
            
            points.append(CalibrationPoint(
                agreement_bucket=round(bucket_center, 2),
                accuracy=accuracy,
                sample_count=n_total,
                accuracy_ci_low=ci_low,
                accuracy_ci_high=ci_high
            ))
            
            agreements.append(bucket_center)
            accuracies.append(accuracy)
        
        # Compute R² (how well does agreement predict accuracy)
        r_squared = 0.0
        if len(agreements) >= 2:
            correlation = np.corrcoef(agreements, accuracies)[0, 1]
            if not np.isnan(correlation):
                r_squared = correlation ** 2
        
        return CalibrationCurve(
            points=points,
            r_squared=r_squared,
            model_family=None
        )
    
    def _wilson_score_interval(
        self,
        successes: int,
        total: int,
        confidence: float = 0.95
    ) -> Tuple[float, float]:
        """
        Compute Wilson score confidence interval for a proportion.
        
        Args:
            successes: Number of successes
            total: Total trials
            confidence: Confidence level
        
        Returns:
            Tuple of (lower, upper) bounds
        """
        if total == 0:
            return (0.0, 1.0)
        
        z = stats.norm.ppf(1 - (1 - confidence) / 2)
        p_hat = successes / total
        
        denominator = 1 + z**2 / total
        center = (p_hat + z**2 / (2 * total)) / denominator
        spread = z * np.sqrt((p_hat * (1 - p_hat) + z**2 / (4 * total)) / total) / denominator
        
        return (max(0, center - spread), min(1, center + spread))
    
    def fit_isotonic_model(
        self,
        calibration_curve: CalibrationCurve
    ) -> IsotonicRegression:
        """
        Fit an isotonic regression model for calibration.
        
        This allows interpolation for agreement values not exactly on bin centers.
        
        Args:
            calibration_curve: Calibration curve to fit
        
        Returns:
            Fitted isotonic regression model
        """
        if not calibration_curve.points:
            # Return a model that predicts 0.5
            model = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
            model.fit([0, 1], [0.5, 0.5])
            return model
        
        agreements = [p.agreement_bucket for p in calibration_curve.points]
        accuracies = [p.accuracy for p in calibration_curve.points]
        
        # Weight by sample count
        weights = [p.sample_count for p in calibration_curve.points]
        
        model = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
        model.fit(agreements, accuracies, sample_weight=weights)
        
        self._isotonic_model = model
        return model
    
    def calibrate_confidence(
        self,
        agreement: float,
        calibration_curve: Optional[CalibrationCurve] = None
    ) -> Tuple[float, float, float]:
        """
        Convert raw agreement to calibrated confidence with interval.
        
        Args:
            agreement: Raw agreement fraction (0-1)
            calibration_curve: Optional curve to use (fits model if needed)
        
        Returns:
            Tuple of (calibrated_confidence, ci_low, ci_high)
        """
        if calibration_curve is not None and self._isotonic_model is None:
            self.fit_isotonic_model(calibration_curve)
        
        if self._isotonic_model is None:
            # No model, return raw agreement
            return (agreement, agreement * 0.8, min(1.0, agreement * 1.2))
        
        calibrated = float(self._isotonic_model.predict([[agreement]])[0])
        
        # Estimate confidence interval (rough heuristic)
        # Use ±10% of calibrated value, constrained to [0, 1]
        margin = 0.1 + (1 - calibrated) * 0.1  # Wider margin for higher uncertainty
        ci_low = max(0, calibrated - margin)
        ci_high = min(1, calibrated + margin)
        
        return (calibrated, ci_low, ci_high)


def compute_scale_effects(
    responses: List[Any],
    scale_points: List[int] = [10, 50, 100, 500, 1000]
) -> List[Dict[str, Any]]:
    """
    Analyze how calibration quality changes with scale.
    
    Args:
        responses: All responses
        scale_points: Sample sizes to analyze
    
    Returns:
        List of dictionaries with scale analysis results
    """
    analyzer = CalibrationAnalyzer()
    results = []
    
    # Filter to calibration responses
    valid_responses = [r for r in responses if r.is_correct is not None]
    
    if not valid_responses:
        return results
    
    np.random.seed(42)  # For reproducibility
    
    for n in scale_points:
        if n > len(valid_responses):
            continue
        
        # Sample n responses
        sample_indices = np.random.choice(len(valid_responses), size=n, replace=False)
        sample = [valid_responses[i] for i in sample_indices]
        
        # Compute calibration
        curves = analyzer.compute_calibration_curve(sample)
        
        if None in curves:
            curve = curves[None]
            results.append({
                "sample_size": n,
                "r_squared": curve.r_squared,
                "n_bins_with_data": len(curve.points),
                "mean_accuracy": np.mean([p.accuracy for p in curve.points]) if curve.points else 0,
            })
    
    return results


def analyze_model_family_biases(
    responses: List[Any]
) -> Dict[str, Dict[str, float]]:
    """
    Analyze biases across model families.
    
    Args:
        responses: All responses
    
    Returns:
        Dictionary mapping model_family to bias metrics
    """
    by_family: Dict[str, List[Any]] = defaultdict(list)
    
    for r in responses:
        if r.is_correct is not None:
            by_family[r.model_family].append(r)
    
    results = {}
    
    for family, family_responses in by_family.items():
        correct = sum(1 for r in family_responses if r.is_correct)
        total = len(family_responses)
        
        # Mean self-reported confidence
        confidences = [r.confidence for r in family_responses if r.confidence is not None]
        mean_confidence = np.mean(confidences) if confidences else 5.0
        
        # Calibration (how well does confidence match accuracy)
        accuracy = correct / total if total > 0 else 0
        overconfidence = (mean_confidence / 10) - accuracy  # Positive = overconfident
        
        results[family] = {
            "accuracy": accuracy,
            "sample_count": total,
            "mean_confidence": mean_confidence,
            "overconfidence": overconfidence,
        }
    
    return results
