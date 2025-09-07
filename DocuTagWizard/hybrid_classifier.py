"""
Hybrid Classification System
Combines rule-based and machine learning approaches for improved accuracy.
"""

import logging
from typing import Dict, List, Tuple, Optional, Any
import numpy as np

from taxonomy_processor import TaxonomyProcessor
from ml_text_processor import MLTextProcessor

class HybridClassifier:
    """
    Hybrid classifier that combines rule-based and ML predictions for enhanced accuracy.
    """
    
    def __init__(self, taxonomy_file_path: str, enable_ml: bool = True):
        self.taxonomy_processor = TaxonomyProcessor(taxonomy_file_path)
        self.ml_processor = MLTextProcessor() if enable_ml else None
        self.enable_ml = enable_ml
        self.logger = logging.getLogger(__name__)
        
        # Combination weights for rule-based vs ML predictions
        self.combination_weights = {
            'rule_weight': 0.6,  # Weight for rule-based predictions
            'ml_weight': 0.4     # Weight for ML predictions
        }
        
        # Try to load pre-trained ML models
        if self.enable_ml and self.ml_processor:
            models_loaded = self.ml_processor.load_models()
            if models_loaded:
                self.logger.info("Pre-trained ML models loaded successfully")
            else:
                self.logger.info("No pre-trained ML models found - using rule-based only")
    
    def classify_document(self, text: str) -> Dict[str, Any]:
        """
        Classify document using hybrid approach (rules + ML).
        
        Args:
            text: Document text to classify
            
        Returns:
            Dictionary with combined classification results
        """
        # Get rule-based classification
        rule_classification = self.taxonomy_processor.classify_document(text)
        
        # Initialize result with rule-based classification
        hybrid_classification = {}
        
        for facet, rule_result in rule_classification.items():
            hybrid_result = {
                'value': rule_result['value'],
                'combined_score': rule_result['score'] * self.combination_weights['rule_weight'],
                'rule_score': rule_result['score'],
                'ml_score': 0.0,
                'method': 'rule-based',
                'confidence': 'medium',
                'matches': rule_result.get('matches', []),
                'all_candidates': rule_result.get('all_candidates', {})
            }
            
            # Add ML prediction if available
            if self.enable_ml and self.ml_processor and len(self.ml_processor.models) > 0:
                ml_predictions = self.ml_processor.predict_document(text)
                
                if facet in ml_predictions and 'predicted_class' in ml_predictions[facet]:
                    ml_result = ml_predictions[facet]
                    ml_class = ml_result['predicted_class']
                    ml_confidence = ml_result['confidence']
                    
                    # Combine rule-based and ML scores
                    if ml_class != 'Unclassified':
                        # If ML and rules agree, boost confidence
                        if ml_class == rule_result['value']:
                            hybrid_result['combined_score'] = (
                                rule_result['score'] * self.combination_weights['rule_weight'] + 
                                ml_confidence * self.combination_weights['ml_weight']
                            ) * 1.2  # Boost for agreement
                            hybrid_result['method'] = 'hybrid-agreement'
                            hybrid_result['confidence'] = 'high'
                        else:
                            # If they disagree, choose the higher confidence prediction
                            rule_confidence = min(rule_result['score'], 1.0)
                            
                            if ml_confidence > rule_confidence:
                                hybrid_result['value'] = ml_class
                                hybrid_result['combined_score'] = ml_confidence * self.combination_weights['ml_weight']
                                hybrid_result['method'] = 'ml-preferred'
                                hybrid_result['confidence'] = 'medium'
                            else:
                                hybrid_result['combined_score'] = rule_result['score'] * self.combination_weights['rule_weight']
                                hybrid_result['method'] = 'rule-preferred'
                                hybrid_result['confidence'] = 'medium'
                    
                    hybrid_result['ml_score'] = ml_confidence
                    hybrid_result['ml_class'] = ml_class
                    hybrid_result['ml_probabilities'] = ml_result.get('all_probabilities', {})
            
            # Determine final confidence level
            if hybrid_result['combined_score'] > 0.8:
                hybrid_result['confidence'] = 'high'
            elif hybrid_result['combined_score'] > 0.4:
                hybrid_result['confidence'] = 'medium'
            else:
                hybrid_result['confidence'] = 'low'
            
            hybrid_classification[facet] = hybrid_result
        
        return hybrid_classification
    
    def get_classification_tags(self, text: str, min_score: float = 0.5) -> List[str]:
        """
        Get classification tags using hybrid approach with minimum score threshold.
        
        Args:
            text: Document text to classify
            min_score: Minimum combined score threshold for tag assignment
            
        Returns:
            List of tags (facet:value pairs) that meet the minimum score
        """
        classification = self.classify_document(text)
        tags = []
        
        for facet, result in classification.items():
            if result['combined_score'] >= min_score and result['value'] != 'Unclassified':
                # Add confidence indicator to tag
                confidence_indicator = {
                    'high': '+++',
                    'medium': '++',
                    'low': '+'
                }.get(result['confidence'], '+')
                
                tags.append(f"{facet}:{result['value']} [{confidence_indicator}]")
        
        return tags
    
    def train_ml_models(self, training_documents: List[Dict[str, str]], 
                       model_type: str = 'random_forest') -> Dict[str, Any]:
        """
        Train ML models using rule-based classifications as labels.
        
        Args:
            training_documents: List of documents with 'text' and 'file_path' keys
            model_type: Type of ML model to train
            
        Returns:
            Training results and metrics
        """
        if not self.enable_ml or not self.ml_processor:
            return {'error': 'ML processing is not enabled'}
        
        self.logger.info(f"Training ML models using {len(training_documents)} documents")
        
        # Extract texts and generate rule-based labels
        texts = []
        labels_dict = {facet: [] for facet in self.taxonomy_processor.get_available_facets()}
        
        for doc in training_documents:
            text = doc['text']
            texts.append(text)
            
            # Get rule-based classification to use as training labels
            rule_classification = self.taxonomy_processor.classify_document(text)
            
            for facet, result in rule_classification.items():
                labels_dict[facet].append(result['value'])
        
        # Train ML models
        training_results = self.ml_processor.train_facet_models(
            texts, labels_dict, model_type
        )
        
        # Save trained models
        self.ml_processor.save_models()
        
        return training_results
    
    def get_prediction_explanation(self, text: str, facet: str) -> Dict[str, Any]:
        """
        Get detailed explanation of how prediction was made for a specific facet.
        
        Args:
            text: Document text
            facet: Specific facet to explain
            
        Returns:
            Detailed explanation of prediction process
        """
        classification = self.classify_document(text)
        
        if facet not in classification:
            return {'error': f'Facet {facet} not found in classification results'}
        
        result = classification[facet]
        explanation = {
            'facet': facet,
            'final_prediction': result['value'],
            'combined_score': result['combined_score'],
            'confidence': result['confidence'],
            'method_used': result['method'],
            'rule_based': {
                'prediction': result['value'],
                'score': result['rule_score'],
                'matches': result.get('matches', [])
            }
        }
        
        # Add ML explanation if available
        if 'ml_score' in result and result['ml_score'] > 0:
            explanation['machine_learning'] = {
                'prediction': result.get('ml_class', 'N/A'),
                'confidence': result['ml_score'],
                'all_probabilities': result.get('ml_probabilities', {})
            }
            
            # Add feature importance if available
            if self.ml_processor:
                feature_importance = self.ml_processor.get_feature_importance(facet, top_n=10)
                if feature_importance:
                    explanation['feature_importance'] = feature_importance
        
        return explanation
    
    def update_combination_weights(self, rule_weight: float, ml_weight: float):
        """
        Update the weights used to combine rule-based and ML predictions.
        
        Args:
            rule_weight: Weight for rule-based predictions (0.0 to 1.0)
            ml_weight: Weight for ML predictions (0.0 to 1.0)
        """
        # Normalize weights to sum to 1
        total_weight = rule_weight + ml_weight
        if total_weight > 0:
            self.combination_weights['rule_weight'] = rule_weight / total_weight
            self.combination_weights['ml_weight'] = ml_weight / total_weight
            self.logger.info(f"Updated weights - Rules: {self.combination_weights['rule_weight']:.2f}, ML: {self.combination_weights['ml_weight']:.2f}")
    
    def get_system_info(self) -> Dict[str, Any]:
        """Get information about the hybrid classification system."""
        info = {
            'available_facets': self.taxonomy_processor.get_available_facets(),
            'facet_rules_count': self.taxonomy_processor.get_facet_rules_count(),
            'ml_enabled': self.enable_ml,
            'combination_weights': self.combination_weights
        }
        
        if self.enable_ml and self.ml_processor:
            info['ml_models_loaded'] = len(self.ml_processor.models)
            info['ml_facets'] = list(self.ml_processor.models.keys())
        
        return info