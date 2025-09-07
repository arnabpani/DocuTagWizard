"""
Machine Learning Model Training Module
Handles training ML models from existing documents and taxonomy rules.
"""

import os
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
import pandas as pd
from datetime import datetime

from document_reader import DocumentReader
from hybrid_classifier import HybridClassifier

class MLModelTrainer:
    """Handles training of ML models for document classification."""
    
    def __init__(self, taxonomy_file_path: str):
        self.taxonomy_file_path = taxonomy_file_path
        self.document_reader = DocumentReader()
        self.hybrid_classifier = HybridClassifier(taxonomy_file_path, enable_ml=True)
        self.logger = logging.getLogger(__name__)
        
        # Set up logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
    
    def train_from_directory(self, training_dir: str, model_type: str = 'random_forest',
                           min_documents: int = 10, validation_split: float = 0.2) -> Dict[str, Any]:
        """
        Train ML models using documents from a directory.
        
        Args:
            training_dir: Directory containing training documents
            model_type: Type of ML model to train ('random_forest', 'naive_bayes', 'svm')
            min_documents: Minimum number of documents required for training
            validation_split: Proportion of data to use for validation
            
        Returns:
            Training results and performance metrics
        """
        self.logger.info(f"Starting ML model training from directory: {training_dir}")
        
        # Load documents
        documents = self.document_reader.get_documents_from_directory(training_dir)
        
        if len(documents) < min_documents:
            return {
                'error': f'Insufficient training data. Found {len(documents)} documents, need at least {min_documents}'
            }
        
        self.logger.info(f"Found {len(documents)} documents for training")
        
        # Train models
        training_results = self.hybrid_classifier.train_ml_models(documents, model_type)
        
        # Generate training report
        report = self._generate_training_report(training_results, documents, model_type)
        
        return report
    
    def train_from_labeled_data(self, labeled_data_file: str, model_type: str = 'random_forest') -> Dict[str, Any]:
        """
        Train ML models from a pre-labeled dataset (CSV/Excel file).
        
        Expected format:
        - 'text' column: Document text
        - Additional columns for each facet with labels
        
        Args:
            labeled_data_file: Path to labeled data file
            model_type: Type of ML model to train
            
        Returns:
            Training results and performance metrics
        """
        if not os.path.exists(labeled_data_file):
            return {'error': f'Labeled data file not found: {labeled_data_file}'}
        
        try:
            # Load labeled data
            if labeled_data_file.endswith('.csv'):
                df = pd.read_csv(labeled_data_file)
            else:
                df = pd.read_excel(labeled_data_file)
            
            if 'text' not in df.columns:
                return {'error': 'Labeled data file must contain a "text" column'}
            
            # Extract documents and labels
            documents = [{'text': row['text'], 'file_path': f'row_{i}'} for i, row in df.iterrows()]
            
            # Prepare labels dictionary
            available_facets = self.hybrid_classifier.taxonomy_processor.get_available_facets()
            labels_dict = {}
            
            for facet in available_facets:
                if facet in df.columns:
                    labels_dict[facet] = df[facet].tolist()
                else:
                    # Use rule-based classification for missing labels
                    labels_dict[facet] = []
                    for text in df['text']:
                        rule_result = self.hybrid_classifier.taxonomy_processor.classify_document(text)
                        labels_dict[facet].append(rule_result[facet]['value'])
            
            # Train models directly with labeled data
            texts = df['text'].tolist()
            training_results = self.hybrid_classifier.ml_processor.train_facet_models(
                texts, labels_dict, model_type
            )
            
            # Save models
            self.hybrid_classifier.ml_processor.save_models()
            
            # Generate report
            report = self._generate_training_report(training_results, documents, model_type)
            
            return report
            
        except Exception as e:
            self.logger.error(f"Error training from labeled data: {str(e)}")
            return {'error': str(e)}
    
    def evaluate_models(self, test_directory: str) -> Dict[str, Any]:
        """
        Evaluate trained models on a test dataset.
        
        Args:
            test_directory: Directory containing test documents
            
        Returns:
            Evaluation results comparing rule-based, ML, and hybrid approaches
        """
        if not os.path.exists(test_directory):
            return {'error': f'Test directory not found: {test_directory}'}
        
        # Load test documents
        test_documents = self.document_reader.get_documents_from_directory(test_directory)
        
        if len(test_documents) == 0:
            return {'error': 'No test documents found'}
        
        self.logger.info(f"Evaluating models on {len(test_documents)} test documents")
        
        evaluation_results = {
            'test_documents_count': len(test_documents),
            'facet_evaluations': {},
            'overall_metrics': {
                'rule_based_avg_score': 0.0,
                'ml_avg_confidence': 0.0,
                'hybrid_avg_score': 0.0,
                'agreement_rate': 0.0
            }
        }
        
        rule_scores = []
        ml_confidences = []
        hybrid_scores = []
        agreements = []
        
        for doc in test_documents:
            text = doc['text']
            
            # Get classifications from all approaches
            rule_classification = self.hybrid_classifier.taxonomy_processor.classify_document(text)
            hybrid_classification = self.hybrid_classifier.classify_document(text)
            
            # Compare approaches
            for facet in rule_classification.keys():
                if facet not in evaluation_results['facet_evaluations']:
                    evaluation_results['facet_evaluations'][facet] = {
                        'rule_predictions': [],
                        'ml_predictions': [],
                        'hybrid_predictions': [],
                        'agreement_count': 0
                    }
                
                rule_pred = rule_classification[facet]['value']
                hybrid_pred = hybrid_classification[facet]['value']
                
                evaluation_results['facet_evaluations'][facet]['rule_predictions'].append(rule_pred)
                evaluation_results['facet_evaluations'][facet]['hybrid_predictions'].append(hybrid_pred)
                
                # Check for ML predictions
                if 'ml_class' in hybrid_classification[facet]:
                    ml_pred = hybrid_classification[facet]['ml_class']
                    evaluation_results['facet_evaluations'][facet]['ml_predictions'].append(ml_pred)
                    
                    # Count agreements
                    if rule_pred == ml_pred:
                        evaluation_results['facet_evaluations'][facet]['agreement_count'] += 1
                        agreements.append(1)
                    else:
                        agreements.append(0)
                
                # Collect scores
                rule_scores.append(rule_classification[facet]['score'])
                hybrid_scores.append(hybrid_classification[facet]['combined_score'])
                
                if 'ml_score' in hybrid_classification[facet]:
                    ml_confidences.append(hybrid_classification[facet]['ml_score'])
        
        # Calculate overall metrics
        if rule_scores:
            evaluation_results['overall_metrics']['rule_based_avg_score'] = sum(rule_scores) / len(rule_scores)
        if ml_confidences:
            evaluation_results['overall_metrics']['ml_avg_confidence'] = sum(ml_confidences) / len(ml_confidences)
        if hybrid_scores:
            evaluation_results['overall_metrics']['hybrid_avg_score'] = sum(hybrid_scores) / len(hybrid_scores)
        if agreements:
            evaluation_results['overall_metrics']['agreement_rate'] = sum(agreements) / len(agreements)
        
        return evaluation_results
    
    def _generate_training_report(self, training_results: Dict[str, Any], 
                                documents: List[Dict], model_type: str) -> Dict[str, Any]:
        """Generate a comprehensive training report."""
        report = {
            'training_summary': {
                'timestamp': datetime.now().isoformat(),
                'model_type': model_type,
                'total_documents': len(documents),
                'facets_trained': len(training_results),
                'taxonomy_file': self.taxonomy_file_path
            },
            'facet_results': training_results,
            'recommendations': []
        }
        
        # Generate recommendations based on results
        for facet, results in training_results.items():
            accuracy = results.get('accuracy', 0)
            cv_mean = results.get('cv_mean', 0)
            n_samples = results.get('n_samples', 0)
            
            if accuracy < 0.6:
                report['recommendations'].append(
                    f"Low accuracy for {facet} ({accuracy:.2f}). Consider adding more training data or reviewing rules."
                )
            
            if cv_mean < 0.5:
                report['recommendations'].append(
                    f"Low cross-validation score for {facet} ({cv_mean:.2f}). Model may be overfitting."
                )
            
            if n_samples < 20:
                report['recommendations'].append(
                    f"Limited training data for {facet} ({n_samples} samples). Results may be unreliable."
                )
        
        return report
    
    def create_training_dataset(self, source_directory: str, output_file: str,
                              sample_size: Optional[int] = None) -> str:
        """
        Create a labeled training dataset from documents using rule-based classification.
        
        Args:
            source_directory: Directory containing source documents
            output_file: Output file for the labeled dataset
            sample_size: Maximum number of documents to include
            
        Returns:
            Path to created training dataset
        """
        documents = self.document_reader.get_documents_from_directory(source_directory)
        
        if sample_size and len(documents) > sample_size:
            import random
            documents = random.sample(documents, sample_size)
        
        # Create labeled dataset
        data_rows = []
        
        for doc in documents:
            text = doc['text']
            classification = self.hybrid_classifier.taxonomy_processor.classify_document(text)
            
            row = {
                'text': text,
                'file_path': doc['file_path']
            }
            
            # Add classification results as labels
            for facet, result in classification.items():
                row[facet] = result['value']
                row[f'{facet}_score'] = result['score']
            
            data_rows.append(row)
        
        # Save to file
        df = pd.DataFrame(data_rows)
        
        if output_file.endswith('.csv'):
            df.to_csv(output_file, index=False)
        else:
            df.to_excel(output_file, index=False)
        
        self.logger.info(f"Created training dataset with {len(data_rows)} samples: {output_file}")
        return output_file