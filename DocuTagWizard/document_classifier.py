"""
Document Classification System
Main engine that orchestrates document processing, taxonomy classification, and output generation.
"""

import os
import logging
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd
from datetime import datetime

from document_reader import DocumentReader
from hybrid_classifier import HybridClassifier
from ml_trainer import MLModelTrainer

class DocumentClassifier:
    """Main document classification system with hybrid ML and rule-based approach."""
    
    def __init__(self, taxonomy_file_path: str, enable_ml: bool = True):
        self.taxonomy_file_path = taxonomy_file_path
        self.document_reader = DocumentReader()
        self.hybrid_classifier = HybridClassifier(taxonomy_file_path, enable_ml)
        self.ml_trainer = MLModelTrainer(taxonomy_file_path)
        self.enable_ml = enable_ml
        self.logger = logging.getLogger(__name__)
        
        # Set up logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
    
    def classify_documents_in_directory(self, input_directory: str, 
                                      output_file: str = "classification_results.xlsx",
                                      min_score: float = 0.5) -> str:
        """
        Classify all documents in a directory and generate Excel output.
        
        Args:
            input_directory: Path to directory containing documents
            output_file: Output Excel file path
            min_score: Minimum score threshold for tag assignment
            
        Returns:
            Path to the generated output file
        """
        self.logger.info(f"Starting classification of documents in: {input_directory}")
        
        # Get all documents from directory
        documents = self.document_reader.get_documents_from_directory(input_directory)
        
        if not documents:
            self.logger.warning("No documents found or no text could be extracted")
            return ""
        
        # Classify each document
        results = []
        for i, doc in enumerate(documents, 1):
            self.logger.info(f"Classifying document {i}/{len(documents)}: {os.path.basename(doc['file_path'])}")
            
            # Get hybrid classification (combines rules + ML)
            classification = self.hybrid_classifier.classify_document(doc['text'])
            
            # Get tags that meet minimum score threshold
            tags = self.hybrid_classifier.get_classification_tags(doc['text'], min_score)
            
            # Prepare result row
            result_row = {
                'File Path': doc['file_path'],
                'File Name': os.path.basename(doc['file_path']),
                'Tags': '; '.join(tags) if tags else 'No tags assigned',
                'Total Tags': len(tags)
            }
            
            # Add individual facet classifications (enhanced with ML data)
            for facet, facet_result in classification.items():
                result_row[f'{facet}_Value'] = facet_result['value']
                result_row[f'{facet}_Combined_Score'] = round(facet_result['combined_score'], 2)
                result_row[f'{facet}_Rule_Score'] = round(facet_result['rule_score'], 2)
                result_row[f'{facet}_ML_Score'] = round(facet_result.get('ml_score', 0.0), 2)
                result_row[f'{facet}_Method'] = facet_result['method']
                result_row[f'{facet}_Confidence'] = facet_result['confidence']
                result_row[f'{facet}_Matches'] = '; '.join(facet_result.get('matches', [])[:3])  # Top 3 matches
            
            results.append(result_row)
        
        # Create output DataFrame
        df_results = pd.DataFrame(results)
        
        # Generate output file
        output_path = self._generate_output_file(df_results, output_file, classification_summary=self._get_classification_summary(results))
        
        self.logger.info(f"Classification completed. Results saved to: {output_path}")
        return output_path
    
    def _generate_output_file(self, df_results: pd.DataFrame, output_file: str, 
                            classification_summary: Dict) -> str:
        """Generate Excel output file with results and summary."""
        
        # Create Excel writer
        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            # Main results sheet
            df_results.to_excel(writer, sheet_name='Classification Results', index=False)
            
            # Summary sheet
            summary_data = {
                'Metric': ['Total Documents', 'Documents with Tags', 'Documents without Tags', 
                          'Average Tags per Document', 'Classification Date'],
                'Value': [
                    len(df_results),
                    len(df_results[df_results['Total Tags'] > 0]),
                    len(df_results[df_results['Total Tags'] == 0]),
                    round(df_results['Total Tags'].mean(), 2),
                    datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                ]
            }
            df_summary = pd.DataFrame(summary_data)
            df_summary.to_excel(writer, sheet_name='Summary', index=False)
            
            # Facet distribution sheet with method analysis
            facet_distributions = []
            method_analysis = []
            
            for facet in self.hybrid_classifier.taxonomy_processor.get_available_facets():
                value_col = f'{facet}_Value'
                method_col = f'{facet}_Method'
                
                if value_col in df_results.columns:
                    value_counts = df_results[value_col].value_counts()
                    for value, count in value_counts.items():
                        facet_distributions.append({
                            'Facet': facet,
                            'Value': value,
                            'Document Count': count,
                            'Percentage': round(count / len(df_results) * 100, 1)
                        })
                    
                    # Analyze classification methods used
                    if method_col in df_results.columns:
                        method_counts = df_results[method_col].value_counts()
                        for method, count in method_counts.items():
                            method_analysis.append({
                                'Facet': facet,
                                'Method': method,
                                'Count': count,
                                'Percentage': round(count / len(df_results) * 100, 1)
                            })
            
            if facet_distributions:
                df_facet_dist = pd.DataFrame(facet_distributions)
                df_facet_dist.to_excel(writer, sheet_name='Facet Distribution', index=False)
            
            # Method analysis sheet
            if method_analysis:
                df_method_analysis = pd.DataFrame(method_analysis)
                df_method_analysis.to_excel(writer, sheet_name='Method Analysis', index=False)
        
        return output_file
    
    def _get_classification_summary(self, results: List[Dict]) -> Dict:
        """Generate classification summary statistics."""
        total_docs = len(results)
        docs_with_tags = len([r for r in results if r['Total Tags'] > 0])
        
        return {
            'total_documents': total_docs,
            'documents_with_tags': docs_with_tags,
            'documents_without_tags': total_docs - docs_with_tags,
            'classification_rate': round(docs_with_tags / total_docs * 100, 2) if total_docs > 0 else 0
        }
    
    def classify_single_document(self, file_path: str, min_score: float = 0.5) -> Dict:
        """
        Classify a single document and return detailed results.
        
        Args:
            file_path: Path to the document
            min_score: Minimum score threshold for tag assignment
            
        Returns:
            Dictionary with classification results
        """
        if not self.document_reader.is_supported_format(file_path):
            return {'error': f'Unsupported file format: {Path(file_path).suffix}'}
        
        if not os.path.exists(file_path):
            return {'error': f'File not found: {file_path}'}
        
        # Extract text
        text = self.document_reader.extract_text(file_path)
        if not text:
            return {'error': 'Could not extract text from document'}
        
        # Classify using hybrid approach
        classification = self.hybrid_classifier.classify_document(text)
        tags = self.hybrid_classifier.get_classification_tags(text, min_score)
        
        return {
            'file_path': file_path,
            'tags': tags,
            'classification': classification,
            'text_preview': text[:500] + '...' if len(text) > 500 else text
        }
    
    def get_system_info(self) -> Dict:
        """Get information about the hybrid classification system."""
        info = self.hybrid_classifier.get_system_info()
        info.update({
            'supported_formats': list(self.document_reader.supported_extensions),
            'taxonomy_file': self.taxonomy_file_path
        })
        return info
    
    def train_ml_models(self, training_directory: str, model_type: str = 'random_forest') -> Dict:
        """Train ML models for improved classification."""
        return self.ml_trainer.train_from_directory(training_directory, model_type)
    
    def evaluate_models(self, test_directory: str) -> Dict:
        """Evaluate model performance."""
        return self.ml_trainer.evaluate_models(test_directory)