"""
Document Classification System - Main CLI Interface
"""

import argparse
import os
import sys
from pathlib import Path

from document_classifier import DocumentClassifier

def main():
    """Main CLI interface for the document classification system."""
    
    parser = argparse.ArgumentParser(
        description="Document Classification System - Classify documents using taxonomy rules"
    )
    
    parser.add_argument(
        "--input-dir", "-i",
        help="Directory containing documents to classify (PDF, DOCX, TXT)"
    )
    
    parser.add_argument(
        "--taxonomy-file", "-t",
        required=True,
        help="Path to taxonomy Excel file"
    )
    
    parser.add_argument(
        "--output-file", "-o",
        default="classification_results.xlsx",
        help="Output Excel file name (default: classification_results.xlsx)"
    )
    
    parser.add_argument(
        "--min-score", "-s",
        type=float,
        default=0.5,
        help="Minimum score threshold for tag assignment (default: 0.5)"
    )
    
    parser.add_argument(
        "--single-file", "-f",
        help="Classify a single file instead of a directory"
    )
    
    parser.add_argument(
        "--info",
        action="store_true",
        help="Show system information about taxonomy and supported formats"
    )
    
    parser.add_argument(
        "--train-ml",
        help="Train ML models using documents from specified directory"
    )
    
    parser.add_argument(
        "--model-type",
        choices=['random_forest', 'naive_bayes', 'svm'],
        default='random_forest',
        help="Type of ML model to train (default: random_forest)"
    )
    
    parser.add_argument(
        "--disable-ml",
        action="store_true",
        help="Disable ML classification, use rule-based only"
    )
    
    parser.add_argument(
        "--evaluate",
        help="Evaluate model performance on test directory"
    )
    
    parser.add_argument(
        "--explain",
        help="Get detailed explanation for classifying a single document"
    )
    
    parser.add_argument(
        "--explain-facet",
        help="Specific facet to explain (use with --explain)"
    )
    
    args = parser.parse_args()
    
    # Validate taxonomy file
    if not os.path.exists(args.taxonomy_file):
        print(f"Error: Taxonomy file not found: {args.taxonomy_file}")
        sys.exit(1)
    
    # Initialize classifier
    try:
        classifier = DocumentClassifier(args.taxonomy_file, enable_ml=not args.disable_ml)
    except Exception as e:
        print(f"Error initializing classifier: {str(e)}")
        sys.exit(1)
    
    # Show system info if requested
    if args.info:
        info = classifier.get_system_info()
        print("\n=== Hybrid Document Classification System Info ===")
        print(f"Taxonomy file: {info['taxonomy_file']}")
        print(f"Available facets: {', '.join(info['available_facets'])}")
        print(f"Supported formats: {', '.join(info['supported_formats'])}")
        print(f"ML enabled: {info['ml_enabled']}")
        if info['ml_enabled']:
            print(f"ML models loaded: {info.get('ml_models_loaded', 0)}")
            print(f"ML facets: {', '.join(info.get('ml_facets', []))}")
        print(f"Rule weight: {info.get('combination_weights', {}).get('rule_weight', 'N/A')}")
        print(f"ML weight: {info.get('combination_weights', {}).get('ml_weight', 'N/A')}")
        print("\nRules count by facet:")
        for facet, count in info['facet_rules_count'].items():
            print(f"  {facet}: {count} rules")
        return
    
    # Handle ML training
    if args.train_ml:
        if not os.path.exists(args.train_ml):
            print(f"Error: Training directory not found: {args.train_ml}")
            sys.exit(1)
        
        print(f"Training ML models using documents from: {args.train_ml}")
        print(f"Model type: {args.model_type}")
        print("-" * 50)
        
        try:
            training_results = classifier.train_ml_models(args.train_ml, args.model_type)
            
            if 'error' in training_results:
                print(f"Training failed: {training_results['error']}")
                sys.exit(1)
            
            print("✓ ML model training completed!")
            print(f"\nTraining Summary:")
            summary = training_results.get('training_summary', {})
            print(f"- Total documents: {summary.get('total_documents', 'N/A')}")
            print(f"- Facets trained: {summary.get('facets_trained', 'N/A')}")
            print(f"- Model type: {summary.get('model_type', 'N/A')}")
            
            print(f"\nFacet Performance:")
            for facet, results in training_results.get('facet_results', {}).items():
                print(f"- {facet}: {results.get('accuracy', 0):.3f} accuracy, CV: {results.get('cv_mean', 0):.3f}")
            
            if training_results.get('recommendations'):
                print(f"\nRecommendations:")
                for rec in training_results['recommendations']:
                    print(f"- {rec}")
                    
        except Exception as e:
            print(f"Error during training: {str(e)}")
            sys.exit(1)
        return
    
    # Handle model evaluation
    if args.evaluate:
        if not os.path.exists(args.evaluate):
            print(f"Error: Evaluation directory not found: {args.evaluate}")
            sys.exit(1)
        
        print(f"Evaluating models on: {args.evaluate}")
        print("-" * 50)
        
        try:
            eval_results = classifier.evaluate_models(args.evaluate)
            
            if 'error' in eval_results:
                print(f"Evaluation failed: {eval_results['error']}")
                sys.exit(1)
            
            print("✓ Model evaluation completed!")
            print(f"Test documents: {eval_results.get('test_documents_count', 'N/A')}")
            
            metrics = eval_results.get('overall_metrics', {})
            print(f"\nOverall Metrics:")
            print(f"- Rule-based average score: {metrics.get('rule_based_avg_score', 0):.3f}")
            print(f"- ML average confidence: {metrics.get('ml_avg_confidence', 0):.3f}")
            print(f"- Hybrid average score: {metrics.get('hybrid_avg_score', 0):.3f}")
            print(f"- Rule-ML agreement rate: {metrics.get('agreement_rate', 0):.1%}")
            
        except Exception as e:
            print(f"Error during evaluation: {str(e)}")
            sys.exit(1)
        return
    
    # Handle detailed explanation
    if args.explain:
        if not os.path.exists(args.explain):
            print(f"Error: File not found: {args.explain}")
            sys.exit(1)
        
        print(f"Explaining classification for: {args.explain}")
        print("-" * 50)
        
        try:
            # Get basic classification first
            result = classifier.classify_single_document(args.explain)
            
            if 'error' in result:
                print(f"Error: {result['error']}")
                sys.exit(1)
            
            print(f"File: {result['file_path']}")
            print(f"Tags: {', '.join(result['tags']) if result['tags'] else 'No tags assigned'}")
            
            # Get detailed explanation for specific facet
            if args.explain_facet:
                text = classifier.document_reader.extract_text(args.explain)
                explanation = classifier.hybrid_classifier.get_prediction_explanation(text, args.explain_facet)
                
                if 'error' in explanation:
                    print(f"Explanation error: {explanation['error']}")
                else:
                    print(f"\n=== Detailed Explanation for {args.explain_facet} ===")
                    print(f"Final prediction: {explanation['final_prediction']}")
                    print(f"Combined score: {explanation['combined_score']:.3f}")
                    print(f"Confidence: {explanation['confidence']}")
                    print(f"Method used: {explanation['method_used']}")
                    
                    print(f"\nRule-based component:")
                    rb = explanation['rule_based']
                    print(f"- Prediction: {rb['prediction']}")
                    print(f"- Score: {rb['score']:.3f}")
                    print(f"- Matches: {', '.join(rb['matches'][:5])}")
                    
                    if 'machine_learning' in explanation:
                        ml = explanation['machine_learning']
                        print(f"\nMachine learning component:")
                        print(f"- Prediction: {ml['prediction']}")
                        print(f"- Confidence: {ml['confidence']:.3f}")
                        print(f"- Top probabilities:")
                        for cls, prob in sorted(ml['all_probabilities'].items(), key=lambda x: x[1], reverse=True)[:3]:
                            print(f"  {cls}: {prob:.3f}")
            
        except Exception as e:
            print(f"Error during explanation: {str(e)}")
            sys.exit(1)
        return
    
    # Validate required arguments for classification commands
    if not args.input_dir and not args.single_file:
        parser.error("Either --input-dir or --single-file must be specified")
        return
    
    # Process single file
    if args.single_file:
        if not os.path.exists(args.single_file):
            print(f"Error: File not found: {args.single_file}")
            sys.exit(1)
        
        print(f"Classifying single file: {args.single_file}")
        result = classifier.classify_single_document(args.single_file, args.min_score)
        
        if 'error' in result:
            print(f"Error: {result['error']}")
            sys.exit(1)
        
        print(f"\nClassification Results:")
        print(f"File: {result['file_path']}")
        print(f"Tags: {', '.join(result['tags']) if result['tags'] else 'No tags assigned'}")
        print(f"\nDetailed Classification:")
        for facet, data in result['classification'].items():
            score = data.get('combined_score', data.get('score', 0))
            print(f"  {facet}: {data['value']} (score: {score:.2f})")
        
        return
    
    # Process directory
    if not os.path.exists(args.input_dir):
        print(f"Error: Input directory not found: {args.input_dir}")
        sys.exit(1)
    
    print(f"Processing documents in: {args.input_dir}")
    print(f"Using taxonomy: {args.taxonomy_file}")
    print(f"Minimum score threshold: {args.min_score}")
    print(f"ML enabled: {not args.disable_ml}")
    print(f"Output file: {args.output_file}")
    print("-" * 50)
    
    try:
        output_path = classifier.classify_documents_in_directory(
            args.input_dir,
            args.output_file,
            args.min_score
        )
        
        if output_path:
            print(f"\n✓ Classification completed successfully!")
            print(f"Results saved to: {output_path}")
            print("\nThe Excel file contains:")
            print("- 'Classification Results': Detailed results with rule-based and ML scores")
            print("- 'Summary': Overall classification statistics")
            print("- 'Facet Distribution': Distribution of values across facets")
            print("- 'Method Analysis': Analysis of classification methods used (rule-based vs ML vs hybrid)")
        else:
            print("No documents were processed or classified.")
            
    except Exception as e:
        print(f"Error during classification: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()