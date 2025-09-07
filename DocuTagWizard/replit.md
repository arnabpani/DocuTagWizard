# Document Classification System

## Overview
A Python-based document classification system that automatically classifies documents (PDF, Word, text files) using rule-based taxonomy matching. The system uses regex patterns and weighted scoring to assign tags to documents based on content analysis.

## Current State
✅ **Complete and Functional** - The system is ready for production use

## Recent Changes (September 7, 2025)
- Built complete document classification system from scratch
- Implemented support for PDF, Word, and text document processing  
- Created rule-based classification engine using taxonomy Excel file
- **ENHANCED with Machine Learning capabilities**:
  - Added ML text processor with TF-IDF vectorization and feature extraction
  - Built hybrid classifier combining rule-based and ML predictions
  - Created ML model training functionality with multiple algorithms
  - Added model evaluation and explanation features
- Enhanced CLI interface with ML training and evaluation options
- Generated comprehensive Excel output with hybrid results and method analysis
- Successfully tested with sample documents

## Project Architecture

### Core Components
1. **DocumentReader** (`document_reader.py`)
   - Extracts text from PDF, DOCX, and TXT files
   - Handles encoding issues and error recovery
   - Processes entire directories recursively

2. **TaxonomyProcessor** (`taxonomy_processor.py`)
   - Loads classification rules from Excel taxonomy file
   - Applies regex-based pattern matching with weighted scoring
   - Handles anti-signals and rule conflicts
   - Supports 11 classification facets

3. **MLTextProcessor** (`ml_text_processor.py`)
   - Advanced text preprocessing with NLTK
   - TF-IDF feature extraction and vectorization
   - Multiple ML algorithms (Random Forest, Naive Bayes, SVM)
   - Model training, saving, and loading capabilities

4. **HybridClassifier** (`hybrid_classifier.py`)
   - Combines rule-based and ML predictions
   - Configurable weighting between approaches
   - Enhanced confidence scoring and method tracking
   - Detailed prediction explanations

5. **MLModelTrainer** (`ml_trainer.py`)
   - ML model training from document directories
   - Performance evaluation and metrics
   - Training dataset creation and management
   - Model comparison and validation

6. **DocumentClassifier** (`document_classifier.py`)
   - Main orchestration engine with hybrid approach
   - Processes documents using both rules and ML
   - Creates detailed Excel reports with method analysis

7. **Enhanced CLI Interface** (`main.py`)
   - ML model training and evaluation commands
   - Detailed prediction explanations
   - Rule-based vs ML mode selection
   - Advanced system diagnostics

### Classification Facets
The system classifies documents across 11 different facets:
- ArtifactType (25 rules)
- ProcessArea (17 rules)  
- SAPModule (19 rules)
- ObjectCategory (16 rules)
- LifecyclePhase (14 rules)
- Status (10 rules)
- Region (8 rules)
- SystemEnv (5 rules)
- Confidentiality (5 rules)
- GenericType (25 rules)
- Identifier (5 rules)

### Key Features
- **Multi-format Support**: PDF, Word documents, plain text
- **Hybrid Classification**: Combines rule-based regex patterns with machine learning
- **Machine Learning Models**: Random Forest, Naive Bayes, and SVM algorithms
- **Advanced Text Processing**: TF-IDF vectorization, n-gram features, text preprocessing
- **Model Training**: Automated ML training from document collections
- **Performance Evaluation**: Cross-validation, accuracy metrics, model comparison
- **Intelligent Fusion**: Configurable weighting between rule-based and ML predictions
- **Prediction Explanations**: Detailed breakdowns of classification decisions
- **Enhanced Output**: Excel reports with method analysis and confidence scoring
- **CLI Interface**: ML training, evaluation, and explanation modes
- **Configurable Thresholds**: Adjustable scoring for both rule-based and hybrid approaches
- **Error Handling**: Robust processing with detailed logging

## Usage Examples

### Batch Processing (Hybrid Mode)
```bash
python main.py --input-dir documents/ --taxonomy-file taxonomy.xlsx --output-file results.xlsx
```

### Train ML Models
```bash
python main.py --train-ml training_docs/ --taxonomy-file taxonomy.xlsx --model-type random_forest
```

### Evaluate Model Performance
```bash
python main.py --evaluate test_docs/ --taxonomy-file taxonomy.xlsx
```

### Single File with Detailed Explanation
```bash
python main.py --explain document.pdf --explain-facet GenericType --taxonomy-file taxonomy.xlsx
```

### Rule-based Only Mode
```bash
python main.py --input-dir documents/ --taxonomy-file taxonomy.xlsx --disable-ml
```

### System Information
```bash
python main.py --info --taxonomy-file taxonomy.xlsx
```

## Dependencies
- pandas - Data processing and Excel I/O
- openpyxl - Excel file handling
- python-docx - Word document processing
- PyPDF2 - PDF text extraction
- nltk - Natural language processing and text preprocessing
- scikit-learn - Machine learning algorithms and text vectorization
- numpy - Numerical computing for ML operations

## Testing Results
Successfully tested with expanded sample documents showing:
- **Hybrid System**: Enhanced accuracy through rule-based and ML combination
- **Multiple Document Types**: Policy, technical specs, business requirements, user manuals, SOPs, project charters, incident reports, meeting minutes, training guides, and workflow specifications
- **Enhanced Output**: Excel reports with rule-based scores, ML confidence, combined scores, and method analysis
- **System Scalability**: Ready for ML training with larger document collections
- **Performance Monitoring**: Detailed metrics on classification methods used

### Sample Classification Results:
- Policy documents: Properly classified with high confidence
- Technical specifications: Accurately identified with method tracking
- Business requirements: Correctly categorized with detailed scoring
- Training materials and SOPs: Successfully processed with appropriate tags

## User Preferences
- Focus on practical, production-ready solutions
- Comprehensive error handling and logging
- Clear command-line interface
- Detailed output reports for analysis