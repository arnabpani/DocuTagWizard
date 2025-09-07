"""
Taxonomy Processor Module
Processes taxonomy rules and classifies documents based on regex patterns and weights.
"""

import re
import logging
from typing import Dict, List, Tuple, Optional, Any

import pandas as pd

class TaxonomyProcessor:
    """Handles taxonomy data loading and document classification."""
    
    def __init__(self, taxonomy_file_path: str):
        self.taxonomy_file_path = taxonomy_file_path
        self.rules_data = {}
        self.logger = logging.getLogger(__name__)
        self._load_taxonomy_data()
    
    def _load_taxonomy_data(self):
        """Load all taxonomy rules from the Excel file."""
        try:
            # Get all sheet names
            excel_file = pd.ExcelFile(self.taxonomy_file_path)
            
            # Load rule sheets (sheets ending with '_Rules')
            rule_sheets = [sheet for sheet in excel_file.sheet_names if sheet.endswith('_Rules')]
            
            for sheet_name in rule_sheets:
                df = pd.read_excel(self.taxonomy_file_path, sheet_name=sheet_name)
                facet_name = sheet_name.replace('_Rules', '')
                self.rules_data[facet_name] = df
                self.logger.info(f"Loaded {len(df)} rules for facet: {facet_name}")
            
            # Also load identifier extraction rules
            if 'Identifier_Extraction' in excel_file.sheet_names:
                df_id = pd.read_excel(self.taxonomy_file_path, sheet_name='Identifier_Extraction')
                self.rules_data['Identifier'] = df_id
                self.logger.info(f"Loaded {len(df_id)} identifier extraction rules")
                
        except Exception as e:
            self.logger.error(f"Error loading taxonomy data: {str(e)}")
            raise
    
    def _apply_regex_rule(self, text: str, rule_row: pd.Series) -> Tuple[bool, float, List[str]]:
        """
        Apply a single regex rule to text.
        
        Returns:
            (matched, weight, matches)
        """
        try:
            # Get the regex pattern
            pattern = None
            if 'Examples / Regex' in rule_row.index:
                regex_val = rule_row['Examples / Regex']
                if pd.notna(regex_val):
                    pattern = str(regex_val)
            
            if pattern is None and 'If (signals)' in rule_row.index:
                signals_val = rule_row['If (signals)']
                if pd.notna(signals_val):
                    pattern = str(signals_val)
                    
            if pattern is None:
                return False, 0.0, []
            
            # Apply the regex pattern
            matches = re.findall(pattern, text, re.IGNORECASE | re.MULTILINE)
            
            if matches:
                # Check for anti-signals (negative patterns)
                if 'Anti-signals' in rule_row.index:
                    anti_val = rule_row['Anti-signals']
                    if pd.notna(anti_val):
                        anti_pattern = str(anti_val)
                        anti_matches = re.findall(anti_pattern, text, re.IGNORECASE | re.MULTILINE)
                        if anti_matches:
                            return False, 0.0, []
                
                # Get weight
                weight_val = rule_row.get('Weight', 1.0) if 'Weight' in rule_row.index else 1.0
                try:
                    weight = float(weight_val) if pd.notna(weight_val) else 1.0
                except (ValueError, TypeError):
                    weight = 1.0
                return True, weight, [str(m) for m in matches]
            
            return False, 0.0, []
            
        except Exception as e:
            self.logger.warning(f"Error applying regex rule: {str(e)}")
            return False, 0.0, []
    
    def classify_document(self, text: str) -> Dict[str, Any]:
        """
        Classify a document based on the taxonomy rules.
        
        Returns:
            Dictionary with facet classifications and scores
        """
        classification = {}
        
        for facet_name, rules_df in self.rules_data.items():
            facet_results = {}
            
            for index, rule_row in rules_df.iterrows():
                matched, weight, matches = self._apply_regex_rule(text, rule_row)
                
                if matched:
                    # Get the value to set
                    set_value = str(rule_row.get('Set (value)', 'Unknown'))
                    
                    if set_value not in facet_results:
                        facet_results[set_value] = {
                            'score': 0.0,
                            'matches': [],
                            'rule_ids': []
                        }
                    
                    facet_results[set_value]['score'] += weight
                    facet_results[set_value]['matches'].extend(matches)
                    facet_results[set_value]['rule_ids'].append(rule_row.get('Rule ID', f'Rule_{index}'))
            
            # Find the best match for this facet
            if facet_results:
                best_match = max(facet_results.items(), key=lambda x: x[1]['score'])
                classification[facet_name] = {
                    'value': best_match[0],
                    'score': best_match[1]['score'],
                    'matches': best_match[1]['matches'][:5],  # Limit matches shown
                    'all_candidates': {k: v['score'] for k, v in facet_results.items()}
                }
            else:
                classification[facet_name] = {
                    'value': 'Unclassified',
                    'score': 0.0,
                    'matches': [],
                    'all_candidates': {}
                }
        
        return classification
    
    def get_classification_tags(self, text: str, min_score: float = 0.5) -> List[str]:
        """
        Get classification tags for a document with minimum score threshold.
        
        Returns:
            List of tags (facet:value pairs) that meet the minimum score
        """
        classification = self.classify_document(text)
        tags = []
        
        for facet, result in classification.items():
            if result['score'] >= min_score and result['value'] != 'Unclassified':
                tags.append(f"{facet}:{result['value']}")
        
        return tags
    
    def get_available_facets(self) -> List[str]:
        """Get list of available classification facets."""
        return list(self.rules_data.keys())
    
    def get_facet_rules_count(self) -> Dict[str, int]:
        """Get count of rules for each facet."""
        return {facet: len(df) for facet, df in self.rules_data.items()}