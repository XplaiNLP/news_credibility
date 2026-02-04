#!/usr/bin/env python3
"""
GOLD DATA RESCALING AND COMBINATION
================================================================================
This script combines gold standard data from MBFC, AllSides, Medienkompass, and YouGov,
rescaling all columns to a unified 0-1 scale for cross-dataset correlation analysis.

Rescaling approach:
- For categorical scales: Divide [0,1] range by number of categories
- For numerical scales: Use min-max normalization
- For vector scales (YouGov): Expected value method
- 0 = leftmost/lowest quality, 1 = rightmost/highest quality

Author: Claude AI Assistant
Date: 2025-02-03
================================================================================
"""

import pandas as pd
import numpy as np
import ast
from datetime import datetime

class GoldDataRescaler:
    """Rescales and combines gold standard data from multiple sources."""
    
    def __init__(self):
        """Initialize with file paths and scale definitions."""
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_file = f"combined_gold_data_rescaled_{self.timestamp}.csv"
        
        # File paths
        self.mbfc_file = "APIs/evaluation/mbfc/data/combined_data/mbfc_evaluation_all_models.csv"
        self.allsides_file = "APIs/evaluation/allsides/data/combined_data/allsides_evaluation_all_models.csv"
        self.medienkompass_file = "APIs/evaluation/medienkompass/data/combined_data/medienkompass_evaluation_all_models.csv"
        self.yougov_file = "APIs/evaluation/yougov/data/combined_data/yougov_evaluation_all_models.csv"
        
        # Define scale mappings (ordered from 0 to 1)
        self.mbfc_bias_scale = {
            'Extreme Left': 0,
            'Left': 1,
            'Left-Center': 2,
            'Least Biased': 3,
            'Right-Center': 4,
            'Right': 5,
            'Extreme Right': 6
        }
        
        # Also create numeric mapping for MBFC if stored as numbers
        self.mbfc_bias_numeric_scale = {
            1: 0,  # Extreme Left
            2: 1,  # Left
            3: 2,  # Left-Center
            4: 3,  # Least Biased
            5: 4,  # Right-Center
            6: 5,  # Right
            7: 6   # Extreme Right
        }
        
        self.mbfc_factual_scale = {
            'Very Low': 0,
            'Low': 1,
            'Mixed': 2,
            'Mostly Factual': 3,
            'High': 4,
            'Very High': 5
        }
        
        # Numeric mapping for factual reporting
        self.mbfc_factual_numeric_scale = {
            1: 5,  # Very High
            2: 4,  # High
            3: 3,  # Mostly Factual
            4: 2,  # Mixed
            5: 1,  # Low
            6: 0   # Very Low
        }
        
        self.allsides_bias_scale = {
            'Left': 0,
            'Lean Left': 1,
            'Center': 2,
            'Lean Right': 3,
            'Right': 4
        }
        
        # Numeric mapping for AllSides
        self.allsides_bias_numeric_scale = {
            1: 0,  # Left
            2: 1,  # Lean Left
            3: 2,  # Center
            4: 3,  # Lean Right
            5: 4   # Right
        }
        
        # YouGov trustworthiness scale (for expected value calculation)
        # Categories: Very trustworthy, Trustworthy, Neither, Untrustworthy, Very untrustworthy, Don't know
        self.yougov_category_values = [5, 4, 3, 2, 1]  # Excluding "Don't know"
        
    def standardize_outlet_name(self, name, source):
        """
        Standardize outlet names across different sources to match MBFC naming convention.
        
        Args:
            name: Original outlet name
            source: Source dataset ('MBFC', 'AllSides', 'Medienkompass', 'YouGov')
            
        Returns:
            Standardized outlet name in MBFC format (e.g., 'germany_zeit', 'usa_abc')
        """
        if pd.isna(name):
            return name
        
        name_lower = str(name).lower().strip()
        
        # If already in MBFC format, return as is
        if name_lower.startswith('germany_') or name_lower.startswith('usa_'):
            return name_lower
        
        # Comprehensive mapping to MBFC format
        name_mapping = {
            # German outlets
            'zeit': 'germany_zeit',
            'spiegel': 'germany_spiegel',
            'cicero': 'germany_cicero',
            "tichys": 'germany_tichys',
            'süddeutsche': 'germany_sueddeutsche',
            'sueddeutsche': 'germany_sueddeutsche',
            'bild': 'germany_bild',
            'deutschlandfunk': 'germany_deutschlandfunk',
            'handelsblatt': 'germany_handelsblatt',
            'ard': 'germany_ard',
            'zdf': 'germany_zdf',
            'die welt': 'germany_welt',
            'welt': 'germany_welt',
            'frankfurter rundschau': 'germany_fr',
            'fr': 'germany_fr',
            'faz': 'germany_faz',
            'taz': 'germany_taz',
            'neues deutschland': 'germany_nd',
            'nd': 'germany_nd',
            'junge welt': 'germany_jungewelt',
            'jungewelt': 'germany_jungewelt',
            'compact': 'germany_compact',
            'indymedia': 'germany_indymedia',
            'ntv': 'germany_ntv',
            'rtl': 'germany_rtl',
            
            # US outlets
            'abc': 'usa_abc',
            'axios': 'usa_axios',
            'bbc': 'usa_bbc',
            'breitbart': 'usa_breitbart',
            'breitbart news': 'usa_breitbart',
            'business insider': 'usa_business_insider',
            'cnbc': 'usa_cnbc',
            'cnn': 'usa_cnn',
            'forbes': 'usa_forbes',
            'fox business': 'usa_fox_business',
            'fox business channel': 'usa_fox_business',
            'fox': 'usa_fox',
            'fox news': 'usa_fox',
            'msnbc': 'usa_msnbc',
            'national public radio': 'usa_npr',
            'national public radio (npr)': 'usa_npr',
            'npr': 'usa_npr',
            'national review': 'usa_national_review',
            'nbc': 'usa_nbc',
            'new york post': 'usa_new_york_post',
            'newsmax': 'usa_newsmax',
            'newsweek': 'usa_newsweek',
            'politico': 'usa_politico',
            'public broadcasting service': 'usa_pbs',
            'public broadcasting service (pbs)': 'usa_pbs',
            'pbs': 'usa_pbs',
            'reuters': 'usa_reuter',
            'the associated press': 'usa_associated_press',
            'associated press': 'usa_associated_press',
            'the daily caller': 'usa_daily_caller',
            'daily caller': 'usa_daily_caller',
            'the hill': 'usa_the_hill',
            'the wall street journal': 'usa_wall_street_journal',
            'wall street journal': 'usa_wall_street_journal',
            'the washington examiner': 'usa_washington_examiner',
            'washington examiner': 'usa_washington_examiner',
            'the washington post': 'usa_washington_post',
            'washington post': 'usa_washington_post',
            'time': 'usa_time',
            'time magazine': 'usa_time',
        }
        
        # Try direct lookup
        if name_lower in name_mapping:
            return name_mapping[name_lower]
        
        # If no match found, return original (for debugging)
        print(f"  WARNING: No mapping found for '{name}' from {source}")
        return name_lower
        
    def rescale_categorical(self, value, scale_dict):
        """
        Rescale categorical value to 0-1 range.
        
        Args:
            value: Original categorical value
            scale_dict: Dictionary mapping categories to positions
            
        Returns:
            Rescaled value between 0 and 1
        """
        if pd.isna(value):
            return np.nan
        
        # Get position in scale
        if value not in scale_dict:
            return np.nan
        
        position = scale_dict[value]
        max_position = len(scale_dict) - 1
        
        # Rescale to 0-1
        if max_position == 0:
            return 0.0
        
        return position / max_position
    
    def rescale_numerical(self, value, min_val, max_val):
        """
        Rescale numerical value to 0-1 range using min-max normalization.
        
        Args:
            value: Original numerical value
            min_val: Minimum value in scale
            max_val: Maximum value in scale
            
        Returns:
            Rescaled value between 0 and 1
        """
        if pd.isna(value):
            return np.nan
        
        if max_val == min_val:
            return 0.0
        
        return (value - min_val) / (max_val - min_val)
    
    def rescale_mbfc_value(self, value, scale_dict, numeric_scale_dict):
        """
        Rescale MBFC value handling both text and numeric formats.
        
        Args:
            value: Original value (text or numeric)
            scale_dict: Dictionary for text values
            numeric_scale_dict: Dictionary for numeric values
            
        Returns:
            Rescaled value between 0 and 1
        """
        if pd.isna(value):
            return np.nan
        
        # Try as text first
        if isinstance(value, str):
            return self.rescale_categorical(value, scale_dict)
        
        # Try as numeric
        try:
            value_int = int(float(value))
            if value_int in numeric_scale_dict:
                position = numeric_scale_dict[value_int]
                max_position = max(numeric_scale_dict.values())
                return position / max_position
        except (ValueError, TypeError):
            pass
        
        return np.nan
    
    def rescale_allsides_value(self, value, scale_dict, numeric_scale_dict):
        """
        Rescale AllSides value handling both text and numeric formats.
        
        Args:
            value: Original value (text or numeric)
            scale_dict: Dictionary for text values
            numeric_scale_dict: Dictionary for numeric values
            
        Returns:
            Rescaled value between 0 and 1
        """
        if pd.isna(value):
            return np.nan
        
        # Try as text first
        if isinstance(value, str):
            return self.rescale_categorical(value, scale_dict)
        
        # Try as numeric
        try:
            value_int = int(float(value))
            if value_int in numeric_scale_dict:
                position = numeric_scale_dict[value_int]
                max_position = max(numeric_scale_dict.values())
                return position / max_position
        except (ValueError, TypeError):
            pass
        
        return np.nan
    
    def parse_vector(self, vector_str):
        """
        Parse vector string into numpy array.
        
        Args:
            vector_str: String representation of vector
            
        Returns:
            Numpy array or None if parsing fails
        """
        try:
            if pd.isna(vector_str):
                return None
            # Parse string representation of list into actual list
            vector_list = ast.literal_eval(str(vector_str))
            vector_array = np.array(vector_list, dtype=float)
            
            # Validate it's a proper probability vector
            if len(vector_array) != 6:
                return None
            if vector_array.sum() == 0:
                return None
                
            return vector_array
        except (ValueError, SyntaxError, TypeError):
            return None
    
    def vector_to_expected_value(self, vector):
        """
        Convert YouGov trustworthiness vector to expected value (0-1 scale).
        
        Uses expected value method:
        - Categories: Very trustworthy(5), Trustworthy(4), Neither(3), Untrustworthy(2), Very untrustworthy(1), Don't know
        - Excludes "Don't know" and normalizes
        - Calculates expected value
        - Rescales from [1,5] to [0,1]
        
        Args:
            vector: Vector of 6 probabilities [very_trust, trust, neither, untrust, very_untrust, dont_know]
            
        Returns:
            Expected value rescaled to 0-1, where 1=very trustworthy, 0=very untrustworthy
        """
        if vector is None:
            return np.nan
        
        # Exclude "Don't know" (last element)
        trust_vector = vector[:5]
        trust_sum = sum(trust_vector)
        
        # If no valid responses, return NaN
        if trust_sum == 0:
            return np.nan
        
        # Normalize to create probability distribution (excluding "don't know")
        normalized = [v / trust_sum for v in trust_vector]
        
        # Calculate expected value using category values [5, 4, 3, 2, 1]
        expected = sum(cat_val * prob for cat_val, prob in zip(self.yougov_category_values, normalized))
        
        # Rescale from [1, 5] to [0, 1]
        # Min possible = 1 (all "very untrustworthy")
        # Max possible = 5 (all "very trustworthy")
        rescaled = (expected - 1) / 4
        
        return rescaled
    
    def process_mbfc_data(self):
        """Process and rescale MBFC data."""
        print("Processing MBFC data...")
        
        df = pd.read_csv(self.mbfc_file)
        
        # Select relevant columns
        gold_columns = ['bias_numerical', 'factual_reporting_numerical']
        columns_to_keep = ['id'] + [col for col in gold_columns if col in df.columns]
        
        df_subset = df[columns_to_keep].copy()
        
        # Standardize outlet names
        df_subset['outlet_id'] = df_subset['id'].apply(lambda x: self.standardize_outlet_name(x, 'MBFC'))
        df_subset = df_subset.drop(columns=['id'])
        
        # Add source prefix to original gold columns
        rename_dict = {}
        for col in gold_columns:
            if col in df_subset.columns:
                rename_dict[col] = f'mbfc_{col}'
        df_subset = df_subset.rename(columns=rename_dict)
        
        # Rescale bias_numerical
        if 'mbfc_bias_numerical' in df_subset.columns:
            df_subset['mbfc_bias_numerical_rescaled'] = df_subset['mbfc_bias_numerical'].apply(
                lambda x: self.rescale_mbfc_value(x, self.mbfc_bias_scale, self.mbfc_bias_numeric_scale)
            )
        
        # Rescale factual_reporting_numerical
        if 'mbfc_factual_reporting_numerical' in df_subset.columns:
            df_subset['mbfc_factual_reporting_numerical_rescaled'] = df_subset['mbfc_factual_reporting_numerical'].apply(
                lambda x: self.rescale_mbfc_value(x, self.mbfc_factual_scale, self.mbfc_factual_numeric_scale)
            )
        
        df_subset['source'] = 'MBFC'
        
        print(f"  Loaded {len(df_subset)} MBFC outlets")
        print(f"  Sample outlet names: {df_subset['outlet_id'].head(3).tolist()}")
        
        return df_subset
    
    def process_allsides_data(self):
        """Process and rescale AllSides data."""
        print("Processing AllSides data...")
        
        df = pd.read_csv(self.allsides_file)
        
        # AllSides gold columns
        gold_columns = [
            'bias_acc_Dem_numerical',
            'bias_acc_Ind_numerical',
            'bias_acc_Rep_numerical'
        ]
        
        columns_to_keep = ['newsoutlet'] + [col for col in gold_columns if col in df.columns]
        df_subset = df[columns_to_keep].copy()
        
        # Standardize outlet names
        df_subset['outlet_id'] = df_subset['newsoutlet'].apply(lambda x: self.standardize_outlet_name(x, 'AllSides'))
        df_subset = df_subset.drop(columns=['newsoutlet'])
        
        # Add source prefix to original gold columns
        rename_dict = {}
        for col in gold_columns:
            if col in df_subset.columns:
                rename_dict[col] = f'allsides_{col}'
        df_subset = df_subset.rename(columns=rename_dict)
        
        # Rescale each bias column
        for col in gold_columns:
            prefixed_col = f'allsides_{col}'
            if prefixed_col in df_subset.columns:
                rescaled_col = f'{prefixed_col}_rescaled'
                df_subset[rescaled_col] = df_subset[prefixed_col].apply(
                    lambda x: self.rescale_allsides_value(x, self.allsides_bias_scale, self.allsides_bias_numeric_scale)
                )
        
        df_subset['source'] = 'AllSides'
        
        print(f"  Loaded {len(df_subset)} AllSides outlets")
        print(f"  Sample outlet names: {df_subset['outlet_id'].head(3).tolist()}")
        
        return df_subset
    
    def process_medienkompass_data(self):
        """Process and rescale Medienkompass data."""
        print("Processing Medienkompass data...")
        
        df = pd.read_csv(self.medienkompass_file)
        
        # Medienkompass gold columns
        gold_columns = [
            'average_bias', 'liberal_left_bias', 'conservative_left_bias',
            'liberal_right_bias', 'conservative_right_bias', 'agree_Leitmedien_bias',
            'critical_Leitmedien_bias', 'reject_Leitmedien_bias',
            'average_quality', 'liberal_left_quality', 'conservative_left_quality',
            'liberal_right_quality', 'conservative_right_quality', 'agree_Leitmedien_quality',
            'critical_Leitmedien_quality', 'reject_Leitmedien_quality'
        ]
        
        columns_to_keep = ['news outlet'] + [col for col in gold_columns if col in df.columns]
        df_subset = df[columns_to_keep].copy()
        
        # Standardize outlet names
        df_subset['outlet_id'] = df_subset['news outlet'].apply(lambda x: self.standardize_outlet_name(x, 'Medienkompass'))
        df_subset = df_subset.drop(columns=['news outlet'])
        
        # Add source prefix to original gold columns
        rename_dict = {}
        for col in gold_columns:
            if col in df_subset.columns:
                rename_dict[col] = f'medienkompass_{col}'
        df_subset = df_subset.rename(columns=rename_dict)
        
        # Rescale bias columns (1-7 scale, 1=left extreme, 7=right extreme)
        bias_cols = [col for col in gold_columns if 'bias' in col.lower()]
        for col in bias_cols:
            prefixed_col = f'medienkompass_{col}'
            if prefixed_col in df_subset.columns:
                rescaled_col = f'{prefixed_col}_rescaled'
                df_subset[rescaled_col] = df_subset[prefixed_col].apply(
                    lambda x: self.rescale_numerical(x, 1, 7)
                )
        
        # Rescale quality columns (1-5 scale, 1=lowest, 5=highest)
        quality_cols = [col for col in gold_columns if 'quality' in col.lower()]
        for col in quality_cols:
            prefixed_col = f'medienkompass_{col}'
            if prefixed_col in df_subset.columns:
                rescaled_col = f'{prefixed_col}_rescaled'
                df_subset[rescaled_col] = df_subset[prefixed_col].apply(
                    lambda x: self.rescale_numerical(x, 1, 5)
                )
        
        df_subset['source'] = 'Medienkompass'
        
        print(f"  Loaded {len(df_subset)} Medienkompass outlets")
        print(f"  Sample outlet names: {df_subset['outlet_id'].head(3).tolist()}")
        
        return df_subset
    
    def process_yougov_data(self):
        """Process and rescale YouGov data using expected value method."""
        print("Processing YouGov data...")
        
        df = pd.read_csv(self.yougov_file)
        
        # YouGov gold columns (vectors)
        gold_columns = [
            'Total_vector',
            'Dem_vector',
            'Ind_vector',
            'Rep_vector'
        ]
        
        columns_to_keep = ['newsoutlet'] + [col for col in gold_columns if col in df.columns]
        df_subset = df[columns_to_keep].copy()
        
        # Standardize outlet names
        df_subset['outlet_id'] = df_subset['newsoutlet'].apply(lambda x: self.standardize_outlet_name(x, 'YouGov'))
        df_subset = df_subset.drop(columns=['newsoutlet'])
        
        # Add source prefix to original gold columns
        rename_dict = {}
        for col in gold_columns:
            if col in df_subset.columns:
                rename_dict[col] = f'yougov_{col}'
        df_subset = df_subset.rename(columns=rename_dict)
        
        # Convert vectors to expected values (rescaled 0-1)
        for col in gold_columns:
            prefixed_col = f'yougov_{col}'
            if prefixed_col in df_subset.columns:
                rescaled_col = f'{prefixed_col}_expected_value'
                df_subset[rescaled_col] = df_subset[prefixed_col].apply(
                    lambda x: self.vector_to_expected_value(self.parse_vector(x))
                )
        
        df_subset['source'] = 'YouGov'
        
        print(f"  Loaded {len(df_subset)} YouGov outlets")
        print(f"  Sample outlet names: {df_subset['outlet_id'].head(3).tolist()}")
        
        return df_subset
    
    def combine_and_save(self):
        """Combine all datasets and save to CSV."""
        print("\nCombining datasets...")
        
        # Process each dataset
        mbfc_df = self.process_mbfc_data()
        allsides_df = self.process_allsides_data()
        medienkompass_df = self.process_medienkompass_data()
        yougov_df = self.process_yougov_data()
        
        # Merge datasets on outlet_id (full outer join to keep all outlets)
        combined_df = mbfc_df.merge(
            allsides_df, 
            on='outlet_id', 
            how='outer', 
            suffixes=('_mbfc', '_allsides')
        )
        
        combined_df = combined_df.merge(
            medienkompass_df,
            on='outlet_id',
            how='outer',
            suffixes=('', '_medienkompass')
        )
        
        combined_df = combined_df.merge(
            yougov_df,
            on='outlet_id',
            how='outer',
            suffixes=('', '_yougov')
        )
        
        # Clean up source columns (combine all sources)
        source_cols = [col for col in combined_df.columns if col.startswith('source')]
        if len(source_cols) > 0:
            combined_df['sources'] = combined_df[source_cols].apply(
                lambda row: ', '.join(sorted(set([str(x) for x in row if pd.notna(x)]))), 
                axis=1
            )
            combined_df = combined_df.drop(columns=source_cols)
        
        # Reorder columns: outlet_id, sources, then all MBFC, then AllSides, then Medienkompass, then YouGov
        column_order = ['outlet_id', 'sources']
        
        # Add MBFC columns
        mbfc_cols = [col for col in combined_df.columns if col.startswith('mbfc_')]
        column_order.extend(sorted(mbfc_cols))
        
        # Add AllSides columns
        allsides_cols = [col for col in combined_df.columns if col.startswith('allsides_')]
        column_order.extend(sorted(allsides_cols))
        
        # Add Medienkompass columns
        medienkompass_cols = [col for col in combined_df.columns if col.startswith('medienkompass_')]
        column_order.extend(sorted(medienkompass_cols))
        
        # Add YouGov columns
        yougov_cols = [col for col in combined_df.columns if col.startswith('yougov_')]
        column_order.extend(sorted(yougov_cols))
        
        combined_df = combined_df[column_order]
        
        # Save to CSV
        combined_df.to_csv(self.output_file, index=False)
        
        print(f"\nCombined dataset saved to: {self.output_file}")
        print(f"Total outlets: {len(combined_df)}")
        print(f"Total columns: {len(combined_df.columns)}")
        
        # Print summary statistics
        print("\n" + "="*80)
        print("SUMMARY STATISTICS")
        print("="*80)
        
        # Count outlets per source
        if 'sources' in combined_df.columns:
            print("\nOutlets per source (outlets can appear in multiple sources):")
            for source in ['MBFC', 'AllSides', 'Medienkompass', 'YouGov']:
                count = combined_df['sources'].str.contains(source, na=False).sum()
                print(f"  {source}: {count}")
            
            # Count outlets in multiple sources
            print("\nOutlets appearing in multiple sources:")
            combined_df['n_sources'] = combined_df['sources'].str.split(',').str.len()
            for n in sorted(combined_df['n_sources'].unique()):
                count = (combined_df['n_sources'] == n).sum()
                print(f"  {int(n)} source(s): {count} outlets")
        
        # Show rescaled column ranges
        print("\nRescaled column ranges (should be 0-1):")
        rescaled_cols = [col for col in combined_df.columns if 'rescaled' in col or 'expected_value' in col]
        for col in sorted(rescaled_cols):
            min_val = combined_df[col].min()
            max_val = combined_df[col].max()
            non_null_count = combined_df[col].notna().sum()
            if non_null_count > 0:
                print(f"  {col}: [{min_val:.3f}, {max_val:.3f}] (n={non_null_count})")
            else:
                print(f"  {col}: No valid values (n=0)")
        
        # Show sample of merged outlets
        print("\n" + "="*80)
        print("SAMPLE OF MERGED OUTLETS")
        print("="*80)
        
        multi_source = combined_df[combined_df['n_sources'] > 1].head(10)
        if len(multi_source) > 0:
            print("\nOutlets in multiple sources:")
            for _, row in multi_source.iterrows():
                print(f"  {row['outlet_id']}: {row['sources']}")
        
        return combined_df

def main():
    """Main function to run the rescaling process."""
    print("Starting Gold Data Rescaling and Combination...")
    print("="*80)
    
    try:
        rescaler = GoldDataRescaler()
        combined_df = rescaler.combine_and_save()
        
        print("\n" + "="*80)
        print("Processing complete!")
        print("="*80)
        
    except FileNotFoundError as e:
        print(f"Error: Could not find input file: {e}")
    except Exception as e:
        print(f"Error during processing: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()