#!/usr/bin/env python3
"""
CROSS-DATASET GOLD LABEL CORRELATION ANALYSIS
================================================================================
This script analyzes Spearman correlations between MBFC gold labels and 
gold labels from other datasets (AllSides, Medienkompass, YouGov).

Comparison logic (separated by country):
- GERMAN outlets: MBFC Bias vs. Medienkompass Bias
                  MBFC Factual vs. Medienkompass Quality
- USA outlets: MBFC Bias vs. AllSides Bias
               MBFC Factual vs. YouGov Trustworthiness

Applies Bonferroni correction for multiple comparisons.

Author: Claude AI Assistant
Date: 2025-02-03
================================================================================
"""

import pandas as pd
import numpy as np
from scipy.stats import spearmanr
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class CrossDatasetCorrelationAnalyzer:
    """Analyzes correlations between MBFC and other dataset gold labels."""
    
    def __init__(self, csv_file):
        """Initialize with CSV file containing the rescaled gold data."""
        self.df = pd.read_csv(csv_file)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_file = f"cross_dataset_correlation_analysis_{self.timestamp}.txt"
        
        # Identify MBFC columns (reference) and comparison columns from other datasets
        self._identify_columns()
        
        # Split data by country
        self._split_by_country()
        
    def _identify_columns(self):
        """Identify MBFC reference columns and comparison columns from other datasets."""
        all_columns = self.df.columns.tolist()
        
        print("\nAll columns in dataset:")
        for col in all_columns:
            print(f"  {col}")
        
        # MBFC reference columns (rescaled only)
        self.mbfc_columns = {
            'bias': 'mbfc_bias_numerical_rescaled',
            'factual': 'mbfc_factual_reporting_numerical_rescaled'
        }
        
        # Other dataset columns (rescaled only)
        self.comparison_columns = {
            'allsides_bias': [],
            'medienkompass_bias': [],
            'medienkompass_quality': [],
            'yougov_trustworthiness': []
        }
        
        # Collect AllSides bias columns
        allsides_bias_cols = [col for col in all_columns 
                              if col.startswith('allsides_') and 'rescaled' in col]
        self.comparison_columns['allsides_bias'] = allsides_bias_cols
        
        # Collect Medienkompass bias columns
        medienkompass_bias_cols = [col for col in all_columns 
                                    if col.startswith('medienkompass_') 
                                    and 'bias' in col 
                                    and 'rescaled' in col]
        self.comparison_columns['medienkompass_bias'] = medienkompass_bias_cols
        
        # Collect Medienkompass quality columns
        medienkompass_quality_cols = [col for col in all_columns 
                                       if col.startswith('medienkompass_') 
                                       and 'quality' in col 
                                       and 'rescaled' in col]
        self.comparison_columns['medienkompass_quality'] = medienkompass_quality_cols
        
        # Collect YouGov trustworthiness columns - CHECK THE ACTUAL COLUMN NAMES
        yougov_cols = [col for col in all_columns 
                       if col.startswith('yougov_')]
        print(f"\nYouGov columns found: {yougov_cols}")
        
        # Filter for expected_value columns
        yougov_cols = [col for col in yougov_cols if 'expected_value' in col]
        self.comparison_columns['yougov_trustworthiness'] = yougov_cols
        
        print("\n" + "="*80)
        print("Column identification complete:")
        print(f"  MBFC bias: {self.mbfc_columns['bias']}")
        print(f"  MBFC factual: {self.mbfc_columns['factual']}")
        print(f"  AllSides bias columns: {len(self.comparison_columns['allsides_bias'])}")
        for col in self.comparison_columns['allsides_bias']:
            print(f"    - {col}")
        print(f"  Medienkompass bias columns: {len(self.comparison_columns['medienkompass_bias'])}")
        print(f"  Medienkompass quality columns: {len(self.comparison_columns['medienkompass_quality'])}")
        print(f"  YouGov trustworthiness columns: {len(self.comparison_columns['yougov_trustworthiness'])}")
        for col in self.comparison_columns['yougov_trustworthiness']:
            print(f"    - {col}")
    
    def _split_by_country(self):
        """Split dataset into German and USA outlets."""
        print("\nSplitting data by country...")
        
        # Identify country based on outlet_id prefix
        self.df['country'] = self.df['outlet_id'].apply(
            lambda x: 'germany' if str(x).startswith('germany_') else 'usa' if str(x).startswith('usa_') else 'unknown'
        )
        
        self.df_germany = self.df[self.df['country'] == 'germany'].copy()
        self.df_usa = self.df[self.df['country'] == 'usa'].copy()
        
        print(f"  German outlets: {len(self.df_germany)}")
        print(f"  USA outlets: {len(self.df_usa)}")
        print(f"  Unknown country: {len(self.df[self.df['country'] == 'unknown'])}")
    
    def calculate_correlations_with_bonferroni(self):
        """Calculate Spearman correlations with Bonferroni correction."""
        print("\nCalculating correlations with Bonferroni correction...")
        
        self.correlation_results = {
            'germany_bias': {},
            'germany_factual': {},
            'usa_bias': {},
            'usa_factual': {}
        }
        
        # GERMAN OUTLETS
        # MBFC bias vs Medienkompass bias
        self._analyze_country_parameter(
            'germany', 'bias', 'germany_bias',
            self.df_germany, ['medienkompass_bias']
        )
        
        # MBFC factual vs Medienkompass quality
        self._analyze_country_parameter(
            'germany', 'factual', 'germany_factual',
            self.df_germany, ['medienkompass_quality']
        )
        
        # USA OUTLETS
        # MBFC bias vs AllSides bias
        self._analyze_country_parameter(
            'usa', 'bias', 'usa_bias',
            self.df_usa, ['allsides_bias']
        )
        
        # MBFC factual vs YouGov trustworthiness
        self._analyze_country_parameter(
            'usa', 'factual', 'usa_factual',
            self.df_usa, ['yougov_trustworthiness']
        )
    
    def _analyze_country_parameter(self, country, param_name, result_key, df_subset, relevant_categories):
        """Analyze correlations for one MBFC parameter in one country."""
        mbfc_col = self.mbfc_columns[param_name]
        
        print(f"\n{country.upper()} - {param_name} parameter: {mbfc_col}")
        print(f"  Comparing against: {', '.join(relevant_categories)}")
        
        # Collect all comparison columns
        all_comparison_cols = []
        for category in relevant_categories:
            all_comparison_cols.extend(self.comparison_columns[category])
        
        print(f"  Total comparison columns: {len(all_comparison_cols)}")
        
        # Calculate correlations
        correlation_data = []
        p_values = []
        
        for comp_col in all_comparison_cols:
            # Get valid pairs (both values non-null)
            valid_mask = df_subset[mbfc_col].notna() & df_subset[comp_col].notna()
            valid_data = df_subset[valid_mask]
            
            if len(valid_data) >= 2:  # Need at least 2 points for correlation
                mbfc_values = valid_data[mbfc_col].values
                comp_values = valid_data[comp_col].values
                
                # Calculate Spearman correlation
                rho, p_value = spearmanr(mbfc_values, comp_values)
                
                # Determine category
                if comp_col.startswith('allsides_'):
                    category = 'AllSides_Bias'
                elif comp_col.startswith('medienkompass_') and 'bias' in comp_col:
                    category = 'Medienkompass_Bias'
                elif comp_col.startswith('medienkompass_') and 'quality' in comp_col:
                    category = 'Medienkompass_Quality'
                elif comp_col.startswith('yougov_'):
                    category = 'YouGov_Trustworthiness'
                else:
                    category = 'Unknown'
                
                correlation_data.append({
                    'comparison_column': comp_col,
                    'category': category,
                    'n_outlets': len(valid_data),
                    'rho': rho,
                    'p_value': p_value
                })
                
                p_values.append(p_value)
            else:
                print(f"  WARNING: Not enough data for {comp_col} (n={len(valid_data)})")
        
        # Apply Bonferroni correction
        n_comparisons = len([p for p in p_values if not np.isnan(p)])
        bonferroni_threshold = 0.05 / n_comparisons if n_comparisons > 0 else 0.05
        
        # Add Bonferroni-adjusted p-values and significance
        for i, result in enumerate(correlation_data):
            if not np.isnan(result['p_value']):
                result['p_value_bonferroni_adjusted'] = min(result['p_value'] * n_comparisons, 1.0)
                result['bonferroni_threshold'] = bonferroni_threshold
                result['significant_uncorrected'] = result['p_value'] < 0.05
                result['significant_bonferroni'] = result['p_value_bonferroni_adjusted'] < 0.05
            else:
                result['p_value_bonferroni_adjusted'] = np.nan
                result['bonferroni_threshold'] = bonferroni_threshold
                result['significant_uncorrected'] = False
                result['significant_bonferroni'] = False
        
        # Sort by correlation strength (absolute value, descending)
        correlation_data_sorted = sorted(
            correlation_data, 
            key=lambda x: abs(x['rho']) if not np.isnan(x['rho']) else -1, 
            reverse=True
        )
        
        self.correlation_results[result_key] = {
            'country': country,
            'parameter': param_name,
            'mbfc_column': mbfc_col,
            'n_outlets': len(df_subset),
            'n_comparisons': n_comparisons,
            'bonferroni_threshold': bonferroni_threshold,
            'correlations': correlation_data_sorted
        }
        
        print(f"  Completed {n_comparisons} valid comparisons")
        if n_comparisons > 0:
            print(f"  Bonferroni threshold: α = 0.05/{n_comparisons} = {bonferroni_threshold:.6f}")
    
    def get_summary_statistics(self):
        """Calculate summary statistics by category."""
        print("\nCalculating summary statistics by category...")
        
        self.summary_stats = {}
        
        for result_key, results in self.correlation_results.items():
            self.summary_stats[result_key] = {}
            
            # Group correlations by category
            by_category = {}
            for corr in results['correlations']:
                category = corr['category']
                if category not in by_category:
                    by_category[category] = []
                
                if not np.isnan(corr['rho']):
                    by_category[category].append(corr)
            
            # Calculate statistics for each category
            for category, corrs in by_category.items():
                if len(corrs) > 0:
                    rhos = [c['rho'] for c in corrs]
                    self.summary_stats[result_key][category] = {
                        'n_comparisons': len(corrs),
                        'mean_rho': np.mean(rhos),
                        'median_rho': np.median(rhos),
                        'min_rho': np.min(rhos),
                        'max_rho': np.max(rhos),
                        'std_rho': np.std(rhos),
                        'n_significant_uncorrected': sum(c['significant_uncorrected'] for c in corrs),
                        'n_significant_bonferroni': sum(c['significant_bonferroni'] for c in corrs)
                    }
    
    def generate_report(self):
        """Generate comprehensive correlation analysis report."""
        print(f"\nGenerating report: {self.output_file}")
        
        with open(self.output_file, 'w') as f:
            # Header
            f.write("CROSS-DATASET GOLD LABEL CORRELATION ANALYSIS\n")
            f.write("="*80 + "\n")
            f.write(f"Analysis started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total outlets in dataset: {len(self.df)}\n")
            f.write(f"  German outlets: {len(self.df_germany)}\n")
            f.write(f"  USA outlets: {len(self.df_usa)}\n\n")
            
            f.write("COMPARISON LOGIC (by country):\n")
            f.write("  GERMAN outlets:\n")
            f.write("    - MBFC Bias vs. Medienkompass Bias\n")
            f.write("    - MBFC Factual vs. Medienkompass Quality\n")
            f.write("  USA outlets:\n")
            f.write("    - MBFC Bias vs. AllSides Bias\n")
            f.write("    - MBFC Factual vs. YouGov Trustworthiness\n\n")
            
            # Dataset overview
            f.write("DATASET OVERVIEW\n")
            f.write("="*80 + "\n")
            
            # Count outlets per source
            if 'sources' in self.df.columns:
                f.write("\nOutlets per source:\n")
                for source in ['MBFC', 'AllSides', 'Medienkompass', 'YouGov']:
                    count = self.df['sources'].str.contains(source, na=False).sum()
                    f.write(f"  {source}: {count}\n")
            
            f.write("\nReference columns (MBFC):\n")
            f.write(f"  Bias: {self.mbfc_columns['bias']}\n")
            f.write(f"  Factual reporting: {self.mbfc_columns['factual']}\n")
            
            f.write("\nComparison columns by category:\n")
            f.write(f"  AllSides Bias: {len(self.comparison_columns['allsides_bias'])} columns\n")
            f.write(f"  Medienkompass Bias: {len(self.comparison_columns['medienkompass_bias'])} columns\n")
            f.write(f"  Medienkompass Quality: {len(self.comparison_columns['medienkompass_quality'])} columns\n")
            f.write(f"  YouGov Trustworthiness: {len(self.comparison_columns['yougov_trustworthiness'])} columns\n")
            
            # Main correlation results
            for result_key, results in self.correlation_results.items():
                f.write("\n" + "="*80 + "\n")
                f.write(f"CORRELATION ANALYSIS: {results['country'].upper()} - {results['parameter'].upper()}\n")
                f.write("="*80 + "\n")
                
                f.write(f"\nCountry: {results['country'].upper()}\n")
                f.write(f"Reference column: {results['mbfc_column']}\n")
                f.write(f"Number of outlets: {results['n_outlets']}\n")
                f.write(f"Number of comparisons: {results['n_comparisons']}\n")
                
                if results['n_comparisons'] > 0:
                    f.write(f"Bonferroni threshold: α = 0.05/{results['n_comparisons']} = {results['bonferroni_threshold']:.6f}\n")
                    
                    # All correlations table
                    f.write("\n" + "-"*80 + "\n")
                    f.write("ALL CORRELATIONS (sorted by |ρ|)\n")
                    f.write("-"*80 + "\n")
                    f.write(f"{'Comparison Column':<50} {'Category':<25} {'N':<5} {'ρ':<8} {'p':<10} {'p_Bonf':<10} {'Sig':<8}\n")
                    f.write("-"*80 + "\n")
                    
                    for corr in results['correlations']:
                        if not np.isnan(corr['rho']):
                            col_short = corr['comparison_column'][:48]
                            cat_short = corr['category'][:23]
                            
                            # Format p-values
                            if corr['p_value'] < 0.0001:
                                p_str = "<0.0001"
                            else:
                                p_str = f"{corr['p_value']:.4f}"
                            
                            if corr['p_value_bonferroni_adjusted'] < 0.0001:
                                p_bonf_str = "<0.0001"
                            elif corr['p_value_bonferroni_adjusted'] >= 1.0:
                                p_bonf_str = "1.0000"
                            else:
                                p_bonf_str = f"{corr['p_value_bonferroni_adjusted']:.4f}"
                            
                            # Significance markers
                            sig_uncorr = "✓" if corr['significant_uncorrected'] else " "
                            sig_bonf = "✓" if corr['significant_bonferroni'] else " "
                            sig_str = f"{sig_uncorr}/{sig_bonf}"
                            
                            f.write(f"{col_short:<50} {cat_short:<25} {corr['n_outlets']:<5} "
                                   f"{corr['rho']:7.4f}  {p_str:<10} {p_bonf_str:<10} {sig_str:<8}\n")
                    
                    f.write("\nNote: Sig shows uncorrected/Bonferroni-adjusted significance (✓ = p<0.05)\n")
                    
                    # Summary by category
                    f.write("\n" + "-"*80 + "\n")
                    f.write("SUMMARY BY CATEGORY\n")
                    f.write("-"*80 + "\n")
                    
                    if result_key in self.summary_stats:
                        for category, stats in self.summary_stats[result_key].items():
                            f.write(f"\n{category}:\n")
                            f.write(f"  Number of comparisons: {stats['n_comparisons']}\n")
                            f.write(f"  Mean ρ: {stats['mean_rho']:.4f}\n")
                            f.write(f"  Median ρ: {stats['median_rho']:.4f}\n")
                            f.write(f"  Range: [{stats['min_rho']:.4f}, {stats['max_rho']:.4f}]\n")
                            f.write(f"  Std dev: {stats['std_rho']:.4f}\n")
                            f.write(f"  Significant (uncorrected, α=0.05): {stats['n_significant_uncorrected']}/{stats['n_comparisons']}\n")
                            f.write(f"  Significant (Bonferroni, α={results['bonferroni_threshold']:.6f}): {stats['n_significant_bonferroni']}/{stats['n_comparisons']}\n")
                    
                    # Top correlations
                    f.write("\n" + "-"*80 + "\n")
                    f.write("TOP 5 STRONGEST CORRELATIONS\n")
                    f.write("-"*80 + "\n")
                    
                    valid_corrs = [c for c in results['correlations'] if not np.isnan(c['rho'])]
                    top_5 = valid_corrs[:5]
                    
                    for i, corr in enumerate(top_5, 1):
                        f.write(f"\n{i}. {corr['comparison_column']}\n")
                        f.write(f"   Category: {corr['category']}\n")
                        f.write(f"   Spearman ρ: {corr['rho']:.4f}\n")
                        
                        if corr['p_value'] < 0.0001:
                            f.write(f"   P-value (uncorrected): <0.0001")
                        else:
                            f.write(f"   P-value (uncorrected): {corr['p_value']:.4f}")
                        f.write(f" {'***' if corr['significant_uncorrected'] else ''}\n")
                        
                        if corr['p_value_bonferroni_adjusted'] < 0.0001:
                            f.write(f"   P-value (Bonferroni): <0.0001")
                        elif corr['p_value_bonferroni_adjusted'] >= 1.0:
                            f.write(f"   P-value (Bonferroni): 1.0000")
                        else:
                            f.write(f"   P-value (Bonferroni): {corr['p_value_bonferroni_adjusted']:.4f}")
                        f.write(f" {'***' if corr['significant_bonferroni'] else ''}\n")
                        
                        f.write(f"   Outlets: {corr['n_outlets']}\n")
                else:
                    f.write("\nNo valid comparisons available.\n")
            
            # Overall summary
            f.write("\n" + "="*80 + "\n")
            f.write("OVERALL SUMMARY\n")
            f.write("="*80 + "\n")
            
            for result_key, results in self.correlation_results.items():
                f.write(f"\n{results['country'].upper()} - {results['parameter'].upper()}:\n")
                
                valid_corrs = [c for c in results['correlations'] if not np.isnan(c['rho'])]
                if len(valid_corrs) > 0:
                    # Best correlation overall
                    best_corr = max(valid_corrs, key=lambda x: abs(x['rho']))
                    f.write(f"  Strongest correlation: {best_corr['comparison_column']}\n")
                    f.write(f"    Category: {best_corr['category']}\n")
                    f.write(f"    ρ = {best_corr['rho']:.4f}, p = {best_corr['p_value']:.6f}\n")
                    f.write(f"    Significant (Bonferroni): {'YES' if best_corr['significant_bonferroni'] else 'NO'}\n")
                    
                    # Count significant correlations
                    n_sig_uncorr = sum(c['significant_uncorrected'] for c in valid_corrs)
                    n_sig_bonf = sum(c['significant_bonferroni'] for c in valid_corrs)
                    
                    f.write(f"  Total significant (uncorrected): {n_sig_uncorr}/{len(valid_corrs)}\n")
                    f.write(f"  Total significant (Bonferroni): {n_sig_bonf}/{len(valid_corrs)}\n")
                else:
                    f.write(f"  No valid correlations calculated.\n")
            
            f.write(f"\nAnalysis completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    def run_analysis(self):
        """Run the complete correlation analysis pipeline."""
        print("Starting Cross-Dataset Correlation Analysis...")
        print("="*80)
        
        self.calculate_correlations_with_bonferroni()
        self.get_summary_statistics()
        self.generate_report()
        
        print(f"\nAnalysis complete! Results saved to: {self.output_file}")
        
        return self.correlation_results

def main():
    """Main function to run the analysis."""
    # Set your CSV file path here
    csv_file = "combined_gold_data_rescaled_20260203_165518.csv"
    
    try:
        analyzer = CrossDatasetCorrelationAnalyzer(csv_file)
        results = analyzer.run_analysis()
        
        # Print summary to console
        print("\n" + "="*80)
        print("ANALYSIS SUMMARY")
        print("="*80)
        
        for result_key, result_data in results.items():
            print(f"\n{result_data['country'].upper()} - {result_data['parameter'].upper()}:")
            
            valid_corrs = [c for c in result_data['correlations'] if not np.isnan(c['rho'])]
            if len(valid_corrs) > 0:
                best_corr = max(valid_corrs, key=lambda x: abs(x['rho']))
                print(f"  Strongest correlation: {best_corr['comparison_column']}")
                print(f"    Category: {best_corr['category']}")
                print(f"    ρ = {best_corr['rho']:.4f}, p = {best_corr['p_value']:.6f}")
                print(f"    Significant (Bonferroni): {'YES' if best_corr['significant_bonferroni'] else 'NO'}")
                
                n_sig_bonf = sum(c['significant_bonferroni'] for c in valid_corrs)
                print(f"  Significant correlations (Bonferroni): {n_sig_bonf}/{len(valid_corrs)}")
            else:
                print(f"  No valid correlations calculated")
        
    except FileNotFoundError:
        print(f"Error: File '{csv_file}' not found.")
        print("Please update the 'csv_file' variable in the main() function.")
    except Exception as e:
        print(f"Error during analysis: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()