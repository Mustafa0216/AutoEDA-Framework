import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew, kurtosis
from fpdf import FPDF
import warnings

warnings.filterwarnings('ignore')

class AutoEDA:
    """
    Automated Exploratory Data Analysis Framework.
    Conducts 8 critical EDA tasks, generates 5 types of visualizations,
    and exports a comprehensive PDF report.
    """
    def __init__(self, data, target_col=None, output_dir="eda_output"):
        if isinstance(data, str):
            self.df = pd.read_csv(data)
        else:
            self.df = data.copy()
            
        self.target_col = target_col
        self.output_dir = output_dir
        self.numeric_cols = self.df.select_dtypes(include=np.number).columns.tolist()
        self.categorical_cols = self.df.select_dtypes(exclude=np.number).columns.tolist()
        
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
            
        self.report_content = []
        self.plot_paths = []

    def run_all(self):
        """Runs the complete EDA workflow and generates the PDF report."""
        print("Starting Auto EDA Workflow...")
        # 8 Critical Tasks
        print("1/14: Dataset Overview")
        self.dataset_overview()
        print("2/14: Missing Values Analysis")
        self.missing_values_analysis()
        print("3/14: Summary Statistics")
        self.summary_statistics()
        print("4/14: Duplicate Detection")
        self.duplicate_detection()
        print("5/14: Outlier Detection")
        self.outlier_detection()
        print("6/14: Feature Distribution (Categorization)")
        self.feature_distribution()
        print("7/14: Skewness and Kurtosis")
        self.skewness_kurtosis()
        print("8/14: Correlation Analysis")
        self.correlation_analysis()

        # 5 Visualizations
        print("9/14: Generating Histograms")
        self.plot_histograms()
        print("10/14: Generating Boxplots")
        self.plot_boxplots()
        print("11/14: Generating Bar Charts")
        self.plot_bar_charts()
        print("12/14: Generating Correlation Heatmap")
        self.plot_correlation_heatmap()
        print("13/14: Generating Pairplot")
        self.plot_pairplot()

        print("14/14: Exporting to PDF")
        self.export_to_pdf()
        print("Auto EDA Workflow Completed!")

    # --- 8 CRITICAL EDA TASKS ---

    def _add_text_to_report(self, title, content):
        self.report_content.append({"type": "text", "title": title, "content": content})

    def dataset_overview(self):
        shape = self.df.shape
        info = f"Dataset Shape: {shape[0]} rows and {shape[1]} columns.\n\n"
        info += f"Numeric Columns ({len(self.numeric_cols)}): {', '.join(self.numeric_cols)}\n"
        info += f"Categorical Columns ({len(self.categorical_cols)}): {', '.join(self.categorical_cols)}\n"
        self._add_text_to_report("1. Dataset Overview", info)

    def missing_values_analysis(self):
        missing = self.df.isnull().sum()
        missing = missing[missing > 0]
        if missing.empty:
            info = "No missing values found in the dataset."
        else:
            missing_pct = (missing / len(self.df)) * 100
            missing_df = pd.DataFrame({'Missing Values': missing, 'Percentage (%)': missing_pct})
            info = missing_df.to_string()
        self._add_text_to_report("2. Missing Values Analysis", info)

    def summary_statistics(self):
        desc = self.df.describe().round(2).to_string()
        self._add_text_to_report("3. Summary Statistics (Numerical)", desc)

    def duplicate_detection(self):
        duplicates = self.df.duplicated().sum()
        info = f"Number of duplicate rows found: {duplicates}"
        if duplicates > 0:
            info += f"\nRecommendation: Consider removing the {duplicates} duplicate rows before modeling."
        self._add_text_to_report("4. Duplicate Detection", info)

    def outlier_detection(self):
        outliers_info = []
        for col in self.numeric_cols:
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            outliers_count = ((self.df[col] < lower_bound) | (self.df[col] > upper_bound)).sum()
            if outliers_count > 0:
                outliers_info.append(f"{col}: {outliers_count} outliers")
        
        if not outliers_info:
            info = "No outliers detected using the IQR method."
        else:
            info = "Outliers detected (IQR method):\n" + "\n".join(outliers_info)
        self._add_text_to_report("5. Outlier Detection", info)

    def feature_distribution(self):
        info = []
        for col in self.categorical_cols:
            unique_vals = self.df[col].nunique()
            info.append(f"Categorical '{col}' has {unique_vals} unique values.")
        if not info:
             info = ["No categorical features to list."]
        self._add_text_to_report("6. Feature Variables Type & Uniqueness", "\n".join(info))

    def skewness_kurtosis(self):
        info = []
        for col in self.numeric_cols:
            s_val = self.df[col].skew()
            k_val = self.df[col].kurtosis()
            info.append(f"{col} - Skewness: {s_val:.2f}, Kurtosis: {k_val:.2f}")
        self._add_text_to_report("7. Skewness and Kurtosis", "\n".join(info))

    def correlation_analysis(self):
        if len(self.numeric_cols) > 1:
            corr_matrix = self.df[self.numeric_cols].corr()
            info = "Correlation Matrix:\n" + corr_matrix.round(2).to_string()
        else:
             info = "Not enough numerical columns for correlation analysis."
        self._add_text_to_report("8. Correlation Analysis", info)

    # --- 5 TYPES OF VISUALIZATIONS ---

    def _save_plot(self, filename):
        path = os.path.join(self.output_dir, filename)
        plt.tight_layout()
        plt.savefig(path, bbox_inches='tight', dpi=150)
        plt.close()
        self.plot_paths.append(path)
        self.report_content.append({"type": "image", "path": path})

    def plot_histograms(self):
        if not self.numeric_cols: return
        n_cols = 3
        n_rows = (len(self.numeric_cols) + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
        axes = axes.flatten()
        
        for i, col in enumerate(self.numeric_cols):
            sns.histplot(self.df[col], kde=True, ax=axes[i], color='skyblue')
            axes[i].set_title(f'Histogram of {col}')
            
        for j in range(i + 1, len(axes)):
            fig.delaxes(axes[j])
            
        self._save_plot("1_histograms.png")

    def plot_boxplots(self):
        if not self.numeric_cols: return
        n_cols = 3
        n_rows = (len(self.numeric_cols) + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
        axes = axes.flatten()
        
        for i, col in enumerate(self.numeric_cols):
            sns.boxplot(y=self.df[col], ax=axes[i], color='lightgreen')
            axes[i].set_title(f'Boxplot of {col}')
            
        for j in range(i + 1, len(axes)):
            fig.delaxes(axes[j])
            
        self._save_plot("2_boxplots.png")

    def plot_bar_charts(self):
        if not self.categorical_cols: return
        # Limit to first 6 categorical columns to avoid huge plots
        cols_to_plot = self.categorical_cols[:6]
        n_cols = 2
        n_rows = (len(cols_to_plot) + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 6 * n_rows))
        if n_rows == 1 and n_cols == 1:
            axes = [axes] # ensure iterable
        elif len(cols_to_plot) > 1:
            axes = axes.flatten()
        else:
            axes = [axes]
        
        for i, col in enumerate(cols_to_plot):
            top_cats = self.df[col].value_counts().nlargest(10)
            sns.barplot(x=top_cats.values, y=top_cats.index.astype(str), ax=axes[i], palette='viridis')
            axes[i].set_title(f'Top Categories in {col}')
            
        if len(cols_to_plot) > 1:
            for j in range(i + 1, len(axes)):
                fig.delaxes(axes[j])
            
        self._save_plot("3_barcharts.png")

    def plot_correlation_heatmap(self):
        if len(self.numeric_cols) > 1:
            plt.figure(figsize=(10, 8))
            corr = self.df[self.numeric_cols].corr()
            sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
            plt.title('Correlation Heatmap')
            self._save_plot("4_corr_heatmap.png")

    def plot_pairplot(self):
        if len(self.numeric_cols) > 1:
            # Pairplot can be slow, take a sample if dataset is large, and limit columns
            sample_df = self.df.sample(n=min(500, len(self.df)))
            cols_to_plot = self.numeric_cols[:min(5, len(self.numeric_cols))]
            
            # Using pairplot with seaborn
            hue_col = self.target_col if self.target_col in self.categorical_cols else None
            if hue_col and hue_col in sample_df.columns:
                g = sns.pairplot(sample_df[cols_to_plot + [hue_col]], hue=hue_col, corner=True)
            else:
                g = sns.pairplot(sample_df[cols_to_plot], corner=True)
                
            g.fig.suptitle('Pairplot of Numerical Features (Sampled)', y=1.02)
            self._save_plot("5_pairplot.png")

    # --- PDF REPORT EXPORT ---

    def export_to_pdf(self, filename="EDA_Comprehensive_Report.pdf"):
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        
        # Title Page
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 24)
        pdf.cell(0, 60, "", ln=1)
        pdf.cell(0, 20, "Auto EDA Framework", align="C", ln=1)
        pdf.set_font("Helvetica", "I", 16)
        pdf.cell(0, 10, "Comprehensive Automated Exploratory Data Analysis Report", align="C", ln=1)
        
        for item in self.report_content:
            if item["type"] == "text":
                pdf.add_page()
                pdf.set_font("Helvetica", "B", 16)
                pdf.cell(0, 10, item["title"], ln=1)
                pdf.ln(5)
                
                pdf.set_font("Courier", "", 8)
                content_str = str(item["content"])
                # Replace unsupported characters or handle long lines if needed, fpdf2 multi_cell handles wrapping
                try:
                    pdf.multi_cell(0, 5, text=content_str)
                except Exception as e:
                    print(f"Warning: Could not render text block for {item['title']}. Error: {e}")
                pdf.ln(10)
                
            elif item["type"] == "image":
                pdf.add_page()
                path = item["path"]
                
                # Image Title based on filename roughly
                img_name = os.path.basename(path).replace(".png", "").replace("_", " ").title()
                pdf.set_font("Helvetica", "B", 16)
                pdf.cell(0, 10, f"Visualization: {img_name}", ln=1)
                pdf.ln(5)
                
                # Add image, width 180 to fit A4 page margins roughly
                pdf.image(path, x=15, w=180)

        output_path = os.path.join(self.output_dir, filename)
        pdf.output(output_path)
        print(f"Report successfully saved to {output_path}")

if __name__ == "__main__":
    pass
