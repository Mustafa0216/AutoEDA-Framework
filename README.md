# Auto EDA Framework (Prototype)

An Automated Exploratory Data Analysis framework built in Python. This tool drastically reduces manual analysis time by automating critical EDA tasks, generating visualizations, and exporting everything into a formatted PDF report.

## Features

- **8 Automated EDA Tasks:**
  1. Dataset Overview (Shape, Datatypes)
  2. Missing Values Analysis
  3. Summary Statistics (Numerical & Categorical)
  4. Duplicate Detection & Removal Suggestions
  5. Outlier Detection (using IQR method)
  6. Feature Categorization (Unique values)
  7. Skewness and Kurtosis Indicators
  8. Correlation Analysis

- **5 Auto-Generated Visualizations:**
  1. Histograms (Distribution Analysis)
  2. Boxplots (Outlier visualization)
  3. Bar Charts (Categorical visualization)
  4. Correlation Heatmap
  5. Pairplots/Scatter plots (Bivariate relationships)

- **PDF Export:** Seamlessly exports all results into a highly readable PDF report (`EDA_Comprehensive_Report.pdf`) for sharing with stakeholders.

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/AutoEDA-Framework.git
cd AutoEDA-Framework
```

2. Install the required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

See `example.py` for a demonstration using the Titanic dataset.

```python
import seaborn as sns
from auto_eda import AutoEDA

# Load a sample dataset
df = sns.load_dataset('titanic')

# Initialize and run the layout
eda = AutoEDA(data=df, target_col='survived', output_dir='eda_report')
eda.run_all()
```

## Technologies Used
- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- SciPy
- FPDF2
