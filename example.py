import seaborn as sns
from auto_eda import AutoEDA

if __name__ == "__main__":
    print("Loading sample dataset (Titanic)...")
    # Load Titanic dataset from seaborn
    df = sns.load_dataset('titanic')

    # Initialize the Auto EDA framework
    eda = AutoEDA(data=df, target_col='survived', output_dir='titanic_eda_report')

    # Execute the full EDA and generate the PDF report
    eda.run_all()
