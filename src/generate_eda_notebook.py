import nbformat as nbf

def create_eda_notebook():
    nb = nbf.v4.new_notebook()

    cells = []
    
    # 1. Introduction
    cells.append(nbf.v4.new_markdown_cell("# Exploratory Data Analysis\n\nIn this notebook, we analyze the cleaned hospital readmission dataset to understand the target distribution, key features, and correlations."))
    
    cells.append(nbf.v4.new_code_cell(
        "import pandas as pd\n"
        "import numpy as np\n"
        "import matplotlib.pyplot as plt\n"
        "import seaborn as sns\n"
        "import warnings\n"
        "warnings.filterwarnings('ignore')\n\n"
        "# Set plotting styles\n"
        "sns.set_theme(style='whitegrid')\n"
        "plt.rcParams['figure.figsize'] = (10, 6)\n\n"
        "df = pd.read_csv('../data/processed/clean_data.csv')\n"
        "df_features = pd.read_csv('../data/processed/features.csv')\n"
        "df.head()"
    ))

    # 2. Class Distribution
    cells.append(nbf.v4.new_markdown_cell("## Class Distribution\n\nLet's check the distribution of the target variable `readmitted`. This represents patients readmitted within 30 days vs those who were not. Class imbalance is evident."))
    
    cells.append(nbf.v4.new_code_cell(
        "plt.figure(figsize=(6, 4))\n"
        "ax = sns.countplot(data=df, x='readmitted', palette='pastel')\n"
        "plt.title('Target Distribution: Readmitted (<30 Days)')\n"
        "plt.xlabel('Readmitted (0 = No, 1 = Yes)')\n"
        "plt.ylabel('Patient Count')\n"
        "for p in ax.patches:\n"
        "    ax.annotate(f'{p.get_height()}', (p.get_x() + p.get_width() / 2., p.get_height()), ha='center', xytext=(0, 5), textcoords='offset points')\n"
        "plt.show()"
    ))

    # 3. Readmission by Age Group
    cells.append(nbf.v4.new_markdown_cell("## Readmission Rate by Age Group\n\nAs patients age, does their likelihood of readmission within 30 days increase? Specifically, older groups (e.g., 70-80 years old) tend to show a higher rate of readmissions."))
    
    cells.append(nbf.v4.new_code_cell(
        "age_grouped = df.groupby('age')['readmitted'].mean().reset_index()\n\n"
        "plt.figure(figsize=(10, 5))\n"
        "sns.barplot(data=age_grouped, x='age', y='readmitted', palette='Blues_d')\n"
        "plt.title('Readmission Rate by Age Group')\n"
        "plt.xlabel('Age Group')\n"
        "plt.ylabel('Readmission Rate')\n"
        "plt.xticks(rotation=45)\n"
        "plt.show()"
    ))

    # 4. Readmission by Number of Medications
    cells.append(nbf.v4.new_markdown_cell("## Readmission Rate by Number of Medications\n\nPatients on a higher number of medications are often more severely ill. We visualize this relationship here using a line chart. A moving average or grouped line chart conveys this insight."))
    
    cells.append(nbf.v4.new_code_cell(
        "meds_grouped = df.groupby('num_medications')['readmitted'].mean().reset_index()\n\n"
        "plt.figure(figsize=(12, 5))\n"
        "sns.lineplot(data=meds_grouped, x='num_medications', y='readmitted', color='crimson')\n"
        "plt.title('Readmission Rate by Number of Medications')\n"
        "plt.xlabel('Number of Medications')\n"
        "plt.ylabel('Readmission Rate')\n"
        "plt.xlim(0, 60)\n"
        "plt.show()"
    ))

    # 5. Readmission by Diagnosis Category
    cells.append(nbf.v4.new_markdown_cell("## Readmission Rate by Diagnosis Category\n\nCategorizing primary diagnoses allows us to see variations across major disease types (e.g., Diabetes, Circulatory, Respiratory)."))
    
    cells.append(nbf.v4.new_code_cell(
        "df['diag_1_category'] = df_features['diag_1_category'].copy() # Bring categorical text back if available\n"
        "diag_grouped = df.groupby('diag_1_category')['readmitted'].mean().sort_values(ascending=False).reset_index()\n\n"
        "plt.figure(figsize=(10, 5))\n"
        "sns.barplot(data=diag_grouped, y='diag_1_category', x='readmitted', palette='viridis')\n"
        "plt.title('Readmission Rate by Primary Diagnosis Category')\n"
        "plt.xlabel('Readmission Rate')\n"
        "plt.ylabel('Diagnosis Category')\n"
        "plt.show()"
    ))

    # 6. Correlation Heatmap
    cells.append(nbf.v4.new_markdown_cell("## Correlation Heatmap\n\nFinally, we view a heatmap of numerical predictors to find any distinct linear relationships."))
    
    cells.append(nbf.v4.new_code_cell(
        "numeric_cols = ['time_in_hospital', 'num_lab_procedures', 'num_procedures', \n"
        "               'num_medications', 'number_outpatient', 'number_emergency', \n"
        "               'number_inpatient', 'number_diagnoses', 'readmitted']\n\n"
        "plt.figure(figsize=(10, 8))\n"
        "corr = df[numeric_cols].corr()\n"
        "sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', square=True)\n"
        "plt.title('Correlation Heatmap of Numeric Features')\n"
        "plt.show()"
    ))

    nb['cells'] = cells
    
    with open('../notebooks/EDA.ipynb', 'w') as f:
        nbf.write(nb, f)
        
    print("EDA.ipynb notebook generated successfully in notebooks/EDA.ipynb")

if __name__ == '__main__':
    create_eda_notebook()
