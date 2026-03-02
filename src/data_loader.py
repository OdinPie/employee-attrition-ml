import pandas as pd

def load_data(path: str):
    df = pd.read_csv(path)

    new_cols = [col for col in df.columns if col != 'Attrition'] + ['Attrition']
    df = df[new_cols]

    df = df.drop(columns=['EmployeeCount', 'Over18', 'StandardHours']) # removed the constant columns

    return df