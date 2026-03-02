from src.data_loader import load_data

def test_no_constant_columns():
    df = load_data("data/raw/10-HR-Employee-Attrition.csv")
    assert df.nunique().min() > 1