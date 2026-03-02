def demographic_parity(df, predictions):

    df = df.copy()
    df["pred"] = predictions

    male_rate = df[df["Gender"]=="Male"]["pred"].mean()
    female_rate = df[df["Gender"]=="Female"]["pred"].mean()

    return male_rate, female_rate