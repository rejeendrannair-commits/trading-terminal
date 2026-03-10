import numpy as np
from sklearn.ensemble import RandomForestClassifier

def train_model(df):

    df["returns"] = df["close"].pct_change()

    df["target"] = np.where(
        df["returns"].shift(-1)>0,1,0
    )

    df = df.dropna()

    X = df[["returns"]]

    y = df["target"]

    model = RandomForestClassifier()

    model.fit(X,y)

    return model