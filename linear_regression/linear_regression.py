from copy import deepcopy

import kagglehub
import pandas as pd
import os

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from dotenv import load_dotenv,get_key, set_key

load_dotenv()

class KaggleDatasetLoader:
    @staticmethod
    def load_dataset(dataset_name):
        if get_key('.env', 'DATASET_PATH') is not None:
            dataset_path = get_key('.env', 'DATASET_PATH')
        else:
            path = kagglehub.dataset_download(dataset_name)

            csv_files = [f for f in os.listdir(path) if f.endswith('.csv')]

            if not csv_files:
                raise FileNotFoundError(f"No CSV files found in {path}")

            dataset_path = os.path.join(path, csv_files[0])
            set_key('.env', 'DATASET_PATH', dataset_path)

        return pd.read_csv(dataset_path)

class DataEncoder:
    @staticmethod
    def process_categorical_features(df):
        x = df.drop(columns='charges')
        y = df['charges']

        categorical_features = x.select_dtypes(include='object').columns
        preprocessor = ColumnTransformer(
            transformers=[
                ('categorial', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features),
            ],
            remainder = 'passthrough'
        )
        x_encoded = preprocessor.fit_transform(df)
        x_encoded = pd.DataFrame(x_encoded, columns=preprocessor.get_feature_names_out())
        x_train,  x_test, y_train,  y_test =  train_test_split(
            x, y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )
        return x_train, x_test, y_train, y_test


def main():
    dataset = KaggleDatasetLoader.load_dataset("mirichoi0218/insurance")
    x_train, x_test, y_train, y_test = DataEncoder.process_categorical_features(dataset)
    reg = LinearRegression().fit(x_train, y_train)
    print(reg.score(x_test, y_test))

if __name__ == "__main__":
    main()