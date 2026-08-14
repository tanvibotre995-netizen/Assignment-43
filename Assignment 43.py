import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def MarvellousClassifier(DataPath):

    border = "-" * 50

    # Step 1 : Load Dataset
    print(border)
    print("Step 1 : Load Dataset")
    print(border)

    df = pd.read_csv(DataPath)

    # Fix typo in header if present
    df.rename(columns={"Wether": "Weather"}, inplace=True)

    print(df.head())
    print()

    # Step 2 : Clean and Prepare Data
    print(border)
    print("Step 2 : Clean and Prepare Data")
    print(border)

    df.dropna(inplace=True)

    # Label Encoding
    weather_encoder = LabelEncoder()
    temperature_encoder = LabelEncoder()
    play_encoder = LabelEncoder()

    df["Weather"] = weather_encoder.fit_transform(df["Weather"])
    df["Temperature"] = temperature_encoder.fit_transform(df["Temperature"])
    df["Play"] = play_encoder.fit_transform(df["Play"])

    print("After Label Encoding:")
    print(df.head())
    print()

    # Step 3 : Train Data
    print(border)
    print("Step 3 : Train Data")
    print(border)

    X = df[["Weather", "Temperature"]]
    Y = df["Play"]

    # Split into train/test
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.3, random_state=42)

    model = KNeighborsClassifier(n_neighbors=3)
    model.fit(X_train, Y_train)

    print("Model trained successfully")
    print()

    # Step 4 : Test Prediction
    print(border)
    print("Step 4 : Test Prediction")
    print(border)

    weather = "Sunny"
    temperature = "Cool"

    weather_value = weather_encoder.transform([weather])[0]
    temperature_value = temperature_encoder.transform([temperature])[0]

    test_data = [[weather_value, temperature_value]]

    prediction = model.predict(test_data)
    result = play_encoder.inverse_transform(prediction)

    print("Weather     :", weather)
    print("Temperature :", temperature)
    print("Prediction  :", result[0])

    # Step 5 : Accuracy
    print(border)
    print("Step 5 : Calculate Accuracy")
    print(border)

    Y_pred = model.predict(X_test)
    acc = accuracy_score(Y_test, Y_pred) * 100

    print("Actual values   :", list(Y_test))
    print("Predicted values :", list(Y_pred))
    print("Accuracy        :", acc, "%")


def main():
    MarvellousClassifier("MarvellousInfosystems_PlayPredictor.csv")


if __name__ == "__main__":
    main()
