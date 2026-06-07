import pandas as pd
import  matplotlib.pyplot as plt
import seaborn as sns

#Loading the dataset
df = pd.read_csv("dataset/tested.csv")

#Data processing for NAN vlaues, missing values

df.isnull().sum().sort_values(ascending=False)
df.drop(columns="Cabin", inplace=True)
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df["Fare"] = df["Fare"].fillna(df["Fare"].median())
print(df.groupby("Survived")["Age"].mean())

#Data visualization
plt.figure(figsize=(8,5))

sns.histplot(
    data=df,
    x="Age",
    hue="Survived",
    kde=True,
    bins=30
)

plt.title("Age Distribution by Survival")

plt.savefig("visuals/survival_by_Age.png")

plt.show()

df.to_csv("cleaned_titanic.csv", index=False)