import streamlit as st
import pandas as pd
from tensorflow.keras.models import load_model
import pickle

st.title("Passenger Survival chance in the Titanic Journey")

Pclass = st.slider("Enter the Passenger class of the user",1,3)
Sex = st.selectbox("Enter the Passenger gender",["Male","Female"])
Sibsp = st.slider("Enter the total number of passenger sibling and spouse",1,8)
Parch = st.slider("Enter the total number of passenger parents and children",0,6)
fare = st.number_input("Enter the fare of the passenger")
embarked = st.selectbox("Enter the passenger station from where they started the journey",["Cherbourg","Queenstown","Southampton"])

data = pd.DataFrame([{"Pclass":Pclass,"Sex":Sex,"SibSp":Sibsp ,"Parch": Parch,"Fare":fare,"Embarked":embarked}])

model = load_model("model.h5")

with open("label_encoder.pkl", "rb") as file:
    label = pickle.load(file)

with open("onehot_encoder.pkl", "rb") as file:
    onehot = pickle.load(file)

with open("scaler.pkl", "rb") as file:
    scaler = pickle.load(file)


data["Sex"] = data["Sex"].str.lower()
data["Sex"] = label.transform(data["Sex"])

embarked = onehot.transform(data[["Embarked"]])

embarked = pd.DataFrame(embarked,columns = onehot.get_feature_names_out())

data = pd.concat([data.drop(columns = ["Embarked"]),embarked],axis = 1)

data[["Pclass","SibSp","Parch","Fare"]] =  scaler.transform(data[["Pclass","SibSp","Parch","Fare"]])

y = model.predict(data)
y = y[0][0]

def chance(y):
    if y>0.5:
        return "The passenger will survive the journey"
    else:
        return "The passenger wont survive the journey"

if st.button("Predict Survival Chance"):
        st.write("Probabiltiy if passenger surviving is",y)
        st.write(chance(y))