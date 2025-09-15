import streamlit as st
from os import path 
import pandas as pd
import pickle
import numpy as np


st.title('flower classification app')



file_name='iris_pipeline.pkl'
with open(path.join('model',file_name),"rb") as f:
    lr_model=pickle.load(f)

sl= st.number_input('Insert sepal length')
sw= st.number_input('Insert sepal width')
pl= st.number_input('Insert petal length')
pw= st.number_input('Insert petal width')

if st.button("Predict"):
    pred = lr_model.predict(np.array([[sl, sw, pl, pw]]))

    # Map numeric label to species name
    class_names = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]
    flower_name = class_names[pred[0]]

    st.write("The flower is:", flower_name)
