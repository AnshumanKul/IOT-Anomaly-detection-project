import streamlit as st 
import joblib 
import pandas as pd
st.title("Industrial IOT Anomaly Predictive Maintainance Dashboard")
st.write("This application predicts machine failure using a Random Forest Model")
model = joblib.load('RandomForestModel.pkl')
st.success("Random Forest Model Loaded Succesfully")
feature_columns = joblib.load('feature_columns.pkl')
#---------------------User Inputs---------------------------------------------------
st.header("Enter Machine Parameters")
machine_type = st.selectbox(
    "Machine Type",
    ["L","M","H"]
)
air_temp = st.number_input("Air Temprature in Kelvin", value = 300)
process_temp = st.number_input("Process Temperature [K]",value=310.0)
rot_speed = st.number_input("Rotational Speed [rpm]",value=1500)
torque = st.number_input("Torque [Nm]",value=40.0)
tool_wear = st.number_input("Tool Wear [min]",value=100)

#Display current selections:
st.subheader("Current Input values")
st.write({
    "Machine Type" : machine_type,
    "Process Temprature" : process_temp,
    "Air Temprature" : air_temp,
    "Rotational Speed" : rot_speed,
    "Torque"            : torque,
    "Tool Wear and Tear" : tool_wear
    })
#Input will be normal, we need to onehotencode machine type
if machine_type == 'H':
    type_h = 1
else:
    type_h = 0
if machine_type == 'L':
    type_l = 1
else:
    type_l = 0
if machine_type == 'M':
    type_m  = 1
else:
    type_m  = 0
#Create dict for giving input 
input_data = {
    'Air temperature [K]': air_temp,
    'Process temperature [K]': process_temp,
    'Rotational speed [rpm]': rot_speed,
    'Torque [Nm]': torque,
    'Tool wear [min]': tool_wear,
    'Type_H': type_h,
    'Type_L': type_l,
    'Type_M': type_m
}
#Convert to df
ip_df = pd.DataFrame([input_data])
ip_df = ip_df[feature_columns]
st.subheader("Model input prepared")
st.dataframe(ip_df)
flag = 0

#Prediction column

if st.button("Predict Machine Failure"):
    prediction = model.predict(ip_df)[0]
    probablities = model.predict_proba(ip_df)[0]
    failure_prob = probablities[1]
    st.subheader("Result of prediction")
    if(prediction == 1):
        st.error("Machine has a high probablity of failure")
        flag = 1 
    else: 
        st.success("Machine is operating properly")
    st.write("Probablity of Machine Failing ", failure_prob)
    if(flag==1):
        st.write("Please check your machine!!")

