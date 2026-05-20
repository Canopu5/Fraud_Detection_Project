import streamlit as st
import pandas as pd
import joblib

# Here we import the necessary libraries: streamlit for creating the web app, pandas for handling data, and joblib for loading the trained model.

model = joblib.load("fraud_detection_model.pkl")  # Load the trained model from the file

# We load the trained model from the file "fraud_detection_model.pkl" using joblib. This allows us to use the model for making predictions on new transaction data entered by the user.

st.title("Fraud Detection Prediction App")

st.markdown(" Please enter the transaction details and use the predict button to predict whether it is fraudulent or not.")

st.divider()

# We create a simple user interface using Streamlit to allow users to input transaction details. The user can select the transaction type from a dropdown menu and enter numerical values for the amount, old balance of the sender, new balance of the sender, old balance of the receiver, and new balance of the receiver.

transaction_type = st.selectbox("Transaction Type", ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CREDIT"])
amount = st.number_input("Amount", min_value=0.0, value = 1000.0)
oldbalanceOrg = st.number_input("Old Balance (Sender)", min_value=0.0, value = 10000.0)
newbalanceOrig = st.number_input("New Balance (Sender)", min_value=0.0, value = 9000.0)
oldbalanceDest = st.number_input("Old Balance (Receiver)", min_value=0.0, value = 10000.0)
newbalanceDest = st.number_input("New Balance (Receiver)", min_value=0.0, value = 10000.0)

# We create a button that, when clicked, will take the input data, format it into a DataFrame, and use the loaded model to make a prediction. The prediction result is then displayed to the user, indicating whether the transaction is predicted to be fraudulent or legitimate.

if st.button("Predict"):
    input_data = pd.DataFrame({
        "type": [transaction_type],
        "amount": [amount],
        "oldbalanceOrg": [oldbalanceOrg],
        "newbalanceOrig": [newbalanceOrig],
        "oldbalanceDest": [oldbalanceDest],
        "newbalanceDest": [newbalanceDest]
    })                                        
    
    # We create a DataFrame from the user input to match the format expected by the model for making predictions.
    
    prediction = model.predict(input_data)[0]  # Get the prediction for the input data

    st.subheader(f"Prediction Result :'{int(prediction)}'")

    # We display the prediction result to the user. If the prediction is 1, it indicates that the transaction is predicted to be fraudulent, and we show an error message. If the prediction is 0, it indicates that the transaction is predicted to be legitimate, and we show a success message.
    
    if prediction == 1:
        st.error("The transaction is predicted to be fraudulent.")
    else:
        st.success("The transaction is predicted to be legitimate.")


# This code creates a simple Streamlit app that allows users to input transaction details and get a prediction on whether the transaction is fraudulent or not using the trained model. The app provides an interactive interface for users to test different transaction scenarios.
