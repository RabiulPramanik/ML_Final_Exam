import gradio as gr
import pandas as pd
import pickle

# Load model
with open('gbc_model.pkl', 'rb') as file:
    model = pickle.load(file)

# Define the prediction function
def predict_failure(machine_type, air_temp, process_temp, rot_speed, torque, tool_wear):
    # Calculate Temperature_Diff from user input
    temp_diff = process_temp - air_temp
    
    # Create a DataFrame
    input_data = pd.DataFrame({
        'Type': [machine_type],
        'Air temperature [K]': [air_temp],
        'Process temperature [K]': [process_temp],
        'Rotational speed [rpm]': [rot_speed],
        'Torque [Nm]': [torque],
        'Tool wear [min]': [tool_wear],
        'Temperature_Diff': [temp_diff]
    })
    
    # Make the prediction and get the probability
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]
    
    # Format the result for the UI
    if prediction == 1:
        return f"⚠️ Warning: Machine Failure Predicted! (Confidence: {probability:.2%})"
    else:
        return f"✅ Safe: Machine is Operating Normally. (Risk: {probability:.2%})"

# Design the Gradio Web Interface
interface = gr.Interface(
    fn=predict_failure,
    inputs=[
        gr.Dropdown(choices=['L', 'M', 'H'], label="Machine Type (Low/Medium/High Quality)"),
        gr.Number(label="Air Temperature [K]", value=298.1),
        gr.Number(label="Process Temperature [K]", value=308.6),
        gr.Number(label="Rotational Speed [rpm]", value=1551),
        gr.Number(label="Torque [Nm]", value=42.8),
        gr.Number(label="Tool Wear [min]", value=0)
    ],
    outputs=gr.Text(label="Prediction Result"),
    title="Predictive Maintenance AI",
    description="Enter the sensor readings below to predict if the machine is likely to fail. The AI model analyzes temperature difference, torque, and speed to provide a real-time risk assessment.",
    theme="default"
)

# Launch the application
if __name__ == "__main__":
    interface.launch()