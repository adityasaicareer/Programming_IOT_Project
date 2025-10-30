import json
import joblib
import numpy as np
import os
from pathlib import Path

# Load model (downloaded during Lambda initialization)
MODEL_PATH = '/tmp/fire_alarm_model_lightgbm.pkl'

# Download model from S3 if not present
if not os.path.exists(MODEL_PATH):
    import boto3
    s3 = boto3.client('s3')
    s3.download_file('fire-detection-models-yourname', 
                     'fire_alarm_model_lightgbm.pkl', 
                     MODEL_PATH)

model = joblib.load(MODEL_PATH)

def lambda_handler(event, context):
    """
    Handler for Lambda function
    Expects JSON input with temperature, humidity, eco2
    """
    try:
        # Parse input
        body = json.loads(event['body']) if isinstance(event.get('body'), str) else event
        
        temperature = float(body.get('temperature', 25))
        humidity = float(body.get('humidity', 50))
        eco2 = float(body.get('eco2', 400))
        
        # Prepare features (must match training order)
        features = np.array([[temperature, humidity, eco2]])
        
        # Make prediction
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0]
        
        # Return result
        response = {
            'statusCode': 200,
            'body': json.dumps({
                'prediction': 'fire' if prediction == 1 else 'no_fire',
                'confidence': float(probability[1]) if prediction == 1 else float(probability[0]),
                'temperature': temperature,
                'humidity': humidity,
                'eco2': eco2,
                'timestamp': str(context.aws_request_id)
            })
        }
        
        return response
        
    except Exception as e:
        return {
            'statusCode': 400,
            'body': json.dumps({'error': str(e)})
        }