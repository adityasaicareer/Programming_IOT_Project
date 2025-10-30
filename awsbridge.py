#!/usr/bin/env python3
"""
Serial to AWS ML Bridge
Reads sensor data from Arduino via Serial
Sends to AWS ML model for prediction
Sends prediction back to Arduino
"""

import serial
import json
import time
import sys
import requests
import boto3
from datetime import datetime

# ========== CONFIGURATION ==========
SERIAL_PORT = '/dev/cu.usbmodem141011'              # Windows: COM3, COM4, etc. | Mac/Linux: /dev/ttyUSB0, /dev/ttyACM0
BAUD_RATE = 9600

# AWS Configuration
AWS_REGION = 'ap-south-1'          # Change to your AWS region
SAGEMAKER_ENDPOINT = 'fire-alarm-endpoint'  # Your SageMaker endpoint name
USE_SAGEMAKER = False             # Set True if using SageMaker, False for custom Lambda/API

# Lambda/API Gateway Configuration (if not using SageMaker)
AWS_API_ENDPOINT = 'https://vcfq1fxa4c.execute-api.ap-south-1.amazonaws.com/prod'
AWS_API_KEY = '81NpjrXpXO9YDSh8tSTGi5tFnehwsIHZ2Zpi7w11'      # Add if using API Gateway

# AWS Credentials (can also use IAM role or environment variables)
AWS_ACCESS_KEY = 'YOUR_ACCESS_KEY'
AWS_SECRET_KEY = 'YOUR_SECRET_KEY'

# ========== CONSTANTS ==========
CONFIDENCE_THRESHOLD = 0.7  # Fire alarm triggers if confidence > this

# ========== FUNCTIONS ==========

def get_aws_prediction(sensor_data):
    """
    Send sensor data to AWS ML model and get prediction
    Returns: {'fire': True/False, 'confidence': 0.95}
    """
    try:
        if USE_SAGEMAKER:
            return predict_sagemaker(sensor_data)
        else:
            return predict_api_gateway(sensor_data)
    except Exception as e:
        print(f"❌ AWS Error: {e}")
        return {'fire': False, 'confidence': 0.0}

def predict_sagemaker(sensor_data):
    """Send to SageMaker endpoint"""
    # Format data as expected by your model
    payload = {
        'instances': [[
            sensor_data['temp'],
            sensor_data['humidity'],
            sensor_data['eco2'],
            sensor_data['mq2_raw']
        ]]
    }
    
    try:
        response = sagemaker_client.invoke_endpoint(
            EndpointName=SAGEMAKER_ENDPOINT,
            ContentType='application/json',
            Body=json.dumps(payload)
        )
        
        result = json.loads(response['Body'].read().decode())
        print(f"  AWS Response: {result}")
        
        # Parse SageMaker response (adjust based on your model output)
        predictions = result.get('predictions', [[0, 1]])[0]
        fire_confidence = predictions[1]  # Confidence for class "fire"
        
        return {
            'fire': fire_confidence > CONFIDENCE_THRESHOLD,
            'confidence': fire_confidence
        }
    except Exception as e:
        print(f"  SageMaker Error: {e}")
        return {'fire': False, 'confidence': 0.0}

def predict_api_gateway(sensor_data):
    """Send to AWS Lambda via API Gateway"""
    try:
        headers = {
            'Content-Type': 'application/json'
        }
        if AWS_API_KEY:
            headers['x-api-key'] = AWS_API_KEY
        
        response = requests.post(
            AWS_API_ENDPOINT,
            json={
                'temperature': sensor_data['temp'],
                'humidity': sensor_data['humidity'],
                'eco2': sensor_data['eco2'],
                'mq2_raw': sensor_data['mq2_raw'],
                'smoke_ppm': sensor_data.get('smoke_ppm', 0),
                'timestamp': datetime.now().isoformat()
            },
            headers=headers,
            timeout=5
        )
        
        if response.status_code == 200:
            result = response.json()
            print(f"  AWS Response: {result}")
            
            # Parse API response
            prediction = result.get('prediction', 'no_fire').lower()
            confidence = result.get('confidence', 0.0)
            
            return {
                'fire': 'fire' in prediction,
                'confidence': confidence
            }
        else:
            print(f"  API Error: Status {response.status_code}")
            print(f"  Response: {response.text}")
            return {'fire': False, 'confidence': 0.0}
    except Exception as e:
        print(f"  API Error: {e}")
        return {'fire': False, 'confidence': 0.0}

def send_to_arduino(prediction):
    """Send prediction back to Arduino"""
    if prediction['fire']:
        message = f"FIRE:{prediction['confidence']:.2f}\n"
        print(f"   SENDING TO ARDUINO: NO FIRE ALERT! (Confidence: {prediction['confidence']:.2f})")
    else:
        message = f"NO_FIRE:{prediction['confidence']:.2f}\n"
        print(f"  ✓ SENDING TO ARDUINO: No fire detected (Confidence: {prediction['confidence']:.2f})")
    
    try:
        ser.write(message.encode())
        ser.flush()  # Ensure data is sent immediately
    except Exception as e:
        print(f"  ERROR: Cannot send to Arduino: {e}")

def check_serial_ports():
    """Helper function to list available serial ports"""
    import serial.tools.list_ports
    ports = serial.tools.list_ports.comports()
    available_ports = [port.device for port in ports]
    return available_ports

# ========== INITIALIZE ==========
try:
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
    print(f"✓ Connected to Arduino on {SERIAL_PORT}")
    time.sleep(2)  # Wait for Arduino to initialize
except Exception as e:
    print(f"❌ ERROR: Cannot connect to Arduino on {SERIAL_PORT}")
    try:
        available_ports = check_serial_ports()
        if available_ports:
            print(f"   Available ports: {', '.join(available_ports)}")
        else:
            print("   No serial ports found")
    except:
        print("   Common ports: COM3, COM4, /dev/ttyUSB0, /dev/ttyACM0")
    print(f"   Error: {e}")
    sys.exit(1)

# Initialize AWS SageMaker client if enabled
if USE_SAGEMAKER:
    try:
        sagemaker_client = boto3.client(
            'sagemaker-runtime',
            region_name=AWS_REGION,
            aws_access_key_id=AWS_ACCESS_KEY,
            aws_secret_access_key=AWS_SECRET_KEY
        )
        print(f"✓ Connected to AWS SageMaker: {SAGEMAKER_ENDPOINT}")
    except Exception as e:
        print(f"❌ ERROR: Cannot connect to AWS: {e}")
        sys.exit(1)

print("=" * 60)
print("SERIAL-TO-AWS ML BRIDGE RUNNING")
print("=" * 60)
print(f"Reading from Arduino every 5 seconds...")
print("Press Ctrl+C to stop\n")

# ========== MAIN LOOP ==========
try:
    buffer = ""  # Buffer for incomplete JSON data
    
    while True:
        if ser.in_waiting > 0:
            try:
                # Read available data
                new_data = ser.read(ser.in_waiting).decode('utf-8', errors='ignore')
                buffer += new_data
                
                # Process complete lines
                while '\n' in buffer:
                    line, buffer = buffer.split('\n', 1)
                    line = line.strip()
                    
                    if not line:
                        continue
                    
                    # Skip debug/info messages, only process JSON data
                    if line.startswith('{') and line.endswith('}'):
                        try:
                            data = json.loads(line)
                            print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Received from Arduino:")
                            print(f"  Temperature: {data.get('temp', 'N/A')}°C")
                            print(f"  Humidity: {data.get('humidity', 'N/A')}%")
                            print(f"  eCO2: {data.get('eco2', 'N/A')} ppm")
                            print(f"  MQ135 Raw: {data.get('mq2_raw', 'N/A')}")
                            
                            # Fixed the incomplete if statement here
                      
                            
                            # Send to AWS for prediction
                            prediction = get_aws_prediction(data)
                            
                            # Send prediction back to Arduino
                            send_to_arduino(prediction)
                            
                        except json.JSONDecodeError as e:
                            print(f"ERROR: Invalid JSON: {line}")
                            print(f"JSON Error: {e}")
                    else:
                        # Print debug messages from Arduino
                        if line and not line.startswith('['):
                            print(f"Arduino: {line}")
            except UnicodeDecodeError as e:
                print(f"WARNING: Unicode decode error: {e}")
            except serial.SerialException as e:
                print(f"❌ Serial Error: {e}")
                print("Attempting to reconnect...")
                try:
                    ser.close()
                    time.sleep(1)
                    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
                    print("✓ Reconnected to Arduino")
                except:
                    print("❌ Failed to reconnect. Exiting...")
                    break
        
        time.sleep(0.1)

except KeyboardInterrupt:
    print("\n\n✓ Shutting down...")
    try:
        ser.close()
        print("Connection closed")
    except:
        pass
    sys.exit(0)
except Exception as e:
    print(f"\n❌ ERROR: {e}")
    try:
        ser.close()
    except:
        pass
    sys.exit(1)
