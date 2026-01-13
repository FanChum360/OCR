from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import numpy as np
import threading
from ocr import OCRNeuralNetwork

# Global model instance (persists across requests)
nn = None
nn_lock = threading.Lock()

class OCRHandler(BaseHTTPRequestHandler):
    
    def do_OPTIONS(self):
        """Handle CORS preflight requests"""
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
    
    def do_GET(self):
        """Handle GET requests - serve status page"""
        global nn
        
        status = "Model loaded " if nn is not None else "No model loaded "
        
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>OCR Neural Network Server</title>
            <style>
                body {{
                    font-family: Arial, sans-serif;
                    max-width: 800px;
                    margin: 50px auto;
                    padding: 20px;
                    background: #f5f5f5;
                }}
                .container {{
                    background: white;
                    padding: 30px;
                    border-radius: 10px;
                    box-shadow: 0 2px 10px rgba(0,0,0,0.1);
                }}
                h1 {{
                    color: #333;
                    border-bottom: 3px solid #4CAF50;
                    padding-bottom: 10px;
                }}
                .status {{
                    padding: 15px;
                    background: #e8f5e9;
                    border-left: 4px solid #4CAF50;
                    margin: 20px 0;
                }}
                .endpoint {{
                    background: #f9f9f9;
                    padding: 15px;
                    margin: 10px 0;
                    border-radius: 5px;
                    border-left: 3px solid #2196F3;
                }}
                code {{
                    background: #263238;
                    color: #aed581;
                    padding: 2px 6px;
                    border-radius: 3px;
                    font-family: 'Courier New', monospace;
                }}
                pre {{
                    background: #263238;
                    color: #aed581;
                    padding: 15px;
                    border-radius: 5px;
                    overflow-x: auto;
                }}
            </style>
        </head>
        <body>
            <div class="container">
                <h1> OCR Neural Network Server</h1>
                
                <div class="status">
                    <strong>Status:</strong> {status}
                </div>
                
                <h2> API Endpoints</h2>
                
                <div class="endpoint">
                    <h3>POST / - Train Model</h3>
                    <p>Train the neural network with labeled digit data</p>
                    <pre>{{
  "train": true,
  "trainArray": [
    {{"data": [0.1, 0.2, ...], "y0": 5}},
    {{"data": [0.3, 0.4, ...], "y0": 3}}
  ]
}}</pre>
                </div>
                
                <div class="endpoint">
                    <h3>POST / - Predict Digit</h3>
                    <p>Predict a digit from input image data</p>
                    <pre>{{
  "predict": true,
  "image": [0.1, 0.2, 0.3, ...]
}}</pre>
                </div>
                
                <h2> Usage Example (JavaScript)</h2>
                <pre>// Training
fetch('http://localhost:8000', {{
  method: 'POST',
  headers: {{'Content-Type': 'application/json'}},
  body: JSON.stringify({{
    train: true,
    trainArray: trainingData
  }})
}});

// Prediction
fetch('http://localhost:8000', {{
  method: 'POST',
  headers: {{'Content-Type': 'application/json'}},
  body: JSON.stringify({{
    predict: true,
    image: imagePixels
  }})
}})
.then(r => r.json())
.then(data => console.log('Predicted:', data.result));</pre>
            </div>
        </body>
        </html>
        """
        
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(html.encode())
    
    def do_POST(self):
        global nn
        response_code = 200
        response = {}
        
        # Read and parse JSON payload
        content_length = int(self.headers.get('Content-Length', 0))
        
        if content_length == 0:
            self.send_error(400, "Empty request body")
            return
        
        body = self.rfile.read(content_length)
        
        try:
            payload = json.loads(body)
        except json.JSONDecodeError as e:
            self.send_error(400, f"Invalid JSON: {str(e)}")
            return
        
        # Handle requests with thread safety
        try:
            with nn_lock:
                
                # TRAINING REQUEST
                if payload.get('train'):
                    train_data = payload.get('trainArray')
                    
                    if not train_data:
                        response_code = 400
                        response = {"error": "trainArray is required"}
                    else:
                        # Initialize model if needed
                        if nn is None:
                            print(" Initializing new neural network...")
                            nn = OCRNeuralNetwork(num_hidden_nodes=25)
                        
                        print(f" Training with {len(train_data)} samples...")
                        
                        # Train the model
                        nn.train(train_data, epochs=50, batch_size=32, verbose=False)
                        nn.save()
                        
                        response = {
                            "status": "success",
                            "message": "Training complete and model saved",
                            "samples_trained": len(train_data)
                        }
                        print(" Training complete")
                
                # PREDICTION REQUEST
                elif payload.get('predict'):
                    image_data = payload.get('image')
                    
                    if not image_data:
                        response_code = 400
                        response = {"error": "image data is required"}
                    else:
                        # Initialize and load model if needed
                        if nn is None:
                            print(" Loading model from disk...")
                            try:
                                nn = OCRNeuralNetwork(num_hidden_nodes=25)
                                loaded = nn.load()
                                
                                if not loaded:
                                    response_code = 400
                                    response = {
                                        "error": "No trained model found. Please train the model first."
                                    }
                                    raise ValueError("Model not loaded")
                                
                                print(" Model loaded successfully")
                            except Exception as e:
                                response_code = 500
                                response = {"error": f"Failed to load model: {str(e)}"}
                                raise
                        
                        # Make prediction
                        image = np.array(image_data, dtype=np.float64)
                        result = nn.predict(image)
                        probabilities = nn.predict_proba(image)
                        
                        response = {
                            "type": "prediction",
                            "result": int(result),
                            "confidence": float(probabilities[result]),
                            "probabilities": {
                                str(i): float(probabilities[i]) 
                                for i in range(10)
                            }
                        }
                        print(f" Prediction: {int(result)} (confidence: {probabilities[result]*100:.1f}%)")
                
                else:
                    response_code = 400
                    response = {"error": "Request must include 'train' or 'predict' field"}
        
        except Exception as e:
            if response_code == 200:
                response_code = 500
                response = {"error": f"Server error: {str(e)}"}
            print(f" Error: {str(e)}")
        
        # Send response
        self.send_response(response_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(response).encode('utf-8'))
    
    def log_message(self, format, *args):
        """Custom logging format"""
        print(f"[{self.log_date_time_string()}] {format % args}")


def run_server(host="localhost", port=8000):
    """Start the HTTP server"""
    server = HTTPServer((host, port), OCRHandler)
    
    print("\n" + "="*60)
    print(f" OCR Server running on http://{host}:{port}")
    print("="*60)
    print("\n Endpoints:")
    print(f"   GET  /  - Server status and documentation")
    print(f"   POST /  - Train or predict")
    print("\n Payload formats:")
    print(f"   Training:   {{'train': true, 'trainArray': [...]}}")
    print(f"   Prediction: {{'predict': true, 'image': [...]}}")
    print(f"\n Open http://{host}:{port} in your browser for API docs")
    print(f"\nPress Ctrl+C to stop the server\n")
    print("="*60 + "\n")
    
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n\n Server stopped by user")
    finally:
        server.server_close()
        print(" Server closed cleanly")


if __name__ == "__main__":
    run_server()