# 🤖 Handwritten Digit Recognition OCR System
A Python-based OCR system that recognizes handwritten digits (0-9) using a custom neural network built from scratch. This project combines a lightweight neural network with an interactive web interface and a REST API for predictions and training.

### Project Overview
This system allows users to draw digits on a web canvas, add training samples, and train a neural network for handwritten digit recognition. It works offline, is lightweight, and can be integrated into Python projects or web-based applications for real-time predictions.

### Key Features
 - Custom Neural Network built with NumPy
 - Interactive Web Interface for drawing and testing digits
 - Training Capability to add custom samples
 - REST API for programmatic access
 - Real-Time Predictions with confidence scores
 - Model Persistence to save/load trained models
 - Probability Distribution to see confidence across all digits

### Tools & Libraries
 - Python 3.7+
 - NumPy – neural network computations
 - Standard libraries: os, json, pickle, http.server
 - Optional: requests (for REST API testing)

### Methodology
 1. Image Preprocessing – Resize user-drawn images to 20x20 pixels, normalize to [0,1]
 2. Forward Propagation – Input → Hidden Layer → Output Layer → Softmax probabilities
 3. Training (Backpropagation) – Compute loss, propagate error, update weights
 4. Prediction – Output digit with highest probability, along with confidence

### Example Workflow
 1. Start the server:
python server.py
 2. Open index.html in a browser
 3. Draw a digit (0-9) and click Predict
 4. Add samples to the training set and train the network
 5. Use REST API for programmatic training and prediction

### Example API Usage
#### Predict a Digit
#### Request:
<img width="643" height="181" alt="Screenshot 2026-01-13 at 4 49 38 PM" src="https://github.com/user-attachments/assets/bd062408-6d56-4ad0-89c0-f067850bee51" />

#### Response:
<img width="618" height="294" alt="Screenshot 2026-01-13 at 4 50 21 PM" src="https://github.com/user-attachments/assets/b8982c89-735d-4898-918f-6f8a17c02c51" />

### How to Run
 1. Clone the repository:
git clone https://github.com/FanChum360/OCR.git
cd OCR
 2. Install dependencies:
pip install numpy requests
 3. Start the server:
python server.py
 4. Open index.html to draw digits or use the REST API
 5. (Optional) Run tests:
python test_ocr.py
### Outcomes
 - Recognize handwritten digits (0-9) in real-time
 - Train a custom neural network with user samples
 - Save and reload trained models
 - Integrate predictions into other Python or web applications
### License
This project is open-source and available under the MIT License.
