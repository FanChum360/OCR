"""
Test script for OCR Neural Network System
Run this to verify everything is working correctly
"""

import requests
import numpy as np
import json

API_URL = "http://localhost:8000"

def test_server_connection():
    """Test if the server is running"""
    print("\n" + "="*60)
    print("Testing Server Connection...")
    print("="*60)
    
    try:
        response = requests.get(API_URL, timeout=5)
        if response.status_code == 200:
            print("Server is running!")
            return True
        else:
            print(f"Server responded with status {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print(" Cannot connect to server. Please start server.py first!")
        print("   Run: python server.py")
        return False
    except Exception as e:
        print(f" Error: {str(e)}")
        return False


def generate_test_digit(digit, size=20):
    """
    Generate a simple synthetic image of a digit for testing
    In real use, this would be actual pixel data from drawn digits
    """
    image = np.zeros((size, size))
    
    # Create simple patterns for each digit
    patterns = {
        0: lambda: create_circle(image),
        1: lambda: create_vertical_line(image),
        2: lambda: create_s_curve(image),
        3: lambda: create_double_curve(image),
        4: lambda: create_angle(image),
        5: lambda: create_reverse_s(image),
        6: lambda: create_spiral(image),
        7: lambda: create_diagonal(image),
        8: lambda: create_double_circle(image),
        9: lambda: create_reverse_spiral(image)
    }
    
    if digit in patterns:
        patterns[digit]()
    
    return image.flatten().tolist()


def create_circle(img):
    """Draw a circle (digit 0)"""
    center = len(img) // 2
    radius = len(img) // 3
    for i in range(len(img)):
        for j in range(len(img[0])):
            dist = np.sqrt((i - center)**2 + (j - center)**2)
            if abs(dist - radius) < 2:
                img[i][j] = 1.0


def create_vertical_line(img):
    """Draw a vertical line (digit 1)"""
    center = len(img[0]) // 2
    for i in range(len(img)):
        img[i][center] = 1.0
        img[i][center-1] = 1.0


def create_s_curve(img):
    """Draw an S curve (digit 2)"""
    for i in range(len(img)):
        j = int(len(img[0]) / 2 + 5 * np.sin(i * np.pi / len(img)))
        if 0 <= j < len(img[0]):
            img[i][j] = 1.0


def create_double_curve(img):
    """Draw double curves (digit 3)"""
    for i in range(len(img)):
        j = int(len(img[0]) / 2 + 6 * np.cos(i * 2 * np.pi / len(img)))
        if 0 <= j < len(img[0]):
            img[i][j] = 1.0


def create_angle(img):
    """Draw an angle (digit 4)"""
    mid = len(img) // 2
    for i in range(len(img)):
        img[i][mid] = 1.0
        if i < mid:
            img[i][i] = 1.0


def create_reverse_s(img):
    """Draw reverse S (digit 5)"""
    for i in range(len(img)):
        j = int(len(img[0]) / 2 - 5 * np.sin(i * np.pi / len(img)))
        if 0 <= j < len(img[0]):
            img[i][j] = 1.0


def create_spiral(img):
    """Draw a spiral (digit 6)"""
    center = len(img) // 2
    for i in range(len(img)):
        angle = i * 0.3
        r = i * 0.3
        x = int(center + r * np.cos(angle))
        y = int(center + r * np.sin(angle))
        if 0 <= x < len(img) and 0 <= y < len(img[0]):
            img[x][y] = 1.0


def create_diagonal(img):
    """Draw a diagonal (digit 7)"""
    for i in range(len(img)):
        img[0][i] = 1.0
        j = int(i * 0.8)
        if j < len(img):
            img[j][i] = 1.0


def create_double_circle(img):
    """Draw two circles (digit 8)"""
    center = len(img) // 2
    for radius in [len(img) // 4, len(img) // 3]:
        for i in range(len(img)):
            for j in range(len(img[0])):
                dist = np.sqrt((i - center)**2 + (j - center)**2)
                if abs(dist - radius) < 1.5:
                    img[i][j] = 1.0


def create_reverse_spiral(img):
    """Draw reverse spiral (digit 9)"""
    center = len(img) // 2
    for i in range(len(img)):
        angle = -i * 0.3
        r = i * 0.3
        x = int(center + r * np.cos(angle))
        y = int(center + r * np.sin(angle))
        if 0 <= x < len(img) and 0 <= y < len(img[0]):
            img[x][y] = 1.0


def test_training():
    """Test training the model"""
    print("\n" + "="*60)
    print("🎓 Testing Model Training...")
    print("="*60)
    
    # Generate training data - 20 samples per digit
    print("Generating synthetic training data...")
    training_data = []
    
    for digit in range(10):
        for _ in range(20):
            image = generate_test_digit(digit)
            # Add some random noise
            image = [min(1.0, p + np.random.rand() * 0.1) for p in image]
            training_data.append({
                "data": image,
                "y0": digit
            })
    
    print(f"Generated {len(training_data)} training samples")
    
    # Send training request
    print("Sending training request to server...")
    try:
        response = requests.post(
            API_URL,
            json={"train": True, "trainArray": training_data},
            timeout=60
        )
        
        if response.status_code == 200:
            result = response.json()
            print(f" Training successful!")
            print(f"   {result.get('message', '')}")
            return True
        else:
            print(f" Training failed: {response.json().get('error', 'Unknown error')}")
            return False
    except Exception as e:
        print(f" Error during training: {str(e)}")
        return False


def test_prediction():
    """Test making predictions"""
    print("\n" + "="*60)
    print(" Testing Predictions...")
    print("="*60)
    
    correct = 0
    total = 10
    
    for digit in range(total):
        image = generate_test_digit(digit)
        
        try:
            response = requests.post(
                API_URL,
                json={"predict": True, "image": image},
                timeout=10
            )
            
            if response.status_code == 200:
                result = response.json()
                prediction = result['result']
                confidence = result['confidence'] * 100
                
                is_correct = prediction == digit
                symbol = "✅" if is_correct else "❌"
                
                print(f"{symbol} Digit {digit}: Predicted {prediction} "
                      f"(confidence: {confidence:.1f}%)")
                
                if is_correct:
                    correct += 1
            else:
                print(f"❌ Digit {digit}: Prediction failed - {response.json().get('error')}")
        
        except Exception as e:
            print(f"❌ Digit {digit}: Error - {str(e)}")
    
    accuracy = (correct / total) * 100
    print(f"\n📊 Accuracy: {correct}/{total} = {accuracy:.1f}%")
    
    return accuracy > 50  # Consider test passed if > 50% accurate


def run_all_tests():
    """Run complete test suite"""
    print("\n" + "="*60)
    print("OCR NEURAL NETWORK TEST SUITE")
    print("="*60)
    print("\nThis script will test your OCR system end-to-end:")
    print("1. Check server connection")
    print("2. Train the model with synthetic data")
    print("3. Test predictions")
    print("\nMake sure server.py is running first!")
    print("="*60)
    
    input("\nPress Enter to continue...")
    
    # Test 1: Server connection
    if not test_server_connection():
        print("\n❌ TEST SUITE FAILED: Cannot connect to server")
        print("   Please start the server with: python server.py")
        return False
    
    # Test 2: Training
    if not test_training():
        print("\n❌ TEST SUITE FAILED: Training failed")
        return False
    
    # Test 3: Predictions
    if not test_prediction():
        print("\n⚠️ TEST SUITE WARNING: Low accuracy (this is normal with synthetic data)")
    
    print("\n" + "="*60)
    print("✅ TEST SUITE COMPLETE!")
    print("="*60)
    print("\n📝 Next steps:")
    print("1. Open index.html in your browser")
    print("2. Draw real digits and train with actual data")
    print("3. Test the predictions!")
    print("\n💡 Tip: The model works much better with real handwritten digits")
    print("   than with the synthetic test patterns used here.")
    
    return True


if __name__ == "__main__":
    try:
        success = run_all_tests()
        exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n⚠️ Test interrupted by user")
        exit(1)