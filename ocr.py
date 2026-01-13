import numpy as np
import pickle
import json
from pathlib import Path


class OCRNeuralNetwork:
    """
    A simple feedforward neural network for OCR digit recognition (0-9)
    Architecture: Input Layer -> Hidden Layer -> Output Layer
    """
    
    def __init__(self, num_hidden_nodes=20, input_size=400, output_size=10):
        """
        Initialize the neural network
        
        Args:
            num_hidden_nodes: Number of neurons in hidden layer
            input_size: Size of input (e.g., 20x20 = 400 pixels)
            output_size: Number of output classes (10 digits: 0-9)
        """
        self.num_hidden = num_hidden_nodes
        self.input_size = input_size
        self.output_size = output_size
        
        # Initialize weights randomly with small values
        # Weights from input to hidden layer
        self.weights_input_hidden = np.random.randn(self.input_size, self.num_hidden) * 0.5
        
        # Weights from hidden to output layer
        self.weights_hidden_output = np.random.randn(self.num_hidden, self.output_size) * 0.5
        
        # Bias terms
        self.bias_hidden = np.zeros((1, self.num_hidden))
        self.bias_output = np.zeros((1, self.output_size))
        
        # Learning rate
        self.learning_rate = 0.1
        
        print(f"✅ Neural Network initialized:")
        print(f"   Input nodes: {self.input_size}")
        print(f"   Hidden nodes: {self.num_hidden}")
        print(f"   Output nodes: {self.output_size}")
    
    def sigmoid(self, x):
        """Sigmoid activation function"""
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))  # Clip to prevent overflow
    
    def sigmoid_derivative(self, x):
        """Derivative of sigmoid function"""
        return x * (1 - x)
    
    def softmax(self, x):
        """Softmax activation for output layer"""
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)
    
    def forward_propagation(self, X):
        """
        Forward pass through the network
        
        Args:
            X: Input data (batch_size, input_size)
        
        Returns:
            tuple: (hidden_output, final_output)
        """
        # Input to hidden layer
        hidden_input = np.dot(X, self.weights_input_hidden) + self.bias_hidden
        hidden_output = self.sigmoid(hidden_input)
        
        # Hidden to output layer
        output_input = np.dot(hidden_output, self.weights_hidden_output) + self.bias_output
        final_output = self.softmax(output_input)
        
        return hidden_output, final_output
    
    def backward_propagation(self, X, y, hidden_output, final_output):
        """
        Backward pass - calculate gradients and update weights
        
        Args:
            X: Input data
            y: True labels (one-hot encoded)
            hidden_output: Output from hidden layer
            final_output: Output from output layer
        """
        m = X.shape[0]  # Number of samples
        
        # Calculate output layer error
        output_error = final_output - y
        
        # Calculate hidden layer error
        hidden_error = np.dot(output_error, self.weights_hidden_output.T) * \
                       self.sigmoid_derivative(hidden_output)
        
        # Update weights and biases
        self.weights_hidden_output -= self.learning_rate * \
                                      np.dot(hidden_output.T, output_error) / m
        self.bias_output -= self.learning_rate * np.sum(output_error, axis=0, keepdims=True) / m
        
        self.weights_input_hidden -= self.learning_rate * \
                                     np.dot(X.T, hidden_error) / m
        self.bias_hidden -= self.learning_rate * np.sum(hidden_error, axis=0, keepdims=True) / m
    
    def train(self, training_data, epochs=100, batch_size=32, verbose=True):
        """
        Train the neural network
        
        Args:
            training_data: List of dicts with 'data' and 'y0' (label) keys
            epochs: Number of training iterations
            batch_size: Size of mini-batches
            verbose: Print training progress
        """
        # Prepare training data
        X_train = []
        y_train = []
        
        for sample in training_data:
            X_train.append(sample['data'])
            y_train.append(sample['y0'])
        
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        
        # Normalize input data to [0, 1]
        if X_train.max() > 1.0:
            X_train = X_train / 255.0
        
        # One-hot encode labels
        y_train_onehot = np.zeros((len(y_train), self.output_size))
        y_train_onehot[np.arange(len(y_train)), y_train] = 1
        
        n_samples = X_train.shape[0]
        
        if verbose:
            print(f"\n🎓 Training on {n_samples} samples for {epochs} epochs...")
        
        for epoch in range(epochs):
            # Shuffle data
            indices = np.random.permutation(n_samples)
            X_shuffled = X_train[indices]
            y_shuffled = y_train_onehot[indices]
            
            total_loss = 0
            
            # Mini-batch training
            for i in range(0, n_samples, batch_size):
                X_batch = X_shuffled[i:i+batch_size]
                y_batch = y_shuffled[i:i+batch_size]
                
                # Forward pass
                hidden_output, final_output = self.forward_propagation(X_batch)
                
                # Calculate loss (cross-entropy)
                loss = -np.mean(np.sum(y_batch * np.log(final_output + 1e-8), axis=1))
                total_loss += loss
                
                # Backward pass
                self.backward_propagation(X_batch, y_batch, hidden_output, final_output)
            
            # Print progress
            if verbose and (epoch + 1) % 10 == 0:
                avg_loss = total_loss / (n_samples // batch_size)
                print(f"   Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}")
        
        if verbose:
            print("Training complete!")
    
    def predict(self, X):
        """
        Predict the class for input data
        
        Args:
            X: Input data (single sample or array)
        
        Returns:
            int: Predicted digit (0-9)
        """
        # Ensure X is 2D array
        if isinstance(X, list):
            X = np.array(X)
        
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        # Normalize if needed
        if X.max() > 1.0:
            X = X / 255.0
        
        # Forward pass
        _, output = self.forward_propagation(X)
        
        # Return class with highest probability
        prediction = np.argmax(output, axis=1)[0]
        
        return int(prediction)
    
    def predict_proba(self, X):
        """
        Get prediction probabilities for all classes
        
        Args:
            X: Input data
        
        Returns:
            array: Probability distribution over classes
        """
        if isinstance(X, list):
            X = np.array(X)
        
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        if X.max() > 1.0:
            X = X / 255.0
        
        _, output = self.forward_propagation(X)
        return output[0]
    
    def evaluate(self, test_data):
        """
        Evaluate model accuracy on test data
        
        Args:
            test_data: List of dicts with 'data' and 'y0' keys
        
        Returns:
            float: Accuracy percentage
        """
        correct = 0
        total = len(test_data)
        
        for sample in test_data:
            prediction = self.predict(sample['data'])
            if prediction == sample['y0']:
                correct += 1
        
        accuracy = (correct / total) * 100
        print(f"Accuracy: {correct}/{total} = {accuracy:.2f}%")
        
        return accuracy
    
    def save(self, filename='ocr_model.pkl'):
        """Save the trained model to disk"""
        model_data = {
            'weights_input_hidden': self.weights_input_hidden,
            'weights_hidden_output': self.weights_hidden_output,
            'bias_hidden': self.bias_hidden,
            'bias_output': self.bias_output,
            'num_hidden': self.num_hidden,
            'input_size': self.input_size,
            'output_size': self.output_size,
            'learning_rate': self.learning_rate
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Model saved to {filename}")
    
    def load(self, filename='ocr_model.pkl'):
        """Load a trained model from disk"""
        try:
            with open(filename, 'rb') as f:
                model_data = pickle.load(f)
            
            self.weights_input_hidden = model_data['weights_input_hidden']
            self.weights_hidden_output = model_data['weights_hidden_output']
            self.bias_hidden = model_data['bias_hidden']
            self.bias_output = model_data['bias_output']
            self.num_hidden = model_data['num_hidden']
            self.input_size = model_data['input_size']
            self.output_size = model_data['output_size']
            self.learning_rate = model_data['learning_rate']
            
            print(f"Model loaded from {filename}")
            return True
        
        except FileNotFoundError:
            print(f"Model file '{filename}' not found")
            return False
        except Exception as e:
            print(f"Error loading model: {str(e)}")
            return False


# ============================================================================
# Example Usage and Testing
# ============================================================================

def generate_sample_data(n_samples=100):
    """
    Generate simple synthetic training data for testing
    Each digit is represented as a 20x20 pixel grid (400 features)
    """
    print(f"\n🔧 Generating {n_samples} synthetic samples...")
    
    data = []
    
    for _ in range(n_samples):
        # Random digit 0-9
        digit = np.random.randint(0, 10)
        
        # Create simple pattern (in real use, this would be actual image data)
        pattern = np.random.rand(400) * 0.3  # Base noise
        
        # Add digit-specific pattern
        pattern[digit*40:(digit+1)*40] += 0.7  # Simple feature
        
        data.append({
            'data': pattern.tolist(),
            'y0': digit
        })
    
    return data


def main():
    """Main function demonstrating the OCR system"""
    
    print("="*60)
    print("   HANDWRITTEN DIGIT RECOGNITION - OCR NEURAL NETWORK")
    print("="*60)
    
    # Generate training data (in real use, load from dataset like MNIST)
    training_data = generate_sample_data(500)
    test_data = generate_sample_data(100)
    
    # Create neural network
    nn = OCRNeuralNetwork(num_hidden_nodes=25, input_size=400, output_size=10)
    
    # Train the network
    nn.train(training_data, epochs=50, batch_size=32)
    
    # Evaluate on test data
    accuracy = nn.evaluate(test_data)
    
    # Save the model
    nn.save('ocr_model.pkl')
    
    # Test single prediction
    print("\n Testing single prediction:")
    test_sample = test_data[0]
    prediction = nn.predict(test_sample['data'])
    actual = test_sample['y0']
    proba = nn.predict_proba(test_sample['data'])
    
    print(f"   Predicted: {prediction}")
    print(f"   Actual: {actual}")
    print(f"   Confidence: {proba[prediction]*100:.1f}%")
    print(f"   Result: {'Correct' if prediction == actual else 'Wrong'}")
    
    # Load model test
    print("\n Testing model persistence:")
    new_nn = OCRNeuralNetwork(num_hidden_nodes=25)
    new_nn.load('ocr_model.pkl')
    
    print("\n" + "="*60)
    print("   Training complete! Use server.py to run the web server")
    print("="*60)


if __name__ == "__main__":
    main()