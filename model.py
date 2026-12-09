import keras
from keras import layers, optimizers
import numpy as np
from includes.colours import Colours

def load_model(num_features: int, num_classes: int, learning_rate: float, other_neuron_bias: float = -10.0, has_other_class: bool = True) -> keras.Model:
    """
    Create a neural network model for intrusion detection.
    
    ARCHITECTURE depends on has_other_class:
    
    has_other_class=True (Adaptive_FedAvg):
    - Neuron 0 is ALWAYS "Other" (catches unknown traffic)
    - Neurons 1+ are for trained threat classes
    - Neuron 0 is initialised with configurable negative bias to suppress false positives
    
    has_other_class=False (confirmed-class head; also plain FedAvg):
    - No "Other" neuron; neuron 0 is an ordinary class output
    - The caller owns the class-to-neuron mapping. Under plain FedAvg every class is
      known from the start and dataset indices happen to equal neuron indices. Under
      the adaptive head confirmed classes take neurons in learning order, so
      they do not: initial classes [0, 1, 7] map to {0:0, 1:1, 7:2}. Ask
      ClientKnowledgeState, never assume the identity mapping.
    - All biases initialised to 0
    
    Args:
        num_features: Number of input features
        num_classes: Number of output neurons
        learning_rate: Learning rate for Adam optimizer
        other_neuron_bias: Bias for "Other" neuron (only used when has_other_class=True)
            - -10.0: Very suppressed, low false positives, poor rare threat detection
            - -5.0: Moderate suppression, balanced detection
            - -3.0: Less suppressed, better rare threat detection, higher false positives
        has_other_class: Whether neuron 0 is "Other" (True) or a regular class (False)
        
    Returns:
        Compiled Keras model
    """
    print(f"{Colours.YELLOW.value}Loading model with {num_features} features and {num_classes} classes with learning rate {learning_rate}{Colours.NORMAL.value}")
    
    if has_other_class:
        print(f"{Colours.CYAN.value}  ARCHITECTURE: N0=Other (bias={other_neuron_bias}), N1-N{num_classes-1}=trained classes{Colours.NORMAL.value}")
    else:
        # Says nothing about the simulation mode: this head serves both plain FedAvg and
        # the adaptive head, which grows while every neuron stays a real class.
        print(f"{Colours.CYAN.value}  ARCHITECTURE: N0-N{num_classes-1}=confirmed classes{Colours.NORMAL.value}")
    
    model = keras.Sequential([
        layers.Input(shape=(num_features, 1)),
        layers.Flatten(),
        layers.Dense(50, activation='relu'),
        layers.Dense(25, activation='relu'),
        layers.Dense(num_classes, activation='softmax', name='output_layer')
    ])
    
    # Initialise output layer biases
    output_layer = model.get_layer('output_layer')
    weights, biases = output_layer.get_weights()
    
    if has_other_class:
        # Adaptive mode: N0 (Other) gets configurable negative bias
        # This prevents the model from predicting "Other" unless truly uncertain
        # Lower (more negative) = fewer false positives but worse rare threat detection
        # Higher (less negative) = better rare threat detection but more false positives
        biases[0] = other_neuron_bias
        output_layer.set_weights([weights, biases])
        print(f"{Colours.CYAN.value}  Output layer biases initialized: N0(Other)={biases[0]:.1f}, others=0.0{Colours.NORMAL.value}")
    else:
        # No Other neuron: all biases keep the standard 0.0 initialisation.
        print(f"{Colours.CYAN.value}  Output layer biases: all neurons initialized to 0.0{Colours.NORMAL.value}")
    
    # Instantiate the optimizer with the specified learning rate
    adam_optimizer = optimizers.Adam(learning_rate=learning_rate)
    
    model.compile(optimizer=adam_optimizer, loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    return model
