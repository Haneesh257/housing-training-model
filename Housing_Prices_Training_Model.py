import tensorflow as tf
import numpy as np


#Create training dataset for housing prices
def create_training_data():
    #Number of Bedrooms
    n_bedrooms = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=float)
    #price in hundreds of thousands of dollars
    price_in_hundreds_of_thousands = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5], dtype=float)
    
    return n_bedrooms, price_in_hundreds_of_thousands

#Define the features and targets
features, targets = create_training_data()
print(f"Target Shape: {targets.shape}")
print(f"Feature Shape: {features.shape}")

#Define the architecture of the model
def define_and_compile_model():
    #Use Keras Sequential API to define the model
    model = tf.keras.Sequential([
        #Define the Shape of the input layer:
        tf.keras.Input(shape=(1,)),
        #Define Density of the layers, here we have a 1D input and output so units=1
        tf.keras.layers.Dense(units=1) 
    ])
    
    #Compile the model using Stochastic Gradient Descent for Optimizer and MSE for Loss
    model.compile(optimizer="sgd", loss="mean_squared_error")
    return model

untrained_model = define_and_compile_model()
untrained_model.summary()

#Now train the model using model.fit() method
def train_model():
    #Use the create_training_data() function to get the features and the targets
    n_bedrooms, price_in_hundreds_of_thousands = create_training_data()
    
    #Use the define_and_compile_model() function to get the untrained model
    model = define_and_compile_model()
    
    #Train the model with the training data and the untrained model
    model.fit(n_bedrooms, price_in_hundreds_of_thousands, epochs=500)
    
    return model

#train the model
trained_model = train_model()

#Test Case
new_n_bedrooms = np.array([7.0])
predicted_price = trained_model.predict(new_n_bedrooms, verbose=False).item()
print(f"Your model predicted a price of {predicted_price:.2f} hundreds of thousands of dollars for a {int(new_n_bedrooms.item())} bedrooms house")