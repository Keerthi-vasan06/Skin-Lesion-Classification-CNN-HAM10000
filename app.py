import pandas as pd
import numpy as np
from PIL import Image
import os
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical

# The lesion types present in the dataset:
# 1. Actinic keratoses and intraepithelial carcinoma (akiec) – A form of pre-cancerous skin lesion.
# 2. Basal cell carcinoma (bcc) – A common type of skin cancer that grows slowly and rarely spreads.
# 3. Benign keratosis-like lesions (bkl) – Includes seborrheic keratoses, solar lentigines, and lichen-planus-like keratoses.
# 4. Dermatofibroma (df) – A benign skin tumor, usually appearing as a small, firm bump.
# 5. Melanoma (mel) – A highly dangerous type of skin cancer that can spread to other parts of the body.
# 6. Melanocytic nevi (nv) – Common moles, which are usually harmless but need to be monitored for changes.
# 7. Vascular lesions (vasc) – Includes angiomas, angiokeratomas, pyogenic granulomas, and hemorrhages.

# Constants
SIZE = 224  # Image size
IMAGE_DIR = r'C:\Users\A C E R\Desktop\Projects\Skin_cancer_detection\skin-cancer-mnist-ham10000\HAM10000_images_part_1'  

# Load the dataset
df = pd.read_csv('HAM10000_metadata.csv')

# Handling missing values in 'path' column if any
df['path'] = df['image_id'].map(lambda x: os.path.join(IMAGE_DIR, f'{x}.jpg'))
df.dropna(subset=['path'], inplace=True)

# Function to load image and handle errors
def load_image(path):
    try:
        if path is not None and os.path.exists(path):
            return np.asarray(Image.open(path).resize((SIZE, SIZE)))
        else:
            raise ValueError("Invalid or missing path")
    except Exception as e:
        print(f"Error loading image from path {path}: {e}")
        return None

# Create a balanced dataset by undersampling or using all samples if less than 500
skin_df_balanced = df.groupby('dx').apply(lambda x: x.sample(n=min(500, len(x)), random_state=42)).reset_index(drop=True)

# Apply the image loading function to the 'path' column
skin_df_balanced['image'] = skin_df_balanced['path'].map(load_image)

# Drop rows with None values in the 'image' column (failed image loads)
skin_df_balanced = skin_df_balanced.dropna(subset=['image'])

# Check how many images loaded successfully
print(f"Loaded {skin_df_balanced['image'].notnull().sum()} images.")

# Separate features and labels
X = np.array(skin_df_balanced['image'].tolist())
y = skin_df_balanced['dx']

# Label encode the labels
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)
y = to_categorical(y)  # One-hot encode the labels

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build a simple CNN model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(SIZE, SIZE, 3)),
    MaxPooling2D((2, 2)),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(len(label_encoder.classes_), activation='softmax')
])

# Compile the model
model.compile(optimizer=Adam(), loss='categorical_crossentropy', metrics=['accuracy'])

# Train the model and store history for visualization
history = model.fit(X_train, y_train, epochs=10, batch_size=32, validation_data=(X_test, y_test))

# Evaluate the model on the test data
test_loss, test_acc = model.evaluate(X_test, y_test)
print(f'Test accuracy: {test_acc}')

# Plot training & validation accuracy and loss after training
plt.figure(figsize=(12, 5))

# Accuracy plot
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Model Accuracy')

# Loss plot
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.title('Model Loss')

plt.show()

# Visualizing the distribution of the dataset AFTER model training
plt.figure(figsize=(8, 5))
sns.countplot(x='dx', data=df)
plt.xticks(rotation=45)
plt.title('Distribution of Skin Cancer Categories')
plt.show()
