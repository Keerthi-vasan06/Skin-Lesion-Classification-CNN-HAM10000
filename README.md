# 🧠 Skin Cancer Classification using Deep Learning (CNN)  
### From Machine Learning to Medical AI 🚀

> ⚡ “This project marks my transition from traditional Machine Learning models to Deep Learning in Computer Vision — solving a real-world medical problem using CNNs.”

---

## 👨‍💻 About Me

Hi, I'm **Keerthi Vasan S**  
🎓 B.Tech Information Technology  
💡 Aspiring Full Stack Developer | AI/ML Enthusiast  

🔗 LinkedIn:  
👉 https://www.linkedin.com/in/keerthi-vasan-dev/

After working on **Logistic Regression and Linear Regression models** during my Machine Learning internship, I challenged myself to step into **Deep Learning and Computer Vision** — applying neural networks to a real-world healthcare problem.

This project represents that leap.

---

# 📌 Project Overview

Skin cancer is one of the most common types of cancer worldwide. Early detection significantly increases survival rates.

This project uses **Convolutional Neural Networks (CNNs)** to classify dermatoscopic images into different types of skin lesions using the **HAM10000 dataset**.

The goal is to:
- Automate skin lesion classification
- Demonstrate deep learning proficiency
- Apply CNN architecture to medical imaging
- Showcase transition from ML → DL

---

# 📊 Dataset Information

### 📂 Dataset Used:
**HAM10000 – Human Against Machine with 10000 training images**

🔗 Kaggle Dataset Link:  
https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000

### Dataset Details:
- 10,015 dermatoscopic images
- 7 different skin lesion categories:
  - Melanocytic nevi (nv)
  - Melanoma (mel)
  - Benign keratosis-like lesions (bkl)
  - Basal cell carcinoma (bcc)
  - Actinic keratoses (akiec)
  - Vascular lesions (vasc)
  - Dermatofibroma (df)


The dataset contains 10,000+ dermatoscopic images categorized into 7 skin lesion classes:

| Code  | Lesion Type |
|--------|------------|
| akiec | Actinic keratoses & intraepithelial carcinoma |
| bcc   | Basal cell carcinoma |
| bkl   | Benign keratosis-like lesions |
| df    | Dermatofibroma |
| mel   | Melanoma |
| nv    | Melanocytic nevi |
| vasc  | Vascular lesions |

Example metadata format:

```csv
lesion_id,image_id,dx,dx_type,age,sex,localization
HAM_0000118,ISIC_0027419,bkl,histo,80.0,male,scalp
```


# 🧠 Model Architecture

This project uses a **Convolutional Neural Network (CNN)** with:

- Convolutional Layers
- ReLU Activation
- Max Pooling
- Dropout (to prevent overfitting)
- Fully Connected Dense Layers
- Softmax Output Layer

### Why CNN?

CNNs automatically:
- Extract spatial features
- Learn edge detection
- Capture texture patterns
- Improve classification accuracy on images

This was my first full implementation of a Deep Learning architecture after working with classical ML algorithms.

---

# 🛠️ Tech Stack

- Python 🐍
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Jupyter Notebook

---

# 🔬 Project Workflow

1. Data Loading
2. Data Cleaning & Label Mapping
3. Image Preprocessing & Normalization
4. Train-Test Split
5. CNN Model Building
6. Model Training
7. Performance Evaluation
8. Accuracy & Loss Visualization
9. Model Saving

---

# 📈 Results

- Successfully trained a CNN model on HAM10000 dataset
- Achieved strong classification performance
- Visualized training & validation curves
- Demonstrated understanding of:
  - Overfitting
  - Regularization
  - Model optimization
  - Deep Learning workflow

---

# 🚀 Why This Project Matters

This project represents:

✅ My transition from **Machine Learning → Deep Learning**  
✅ Hands-on experience with **medical image classification**  
✅ Strong foundation in **Neural Networks & Computer Vision**  
✅ Ability to work with **real-world datasets**  
✅ Practical implementation beyond theoretical knowledge  

---

# 💡 Key Learning Outcomes

- Difference between traditional ML and DL
- Importance of data preprocessing in vision tasks
- Hyperparameter tuning
- CNN architecture understanding
- Handling class imbalance
- Model evaluation techniques

---

# 📌 Future Improvements

- Transfer Learning (ResNet / EfficientNet)
- Data Augmentation
- Hyperparameter Optimization
- Deployment using Flask or FastAPI
- Model Explainability (Grad-CAM)

---

# 🎯 Recruiter Note

If you're looking for someone who:

✔️ Understands both ML & DL fundamentals  
✔️ Can implement end-to-end AI projects  
✔️ Has worked on medical imaging datasets  
✔️ Is passionate about continuous learning  
✔️ Is transitioning toward advanced AI systems  

Then this project demonstrates exactly that growth mindset.

I am actively building projects that bridge **Artificial Intelligence and real-world impact.**

Let’s connect 👇  
🔗 https://www.linkedin.com/in/keerthi-vasan-dev/

---

# ⭐ If you found this project useful

Give it a ⭐ on GitHub  
Connect with me on LinkedIn  
Let's collaborate on impactful AI solutions 🚀

---

© 2026 Keerthi Vasan S
