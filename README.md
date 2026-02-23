# 💳 Fraud Transaction Detection System

## 📌 Project Overview
With the rapid growth of digital payments, detecting fraudulent transactions has become a critical challenge.  
This project implements a **machine learning–based fraud detection system** that identifies suspicious financial transactions using transaction behavior, balance inconsistencies, and transaction types.

The system is designed to be:
- Accurate
- Scalable
- Explainable
- Demo-ready using a Streamlit web interface

---

## 🎯 Objectives
- Detect fraudulent transactions effectively
- Handle highly imbalanced datasets
- Reduce false negatives (missed fraud cases)
- Provide interpretable predictions
- Offer an interactive UI for real-time fraud detection

---

## 🧠 Dataset
**PaySim – Mobile Money Fraud Dataset**

- Simulated real-world mobile money transactions
- Highly imbalanced dataset (fraud < 1%)
- Key features:
  - Transaction step
  - Transaction amount
  - Sender and receiver balances
  - Transaction type

### 🔹 Dataset Handling
- Original dataset size: **6.3 million rows**
- Used **stratified sampling** to select **100,000 rows**
- Preserved original fraud-to-non-fraud ratio to maintain realism

---

## 🏗️ Project Structure

```
Fraud_detect/
│
├── data/
│   └── paysim.csv
│
├── notebooks/
│   └── fraud_detection_reference.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── train_model.py
│   ├── evaluate.py
│   └── predict.py
│
├── app/
│   └── app.py
│
├── models/
│   ├── fraud_model.pkl
│   ├── scaler.pkl
│   └── feature_names.pkl
│
├── requirements.txt
└── README.md
```



---

## ⚙️ Methodology

### 1️⃣ Data Preprocessing
- Stratified sampling to reduce dataset size
- Removal of non-informative ID columns
- One-hot encoding of transaction types
- Feature scaling using `StandardScaler`

### 2️⃣ Class Imbalance Handling
- Applied **SMOTE (Synthetic Minority Oversampling Technique)**
- Prevents model bias toward majority (non-fraud) class

### 3️⃣ Model Training
- Logistic Regression (baseline)
- **Random Forest (final selected model)**

> Support Vector Machine (SVM) was evaluated but excluded due to high computational cost on large datasets.

### 4️⃣ Model Evaluation
- Precision
- Recall
- F1-score
- AUC-ROC
- Confusion Matrix

---

## 📊 Visualizations (Notebook)
- Class imbalance distribution
- Fraud occurrence by transaction type
- Transaction amount comparison (fraud vs normal)
- Balance inconsistency analysis
- Feature importance using Random Forest

---

## 🖥️ Streamlit Web Application

### Key Features
- Real-time fraud prediction
- Fraud probability and confidence bar
- Risk score (0–100)
- Threshold slider for sensitivity control
- Balance validation warnings
- Rule-based explainability (key fraud indicators)

### UI Highlights
- Clean and modern interface
- Demo-ready for reviews and presentations
- Focus on interpretability and trust

---

## ▶️ How to Run the Project

### 1️⃣ Navigate to Project Directory
```bash
cd Fraud_detect
```

### 2️⃣ Create and Activate Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate  # On Windows
# source venv/bin/activate  # On Linux/Mac
```

### 3️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

### 4️⃣ Train the Model
```bash
python src/train_model.py
```

### 5️⃣ Evaluate the Model (Optional)
```bash
python src/evaluate.py
```

### 6️⃣ Run Streamlit Application
```bash
streamlit run app/app.py
```

Open the browser at: http://localhost:8501

## 🧪 Notebook Usage

The Jupyter Notebook (`notebooks/fraud_detection_reference.ipynb`) is used for:

- Exploratory Data Analysis (EDA)
- Feature understanding
- Visualization
- Model comparison
- Screenshots for reports and viva

**Note:** The notebook is not required to run the application.

## 🧠 Key Learnings

- Fraud detection requires recall-focused evaluation
- Class imbalance must be handled explicitly
- Random Forest performs well on tabular fraud data
- Explainability improves trust in ML systems
- UI + ML integration adds real-world value

## 🧑‍🎓 Viva-Ready Summary

This project uses **machine learning with imbalance handling** and **interpretable features** to detect fraudulent transactions and provides a **real-time, user-friendly interface** for practical evaluation.

**Key Highlights:**
- ✅ Handles severe class imbalance using SMOTE
- ✅ Achieves high recall to minimize missed fraud cases
- ✅ Provides explainable predictions for trust and transparency
- ✅ Features an interactive Streamlit web application
- ✅ Production-ready with saved model artifacts

## 🚀 Future Enhancements

- 🔍 **SHAP-based explainability** for detailed feature attribution
- 🔄 **Model retraining** using logged predictions
- ⚡ **XGBoost / LightGBM** integration for improved performance
- ☁️ **Cloud deployment** (AWS, Azure, or GCP)
- 📊 **Role-based dashboards** for analysts and administrators

## 👨‍💻 Author

**Fraud Transaction Detection System**  
Department of Artificial Intelligence & Data Science

---

## 📄 License

This project is developed for educational and research purposes.

---

## 🤝 Acknowledgments

- PaySim dataset for providing realistic transaction data
- scikit-learn and imbalanced-learn communities
- Streamlit for the web application framework

---

**⭐ If you find this project helpful, please consider giving it a star!**
