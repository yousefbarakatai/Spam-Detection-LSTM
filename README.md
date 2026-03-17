# 📩 Smart SMS Spam Detection System

### Powered by Deep Learning (Bi-LSTM) & Streamlit 🚀

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![Streamlit](https://img.shields.io/badge/Framework-Streamlit-red)


---

## 🧠 Key Features

✔ End-to-End NLP Pipeline (Data → Model → Deployment)
✔ Deep Learning Model (Bidirectional LSTM)
✔ Real-time Prediction using Streamlit
✔ Text Cleaning & Tokenization Pipeline
✔ Confidence Score Display
✔ Handles Edge Cases & Noisy Inputs

---

## 🧠 Model Architecture & Methodology

The core of this system is a **Bidirectional Long Short-Term Memory (Bi-LSTM)** network, which processes text in both forward and backward directions to capture full contextual meaning.

### 🔍 Pipeline Overview:

1. **Text Preprocessing**

   * Lowercasing
   * Regex Cleaning
   * Removing noise

2. **Tokenization & Padding**

   * Vocabulary Size: 10,000
   * Max Length: 100

3. **Deep Learning Model**

   * Embedding Layer (64-dim)
   * SpatialDropout1D (0.4)
   * Bidirectional LSTM (64 units)
   * Global Max Pooling
   * Dropout (0.5)
   * Dense (Sigmoid Output)

---

## 📊 Performance Metrics

| Metric               | Score  |
| :------------------- | :----- |
| **Accuracy**         | ~98.5% |
| **Precision (Spam)** | ~97%   |
| **Recall (Spam)**    | ~91%   |
| **F1-Score**         | ~94%   |

---

## ⚠️ Challenges & Limitations

* The model may struggle with **implicit spam messages** (e.g., "earn money online")
* Performance depends on dataset size and diversity
* Some predictions are influenced by keyword patterns

---

## 🚀 Future Improvements

* 🔥 Upgrade to Transformer models (BERT)
* 📈 Train on larger and more diverse datasets
* 🌐 Deploy using Docker + Cloud (AWS / GCP)
* 🧠 Add Explainability (LIME / SHAP)

---

## 🛠️ Project Structure

```text
├── data/
├── notebooks/
├── app.py
├── model.h5
├── tokenizer.pkl
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
git clone https://github.com/your-username/spam-detection-lstm.git
cd spam-detection-lstm
pip install -r requirements.txt
streamlit run app.py
```

---

## 👨‍💻 Author

**Eng. Yousef Barakat**
🔗 LinkedIn: https://www.linkedin.com/in/yousefbarakatai/
📧 Email: [ya139471@gmail.com](mailto:ya139471@gmail.com)

---
