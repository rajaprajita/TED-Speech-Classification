
# 🎤 TED Speech Classification System

An NLP-based Machine Learning project that automatically classifies TED-style speech transcripts into predefined categories using Natural Language Processing and Support Vector Machine (SVM).

## 📌 Project Overview

The **TED Speech Classification System** analyzes speech transcripts and predicts their most relevant category using machine learning techniques.

The project explores text preprocessing, feature extraction, model training, evaluation, and prediction through an interactive Streamlit application.

## 🎯 Project Objectives

- Prepare and clean TED-style speech transcript data.
- Perform Natural Language Processing (NLP) preprocessing.
- Convert textual data into numerical features using TF-IDF.
- Train and compare multiple machine learning classifiers.
- Evaluate model performance using classification metrics.
- Develop an interactive application for text classification.

## 🏷️ Classification Categories

The system classifies speeches into six categories:

1. Business
2. Education
3. Environment
4. Health
5. Psychology
6. Technology

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Scikit-learn | Machine Learning |
| NLTK | Text preprocessing |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| TF-IDF | Text feature extraction |
| Streamlit | Interactive web application |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Joblib | Saving and loading trained models |

## ⚙️ Project Workflow

1. **Data Preparation:** Collect and organize TED-style speech transcripts.
2. **Text Preprocessing:** Clean and prepare textual data.
3. **Feature Extraction:** Apply TF-IDF vectorization.
4. **Model Training:** Train Logistic Regression, Naive Bayes, and SVM classifiers.
5. **Model Evaluation:** Compare models using accuracy, precision, recall, and F1-score.
6. **Model Selection:** Save the selected SVM classification pipeline.
7. **Prediction:** Use the trained model through an interactive Streamlit application.

## 🤖 Machine Learning Models

The project explores three classification algorithms:

- Logistic Regression
- Multinomial Naive Bayes
- Support Vector Machine (SVM)

The selected model is a **Linear Support Vector Machine (SVM)** combined with a TF-IDF vectorizer.

The trained pipeline is saved using Joblib:

`models/ted_speech_svm_pipeline.joblib`

## 📂 Project Structure

```text
TED-Speech-Classification/
│
├── app/
│   └── app.py
│
├── data/
│   └── processed/
│       ├── ted_speeches_preprocessed.csv
│       └── ted_speeches_cleaned.csv
│
├── models/
│   └── ted_speech_svm_pipeline.joblib
│
├── notebooks/
│   └── 01_exploratory_data_analysis.ipynb
│
├── src/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/rajaprajita/TED-Speech-Classification.git
```

### 2. Navigate to the project directory

```bash
cd TED-Speech-Classification
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit application

```bash
streamlit run app/app.py
```

## 📊 Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Cross-validation

The initial evaluation indicated that further improvements are needed to achieve reliable classification performance.

**Dataset Note:** The current dataset contains 60 synthetic TED-style speech samples. Therefore, the model's performance should not be interpreted as evidence of accuracy on real-world TED transcripts.

## 🔮 Future Improvements

- Expand the dataset using properly licensed real-world speech transcripts.
- Increase the number of training samples.
- Improve classification accuracy through feature engineering and hyperparameter tuning.
- Explore advanced NLP techniques and transformer-based models.
- Improve model generalization using unseen real-world data.
- Deploy the application publicly.

## 👩‍💻 Author

**Aprajita Raj**

Computer Science & Engineering (Data Science) Student  
KIIT University

- GitHub: [@rajaprajita](https://github.com/rajaprajita)

---

⭐ If you find this project interesting, feel free to explore the repository!

**Project Status:** 🚧 Work in Progress

The core classification pipeline and interactive Streamlit application have been developed. However, the project is still under improvement due to the limited size of the current synthetic dataset and the need for better model performance.
