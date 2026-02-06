# Student Success Predictor: SQL + Deep Learning Pipeline 🎓

This project demonstrates an end-to-end Machine Learning workflow, from data engineering in SQL to predictive modeling using both traditional ML (Scikit-learn) and Deep Learning (PyTorch).

## 🚀 Key Features
* **Automated Data Seeding:** Python script to generate synthetic student datasets and store them in a local SQLite database.
* **Hybrid Modeling:** Comparison between a Random Forest Regressor and a custom-built Neural Network.
* **Inference Pipeline:** A comparison script to evaluate model performance against real database records.

## 🛠️ Tech Stack
* **Language:** Python 3.11+
* **Database:** SQLite3
* **Libraries:** * `PyTorch` (Neural Network architecture)
    * `Scikit-learn` (Random Forest & Preprocessing)
    * `Pandas` (Data manipulation)
    * `SQLAlchemy` (Database connection)

## 📁 Project Structure
```text
├── venv/                  # Virtual environment
├── student_data.db        # SQL database 
├── generate_data.py       # SQL Data Generation Script
├── train_model.py         # Scikit-learn Training Script
├── pytorch_model.py       # PyTorch Neural Network Script
└── compare_models.py      # Final Inference & Comparison Script