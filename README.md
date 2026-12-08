# MailGuard – Email Spam Detection System

## About the Project
MailGuard is a Machine Learning-based email spam detection system that identifies whether an email is Spam or Not Spam .

It provides a simple web interface where users can enter email content and get a prediction with confidence.

## Features
- Email Spam Detection
- Machine Learning-based prediction
- TF-IDF text feature extraction
- Prediction confidence
- Dashboard with prediction statistics
- Prediction history
- Flask-based web application

## Technologies Used
- Python
- Machine Learning
- Scikit-learn
- TF-IDF
- Flask
- HTML
- CSS
- JavaScript
- MLflow (for experiment tracking)

## Project Structure
- `app_monitor.py` – Flask application
- `mailguard_text_model.pkl` – Trained machine learning model
- `templates/` – HTML templates
- `static/` – CSS and JavaScript files
- `requirements.txt` – Project dependencies

## How It Works
1. User enters an email message.
2. The text is processed using TF-IDF.
3. The trained Machine Learning model predicts the result.
4. The system displays Spam or Not Spam with confidence.
5. The prediction is added to the history.

## Future Scope
- Improve model performance
- Add user authentication
- Enhance dashboard analytics
- Deploy the application online

## Author
Developed as a Machine Learning and MLOps project.
