# app.py
from flask import Flask, render_template, request, jsonify
from transformers import pipeline
import logging

# Configure logging to see messages in the console
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# --- Load the pre-trained sentiment analysis model ---
# This will download the model the first time it runs.
# 'sentiment-analysis' is a task, and 'distilbert-base-uncased-finetuned-sst-2-english'
# is a common, relatively small model for this task.
try:
    classifier = pipeline('sentiment-analysis', model='distilbert-base-uncased-finetuned-sst-2-english')
    logger.info("Sentiment analysis model loaded successfully.")
except Exception as e:
    logger.error(f"Error loading sentiment analysis model: {e}")
    classifier = None # Set to None if loading fails to handle gracefully

# --- Routes ---

# Route for the home page, serving the HTML form
@app.route('/')
def index():
    return render_template('index.html')

# API endpoint to perform sentiment analysis
@app.route('/analyze', methods=['POST'])
def analyze_sentiment():
    # Ensure the model is loaded before attempting analysis
    if classifier is None:
        return jsonify({'error': 'Sentiment model not loaded. Please check server logs.'}), 500

    # Get the text from the POST request (JSON body)
    data = request.get_json()
    text = data.get('text', '')

    if not text:
        return jsonify({'error': 'No text provided for analysis.'}), 400

    try:
        # Perform sentiment analysis
        # The classifier returns a list of dictionaries, e.g., [{'label': 'POSITIVE', 'score': 0.999}]
        result = classifier(text)[0]
        sentiment_label = result['label']
        sentiment_score = round(result['score'] * 100, 2) # Convert to percentage

        logger.info(f"Analyzed text: '{text[:50]}...' -> Label: {sentiment_label}, Score: {sentiment_score}%")

        return jsonify({
            'text': text,
            'sentiment': sentiment_label,
            'score': sentiment_score
        })
    except Exception as e:
        logger.error(f"Error during sentiment analysis for text: '{text[:50]}...': {e}")
        return jsonify({'error': 'An error occurred during analysis.'}), 500

# --- Run the Flask app ---
if __name__ == '__main__':
    # app.run(debug=True) is great for development as it provides
    # auto-reloading and a debugger, but set debug=False for production.
    app.run(debug=True, port=5000) # Run on port 5000 by default