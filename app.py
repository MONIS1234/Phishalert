from flask import Flask, request, render_template
import numpy as np
import pandas as pd
from sklearn import metrics 
import warnings
import pickle
warnings.filterwarnings('ignore')
from feature import FeatureExtraction

# Load the model
with open(r"C:\Users\monis_bfv4s0d\OneDrive\Desktop\jupyter\model.pkl", "rb") as file:
    gbc = pickle.load(file)

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        # Get URL from the form
        url = request.form["url"]
        
        # Extract features from URL
        obj = FeatureExtraction(url)
        x = np.array(obj.getFeaturesList()).reshape(1, 30) 

        # Predict phishing probability
        y_pred = gbc.predict(x)[0]
        y_pro = gbc.predict_proba(x)[0]
        y_pro_phishing, y_pro_non_phishing = y_pro[0], y_pro[1]

        # Format the result message
        pred = "It is {0:.2f}% safe to go.".format(y_pro_non_phishing * 100) if y_pred == 1 else "It is {0:.2f}% likely to be phishing.".format(y_pro_phishing * 100)

        # Render template with predictions
        return render_template("index.html", xx=round(y_pro_non_phishing, 2), url=url, pred=pred)
    
    # Default rendering on GET request
    return render_template("index.html", xx=-1)

if __name__ == "__main__":
    app.run(debug=True)