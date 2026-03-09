from flask import Flask, request, jsonify
import pickle

app = Flask(__name__)

model = pickle.load(open("sales_model.pkl","rb"))

@app.route("/predict", methods=["POST"])
def predict():

    data = request.json

    price = data["price"]
    discount = data["discount"]

    prediction = model.predict([[price, discount]])

    return jsonify({
        "Predicted Sales": float(prediction[0])
    })

if __name__ == "__main__":
    app.run(debug=True)