from copy import deepcopy
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

SEEDED_USERS = {
    "1": {"id": "1", "first_name": "Ava", "user_group": 11},
    "2": {"id": "2", "first_name": "Ben", "user_group": 22},
    "3": {"id": "3", "first_name": "Chloe", "user_group": 33},
    "4": {"id": "4", "first_name": "Diego", "user_group": 44},
    "5": {"id": "5", "first_name": "Ella", "user_group": 55},
}

MODEL_PATH = Path(__file__).resolve().parent / "src" / "random_forest_model.pkl"
PREDICTION_COLUMNS = [
    "city",
    "province",
    "latitude",
    "longitude",
    "lease_term",
    "type",
    "beds",
    "baths",
    "sq_feet",
    "furnishing",
    "smoking",
    "cats",
    "dogs",
]

app = Flask(__name__)
# For this lab, allow cross-origin requests from the React dev server.
# This broad setup keeps local development simple and is not standard
# production practice.
CORS(app)
users = deepcopy(SEEDED_USERS)

# GET /users

@app.route("/users", methods=["GET"])
def get_users():
    return jsonify(list(users.values())), 200

# POST /users

@app.route("/users", methods=["POST"])
def create_user():
    data = request.get_json()

    # Check required fields exist and are not empty
    if not data or not data.get("id") or not data.get("first_name") or not data.get("user_group"):
        return jsonify({"message": "Missing id, first_name, or user_group."}), 400

    user_id = str(data["id"])
    if user_id in users:
        return jsonify({"message": f"User {user_id} already exists."}), 409

    users[user_id] = {
        "id": user_id,
        "first_name": data["first_name"],
        "user_group": data["user_group"],
    }

    return jsonify({**users[user_id], "message": f"Created user {user_id}."}), 201



# PUT /users/<user_id>

@app.route("/users/<user_id>", methods=["PUT"])
def update_user(user_id):
    if user_id not in users:
        return jsonify({"message": f"User {user_id} was not found."}), 404

    data = request.get_json()
    if not data or not data.get("first_name") or not data.get("user_group"):
        return jsonify({"message": "Invalid input data."}), 400

    users[user_id].update({
        "first_name": data["first_name"],
        "user_group": data["user_group"]
    })
    return jsonify({**users[user_id], "message": f"Updated user {user_id}."}), 200

# DELETE /users/<user_id>

@app.route("/users/<user_id>", methods=["DELETE"])
def delete_user(user_id):
    if user_id not in users:
        return jsonify({"message": f"User {user_id} was not found."}), 404

    del users[user_id]
    return jsonify({"message": f"Deleted user {user_id}."}), 200


@app.route("/predict_house_price", methods=["POST"])
def predict_house_price():
    try:
        data = request.get_json()

        required_fields = [
            'city', 'province', 'latitude', 'longitude', 
            'lease_term', 'type', 'beds', 'baths', 
            'sq_feet', 'furnishing', 'smoking', 'pets'
        ]
        missing_fields = [field for field in required_fields if field not in data]
        if missing_fields:
            return jsonify({"message": f"Missing fields: {', '.join(missing_fields)}"}), 400

        city = str(data['city'])
        province = str(data['province'])
        try:
            latitude = float(data['latitude'])
        except ValueError:
            return jsonify({"message": "latitude must be a number."}), 400

        try:
            longitude = float(data['longitude'])
        except ValueError:
            return jsonify({"message": "longitude must be a number."}), 400

        lease_term = str(data['lease_term'])
        house_type = str(data['type'])
        try:
            beds = float(data['beds'])
            baths = float(data['baths'])
            sq_feet = float(data['sq_feet'])
        except ValueError:
            return jsonify({"message": "beds, baths, and sq_feet must be numbers."}), 400

        furnishing = str(data['furnishing'])
        smoking = str(data['smoking'])
        pets = bool(data['pets'])

        # cats and dogs = pets
        cats = pets
        dogs = pets

        sample_data = [
            city, province, latitude, longitude,
            lease_term, house_type, beds, baths,
            sq_feet, furnishing, smoking, cats, dogs
        ]

        sample_df = pd.DataFrame([sample_data], columns=[
            'city', 'province', 'latitude', 'longitude', 'lease_term',
            'type', 'beds', 'baths', 'sq_feet', 'furnishing',
            'smoking', 'cats', 'dogs'
        ])

        model = joblib.load(MODEL_PATH)
        predicted_price = model.predict(sample_df)[0] 
        predicted_price = float(predicted_price) 

        return jsonify({"predicted_price": predicted_price}), 200

    except Exception as e:
        return jsonify({"message": str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True, port=5050)
