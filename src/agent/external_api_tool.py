import requests
def fetch_external_users():
    url = "https://jsonplaceholder.typicode.com/users"
    try:
        response = requests.get(url, timeout=20)
        response.raise_for_status()
        users = response.json()
        return {
            "status": "success",
            "total_users": len(users),
            "users": [
                {
                    "id": user["id"],
                    "name": user["name"],
                    "email": user["email"],
                    "company": user["company"]["name"]
                }
                for user in users
            ]
        }
    except requests.exceptions.Timeout:
        return {"error": "External API request timed out"}
    except requests.exceptions.RequestException as error:
        return {"error": str(error)}
def fetch_user_by_id(user_id):
    if not isinstance(user_id, int) or user_id < 1:
        return {"error": "Invalid user ID"}
    url = f"https://jsonplaceholder.typicode.com/users/{user_id}"
    try:
        response = requests.get(url, timeout=20)
        response.raise_for_status()
        user = response.json()
        if not user:
            return {"error": "User not found"}
        return {
            "id": user["id"],
            "name": user["name"],
            "email": user["email"],
            "company": user["company"]["name"]
        }
    except requests.exceptions.Timeout:
        return {"error": "External API request timed out"}
    except requests.exceptions.RequestException as error:
        return {"error": str(error)}
if __name__ == "__main__":
    print("EXTERNAL API USERS")
    print(fetch_external_users())
    print("\nUSER DETAILS")
    print(fetch_user_by_id(1))
