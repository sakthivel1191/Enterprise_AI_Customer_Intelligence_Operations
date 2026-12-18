
import logging

import requests


logger = logging.getLogger(__name__)

CUSTOMER_API_URL = "https://jsonplaceholder.typicode.com/users"


def fetch_api_data(url, timeout=10):
    if not isinstance(url, str) or not url.strip():
        raise ValueError("A valid API URL is required")

    if (
        not isinstance(timeout, (int, float))
        or isinstance(timeout, bool)
        or timeout <= 0
    ):
        raise ValueError("timeout must be a positive number")

    try:
        response = requests.get(
            url,
            timeout=timeout
        )

        response.raise_for_status()

        try:
            return response.json()

        except ValueError:
            logger.error("API returned invalid JSON: %s", url)
            return None

    except requests.exceptions.Timeout:
        logger.warning("API request timed out: %s", url)
        return None

    except requests.exceptions.HTTPError:
        logger.exception("HTTP error while requesting: %s", url)
        return None

    except requests.exceptions.RequestException:
        logger.exception("API request failed: %s", url)
        return None


def fetch_customer_enrichment():
    data = fetch_api_data(CUSTOMER_API_URL)

    if not isinstance(data, list):
        logger.warning("Customer enrichment API returned invalid data")
        return []

    valid_customers = []

    for customer in data:
        if not isinstance(customer, dict):
            continue

        customer_id = customer.get("id")
        name = customer.get("name")
        email = customer.get("email")
        company = customer.get("company")

        if not isinstance(customer_id, int) or isinstance(customer_id, bool):
            continue

        if not isinstance(name, str) or not name.strip():
            continue

        if not isinstance(email, str) or not email.strip():
            continue

        if not isinstance(company, dict):
            company = {}

        valid_customers.append({
            "customer_id": customer_id,
            "name": name.strip(),
            "email": email.strip(),
            "company_name": company.get("name", "")
        })

    logger.info(
        "Fetched %s valid customer enrichment records",
        len(valid_customers)
    )

    return valid_customers
