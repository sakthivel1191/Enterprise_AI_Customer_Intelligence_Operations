
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_sales_summary",
            "description": "Get total customers, sales, revenue, and product revenue.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_customer_details",
            "description": "Retrieve customer details using customer ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {
                        "type": "integer",
                        "description": "Customer ID",
                        "minimum": 1
                    }
                },
                "required": ["customer_id"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "Search company documents for relevant information.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Question to search in company documents",
                        "minLength": 1,
                        "maxLength": 2000
                    }
                },
                "required": ["query"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "predict_churn",
            "description": "Predict whether a customer is likely to churn.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_data": {
                        "type": "object",
                        "properties": {
                            "age": {
                                "type": "integer",
                                "minimum": 0
                            },
                            "gender": {
                                "type": "string",
                                "minLength": 1
                            },
                            "city": {
                                "type": "string",
                                "minLength": 1
                            },
                            "tenure_months": {
                                "type": "number",
                                "minimum": 0
                            },
                            "monthly_charges": {
                                "type": "number",
                                "minimum": 0
                            },
                            "total_charges": {
                                "type": "number",
                                "minimum": 0
                            }
                        },
                        "required": [
                            "age",
                            "gender",
                            "city",
                            "tenure_months",
                            "monthly_charges",
                            "total_charges"
                        ],
                        "additionalProperties": False
                    }
                },
                "required": ["customer_data"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "predict_ticket_category",
            "description": "Predict the category of a customer support ticket.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticket_text": {
                        "type": "string",
                        "description": "Customer support ticket text",
                        "minLength": 1,
                        "maxLength": 10000
                    }
                },
                "required": ["ticket_text"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "predict_ticket_priority",
            "description": "Predict the priority of a customer support ticket.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticket_text": {
                        "type": "string",
                        "description": "Customer support ticket text",
                        "minLength": 1,
                        "maxLength": 10000
                    }
                },
                "required": ["ticket_text"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_external_users",
            "description": "Retrieve the list of users from the external API.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_user_by_id",
            "description": "Fetch external user details using an ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_id": {
                        "type": "integer",
                        "description": "External user ID",
                        "minimum": 1
                    }
                },
                "required": ["user_id"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "create_email_draft",
            "description": "Prepare an email draft for human approval. Never sends the email.",
            "parameters": {
                "type": "object",
                "properties": {
                    "to": {
                        "type": "string",
                        "description": "Recipient email address",
                        "minLength": 3,
                        "maxLength": 254
                    },
                    "subject": {
                        "type": "string",
                        "description": "Email subject",
                        "minLength": 1,
                        "maxLength": 200
                    },
                    "message": {
                        "type": "string",
                        "description": "Email message",
                        "minLength": 1,
                        "maxLength": 10000
                    }
                },
                "required": ["to", "subject", "message"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "send_email",
            "description": "Direct email sending is disabled. Use create_email_draft to prepare an email for human approval.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "prepare_crm_update",
            "description": "Prepare a CRM update for human approval. Never updates records directly.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {
                        "type": "integer",
                        "description": "Customer ID",
                        "minimum": 1
                    },
                    "updates": {
                        "type": "object",
                        "properties": {
                            "city": {
                                "type": "string",
                                "minLength": 1
                            },
                            "monthly_charges": {
                                "type": "number",
                                "minimum": 0
                            },
                            "total_charges": {
                                "type": "number",
                                "minimum": 0
                            },
                            "churn": {
                                "type": "string",
                                "enum": ["Yes", "No"]
                            }
                        },
                        "required": [],
                        "additionalProperties": False
                    }
                },
                "required": ["customer_id", "updates"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "update_crm_record",
            "description": "Direct CRM updates are disabled. Use prepare_crm_update to prepare an update for human approval.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "generate_business_report",
            "description": "Generate a business report containing customer, sales, and ticket summaries.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False
            }
        }
    }
]


if __name__ == "__main__":

    print("Total JSON Schema tools:", len(TOOL_SCHEMAS))

    for item in TOOL_SCHEMAS:
        print("-", item["function"]["name"])
