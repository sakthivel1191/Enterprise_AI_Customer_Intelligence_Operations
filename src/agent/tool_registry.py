
import logging

from src.agent.sales_tool import (
    get_sales_summary,
    get_customer_details
)

from src.agent.rag_tool import search_knowledge_base

from src.agent.prediction_tool import (
    predict_churn,
    predict_ticket_category,
    predict_ticket_priority
)

from src.agent.external_api_tool import (
    fetch_external_users,
    fetch_user_by_id
)

from src.agent.email_tool import (
    create_email_draft,
    send_email
)

from src.agent.crm_tool import (
    prepare_crm_update,
    update_crm_record
)

from src.agent.report_tool import generate_business_report


logger = logging.getLogger(__name__)


TOOLS = {
    "get_sales_summary": get_sales_summary,
    "get_customer_details": get_customer_details,
    "search_knowledge_base": search_knowledge_base,
    "predict_churn": predict_churn,
    "predict_ticket_category": predict_ticket_category,
    "predict_ticket_priority": predict_ticket_priority,
    "fetch_external_users": fetch_external_users,
    "fetch_user_by_id": fetch_user_by_id,
    "create_email_draft": create_email_draft,
    "send_email": send_email,
    "prepare_crm_update": prepare_crm_update,
    "update_crm_record": update_crm_record,
    "generate_business_report": generate_business_report
}


def get_available_tools():

    return sorted(TOOLS.keys())


def execute_tool(tool_name, arguments=None):

    if not isinstance(tool_name, str) or not tool_name.strip():

        return {
            "error": "A valid tool name is required."
        }

    tool_function = TOOLS.get(tool_name)

    if tool_function is None:

        return {
            "error": "Tool not found."
        }

    if arguments is None:
        arguments = {}

    if not isinstance(arguments, dict):

        return {
            "error": "Tool arguments must be a JSON object."
        }

    try:

        result = tool_function(**arguments)

        if result is None:

            return {
                "error": "Tool returned no result."
            }

        return result

    except TypeError:

        logger.exception(
            "Invalid arguments supplied to agent tool: %s",
            tool_name
        )

        return {
            "error": "Invalid arguments supplied to the tool."
        }

    except Exception as error:

        logger.exception(
            "Agent tool execution failed: %s",
            tool_name
        )

        return {
            "error": "Tool execution failed.",
            "error_type": type(error).__name__
        }


if __name__ == "__main__":

    print("AVAILABLE AGENT TOOLS")

    for tool in get_available_tools():
        print("-", tool)

    print("\nTEST SALES TOOL")

    print(
        execute_tool("get_sales_summary")
    )
