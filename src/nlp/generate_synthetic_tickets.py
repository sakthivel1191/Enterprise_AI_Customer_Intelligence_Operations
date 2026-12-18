
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_FILE = PROJECT_ROOT / "data" / "raw" / "tickets_synthetic.csv"

TEMPLATES = {
    "Account": {
        "High": [
            "I am locked out of my business account and cannot access any records.",
            "Someone accessed my account without permission and changed my password.",
            "My account was suspended unexpectedly and our team cannot continue working.",
            "My login is blocked and password recovery is not restoring access.",
            "My account has been compromised and I need the unauthorized access stopped.",
            "The verification system has locked me out of all business account functions.",
            "I cannot access critical customer information because my account is disabled.",
            "An unknown device changed my account credentials without my approval.",
            "My account was restricted and I cannot complete essential business operations.",
            "Our main account administrator cannot sign in after a suspicious security alert.",
            "My account access disappeared after an unauthorized security change.",
            "I cannot restore access to an account containing important business records.",
            "The account security system is preventing every authorized login attempt.",
            "Someone replaced my recovery details and I cannot regain account access.",
            "My account was blocked during an important business transaction.",
            "Multiple unauthorized login attempts have resulted in my account being locked.",
            "The account verification failure is preventing access to essential records.",
            "Our team has lost access because the administrator account was suspended.",
            "I suspect account takeover and need the compromised credentials secured.",
            "My account is inaccessible and this is stopping our daily business operations."
        ],
        "Medium": [
            "My password reset email has not arrived and I cannot sign in.",
            "The account login repeatedly asks me to complete verification.",
            "I can sign in but my profile changes are not being saved.",
            "I need assistance recovering access to an older account.",
            "My account settings page displays an error when I save changes.",
            "The verification code arrives late and sometimes expires.",
            "I am unable to change the password using the normal recovery process.",
            "My account profile displays outdated contact information.",
            "The login page accepts my details but returns me to the sign-in screen.",
            "I need help updating the recovery email on my account.",
            "My account preferences are not updating after I submit the form.",
            "The password reset link opens an invalid page.",
            "My account session keeps expiring while I am working.",
            "I cannot add a secondary contact to my account.",
            "The account page is showing an incorrect profile name.",
            "I need help restoring access after changing my phone number.",
            "The verification process is taking longer than expected.",
            "My account settings are not reflecting the latest changes.",
            "I cannot update my registered phone number through the profile page.",
            "The account dashboard occasionally returns a login error."
        ],
        "Low": [
            "How can I change the email address linked to my account?",
            "I would like to update my registered phone number.",
            "Where can I find my account preferences?",
            "Please explain how to change my profile picture.",
            "Can I add another contact email to my profile?",
            "I would like to know how account notifications work.",
            "How can I update my display name?",
            "Where can I view my account registration details?",
            "Can you explain the available profile customization options?",
            "I want to change the language displayed in my account.",
            "How do I update my preferred contact method?",
            "I would like information about adding a profile photograph.",
            "Where can I find the account settings menu?",
            "Can I change the time zone associated with my profile?",
            "Please explain how to manage account notification preferences.",
            "I want to update the name shown on my profile.",
            "How can I view my saved account preferences?",
            "Can you explain how to edit my personal information?",
            "Where can I find instructions for updating my account details?",
            "I would like to know how to manage multiple profile contacts."
        ]
    },
    "Billing": {
        "High": [
            "My card was charged twice for the same transaction.",
            "An unauthorized payment has appeared on my latest invoice.",
            "My payment was deducted but the order still shows unpaid.",
            "I was charged an incorrect amount and need the transaction investigated.",
            "Our payment was taken but the service remains suspended for nonpayment.",
            "A duplicate charge has affected our available business funds.",
            "My account was charged after a payment cancellation.",
            "The payment gateway deducted money but failed to confirm the transaction.",
            "I paid the invoice but the account still shows a critical overdue balance.",
            "An unknown transaction has been posted to our company billing account.",
            "The system charged our card multiple times for one purchase.",
            "Our business payment was processed incorrectly and the funds are missing.",
            "A failed transaction has still deducted money from my bank account.",
            "My subscription payment was taken twice and access is now restricted.",
            "The invoice shows a large unauthorized charge that I did not approve.",
            "Payment was deducted but our order has been cancelled by the system.",
            "Our account is blocked despite a successful payment confirmation.",
            "A billing error has caused an unexpected large deduction.",
            "My refund was processed incorrectly and the amount is missing.",
            "An unexpected charge has disrupted our business payment account."
        ],
        "Medium": [
            "My latest invoice includes an unexpected additional fee.",
            "I need an update about my pending refund request.",
            "The billing statement shows an incorrect subscription amount.",
            "My payment receipt has not been generated.",
            "I cannot understand the charges listed on my monthly bill.",
            "The invoice does not include the discount mentioned in my plan.",
            "My payment history is displaying an outdated transaction status.",
            "I need help understanding an adjustment on my invoice.",
            "The tax amount on my latest statement appears incorrect.",
            "My refund request has been pending longer than expected.",
            "The billing page is showing an incorrect renewal date.",
            "I received a payment confirmation but cannot download the receipt.",
            "The subscription amount changed without a clear explanation.",
            "My invoice contains a fee that I do not recognize.",
            "The billing dashboard is not displaying my latest payment.",
            "I need clarification about a charge on my account.",
            "The payment receipt contains incorrect customer details.",
            "My account balance has not updated after a recent payment.",
            "The invoice total differs from the amount shown during checkout.",
            "I cannot find the refund status for a previous transaction."
        ],
        "Low": [
            "Where can I download my previous invoices?",
            "Can you explain the payment methods available?",
            "I would like to change my billing address.",
            "When will my next monthly invoice be generated?",
            "Please explain how automatic billing works.",
            "Where can I find my payment history?",
            "Can I receive invoices in PDF format?",
            "I would like information about your available subscription plans.",
            "How can I update my billing contact details?",
            "Can you explain the difference between monthly and annual billing?",
            "Where can I view the applicable tax information?",
            "I want to know whether bank transfers are supported.",
            "How can I download a receipt for an older purchase?",
            "Please explain the available invoice delivery options.",
            "Can I change the currency displayed on future invoices?",
            "Where can I find information about payment due dates?",
            "I would like to understand how subscription renewals are billed.",
            "Can you explain the billing cycle for my current plan?",
            "How do I view previous subscription charges?",
            "Please provide information about available payment options."
        ]
    },
    "Shipping": {
        "High": [
            "My package is marked delivered but I never received it.",
            "My shipment contains damaged products that cannot be used.",
            "The delivery address was changed without my permission.",
            "My order is missing and the delivery status has not updated.",
            "The courier lost my package containing important business equipment.",
            "Our shipment was delivered to the wrong address and contains critical supplies.",
            "The package was stolen after the delivery confirmation.",
            "My order is missing essential products needed for business operations.",
            "The delivery contains completely damaged items and requires urgent investigation.",
            "The courier has confirmed that my high-value package is lost.",
            "My shipment was sent to an unauthorized recipient.",
            "The tracking system says delivered but our warehouse has not received anything.",
            "Our important shipment has disappeared during transportation.",
            "The delivery driver left our package at an unknown location.",
            "My order was delivered to another customer by mistake.",
            "The shipment contains damaged equipment that prevents our work from continuing.",
            "My package was marked as returned even though I never received it.",
            "The courier cannot locate our shipment containing essential business items.",
            "A missing delivery has stopped our scheduled business activity.",
            "My package has been lost and the delivery provider cannot confirm its location."
        ],
        "Medium": [
            "My order delivery is delayed beyond the expected date.",
            "The tracking information has not changed for several days.",
            "I received only part of my shipment.",
            "My package is still being processed for dispatch.",
            "Can you investigate why my delivery is taking so long?",
            "The courier has not provided an updated delivery estimate.",
            "My order has been delayed during transportation.",
            "The shipment status has remained at the same location.",
            "One item from my order is missing from the package.",
            "The delivery is taking longer than the original estimate.",
            "My package has not moved from the distribution center.",
            "I received an incomplete order and need an update.",
            "The courier attempted delivery but did not provide an explanation.",
            "My shipment has been delayed due to a processing issue.",
            "The tracking page is not showing the latest shipment progress.",
            "My delivery date has changed several times.",
            "The order is still awaiting dispatch after the expected date.",
            "I need an update about the delayed shipment.",
            "The courier has not confirmed when my package will arrive.",
            "My package is delayed and the tracking information is unclear."
        ],
        "Low": [
            "How can I track my current order?",
            "Can I update my delivery instructions?",
            "What are your standard shipping times?",
            "Can you confirm the expected delivery date?",
            "I would like to know whether weekend delivery is available.",
            "Where can I find the shipment tracking number?",
            "Can I request delivery to a different time slot?",
            "Please explain the standard delivery process.",
            "Do you provide shipping updates by email?",
            "How can I change my preferred delivery instructions?",
            "Can I request delivery to my office address?",
            "Where can I find your shipping policy?",
            "I would like information about international shipping.",
            "Can you explain the available delivery options?",
            "How do I check whether my order has been dispatched?",
            "What are the available courier services?",
            "Can I request a specific delivery time?",
            "Please explain how shipment tracking works.",
            "Where can I view estimated shipping charges?",
            "I want to know whether collection from a pickup point is possible."
        ]
    },
    "Cancellation": {
        "High": [
            "I cancelled my subscription but I am still being charged.",
            "Please stop the unauthorized renewal of my subscription.",
            "I requested cancellation but my account remains active and billed.",
            "I need cancellation before another payment is automatically deducted.",
            "My cancellation request has not been processed and another charge is pending.",
            "The system renewed my subscription after I had already cancelled it.",
            "My account continues to receive charges despite a confirmed cancellation.",
            "I am being billed for a service I already requested to terminate.",
            "The cancellation system failed and another payment was taken.",
            "My subscription was renewed without my authorization after cancellation.",
            "I need the recurring payment stopped because my cancellation was ignored.",
            "The account is still charging my card after cancellation confirmation.",
            "An unwanted subscription renewal has caused an unexpected payment.",
            "My cancellation was not recorded and my payment method was charged again.",
            "The automatic renewal has taken money despite my cancellation request.",
            "I have received another invoice for a cancelled subscription.",
            "My termination request was ignored and the service continues billing me.",
            "The system has charged my account for a subscription I terminated.",
            "I cannot stop an unauthorized recurring subscription payment.",
            "My cancellation confirmation was issued but the renewal charge still occurred."
        ],
        "Medium": [
            "I want to cancel my current subscription plan.",
            "Please explain the steps required to terminate my membership.",
            "I would like to cancel an order that has not shipped.",
            "How long does subscription cancellation take?",
            "I submitted a cancellation request and need an update.",
            "I need assistance with cancelling my current membership.",
            "Can you confirm whether my cancellation request is being processed?",
            "I want to end my plan before the next renewal date.",
            "My cancellation request is still showing as pending.",
            "I would like to discontinue a service I no longer use.",
            "Please help me understand the subscription termination process.",
            "I need an update about the status of my cancellation.",
            "Can I cancel an order before it is dispatched?",
            "My membership cancellation has not been confirmed yet.",
            "I would like to know when my subscription will end.",
            "The cancellation page is not completing my request.",
            "I need help submitting a membership termination request.",
            "Please confirm the effective date of my cancellation.",
            "I want to discontinue my current subscription at the end of this cycle.",
            "My cancellation request was submitted but no confirmation has arrived."
        ],
        "Low": [
            "Where can I find the subscription cancellation option?",
            "Can I cancel my plan before the next billing cycle?",
            "Please explain your cancellation policy.",
            "I would like information about ending my membership.",
            "Can I stop automatic renewal from my profile?",
            "What happens to unused subscription time after cancellation?",
            "Where can I read the membership termination terms?",
            "Can you explain the difference between pausing and cancelling?",
            "I want to understand the cancellation notice period.",
            "Is there a self-service option for cancelling a plan?",
            "Please provide information about subscription cancellation fees.",
            "Can I cancel a subscription through the mobile application?",
            "Where can I view the steps for ending a membership?",
            "I would like to know how cancellation affects saved data.",
            "What information is required to submit a cancellation request?",
            "Can I review the cancellation policy before making a decision?",
            "How do I turn off automatic renewal for future billing cycles?",
            "Where can I find the terms for ending my current plan?",
            "Please explain the available options for changing my subscription.",
            "Can you provide guidance about cancelling an unused service?"
        ]
    },
    "Technical": {
        "High": [
            "The application crashes every time I try to open it.",
            "Our business dashboard is unavailable and blocks all work.",
            "I cannot complete transactions because the website keeps failing.",
            "The application displays a server error on every login attempt.",
            "The system is completely unresponsive after the latest update.",
            "Our production system is down and all users are unable to work.",
            "The website returns server errors for every customer transaction.",
            "A critical application failure is preventing access to business operations.",
            "The payment service crashes whenever a transaction is submitted.",
            "Our dashboard is unavailable to the entire organization.",
            "The application has stopped responding and no one can access records.",
            "A system outage has interrupted all customer-facing operations.",
            "The latest release has made the application unusable for every user.",
            "Our production database connection has failed and the application is unavailable.",
            "The website crashes during every attempt to complete an order.",
            "A critical server error is preventing all users from signing in.",
            "The system is offline and our team cannot process customer requests.",
            "The application has completely stopped working after deployment.",
            "All business dashboard functions are failing due to a system outage.",
            "The service is unavailable and critical operations cannot continue."
        ],
        "Medium": [
            "The mobile application has become very slow.",
            "I cannot upload documents through the website.",
            "The search function returns an error for valid queries.",
            "Some dashboard pages are not loading correctly.",
            "The application disconnects frequently during use.",
            "The export function fails when I download a report.",
            "My application displays an error when saving certain settings.",
            "The search results are incomplete for some queries.",
            "The website takes too long to load individual pages.",
            "I cannot upload a file larger than the allowed size.",
            "The dashboard charts are not displaying the correct information.",
            "The mobile application closes occasionally while browsing.",
            "The notification panel is not updating properly.",
            "Some features stop responding until I refresh the page.",
            "The application has trouble connecting to the server intermittently.",
            "My report generation process fails for certain date ranges.",
            "The website layout is broken on some browser versions.",
            "The application is showing an error when I edit a document.",
            "I cannot filter records correctly in the dashboard.",
            "The application repeatedly disconnects during normal use."
        ],
        "Low": [
            "How can I update the application to the latest version?",
            "Where can I find instructions for using the dashboard?",
            "The website layout looks different on my browser.",
            "Can you explain how to clear the application cache?",
            "I need help changing my application display settings.",
            "Where can I find the user guide for the application?",
            "How do I enable dark mode in the dashboard?",
            "Can you explain the available application settings?",
            "I would like information about supported web browsers.",
            "Where can I view keyboard shortcuts for the application?",
            "How can I change the dashboard display preferences?",
            "Please explain how to update my browser compatibility settings.",
            "Can I customize the order of dashboard widgets?",
            "Where can I find tutorials for using the reporting feature?",
            "How do I change the language in the application?",
            "I would like to know how to configure notification preferences.",
            "Can you explain the available accessibility options?",
            "Where can I find the latest application release notes?",
            "How do I adjust the display layout of my dashboard?",
            "Please provide guidance on using the application's help section."
        ]
    }
}


def validate_templates():
    expected_categories = {
        "Account",
        "Billing",
        "Shipping",
        "Cancellation",
        "Technical"
    }

    expected_priorities = {"High", "Medium", "Low"}

    if set(TEMPLATES) != expected_categories:
        raise ValueError("Unexpected category configuration.")

    for category, priorities in TEMPLATES.items():
        if set(priorities) != expected_priorities:
            raise ValueError(
                f"Invalid priority configuration for {category}"
            )

        for priority, examples in priorities.items():
            if len(examples) != 20:
                raise ValueError(
                    f"{category}/{priority} must contain exactly 20 examples."
                )

            if len(set(examples)) != len(examples):
                raise ValueError(
                    f"Duplicate examples found in {category}/{priority}."
                )


def generate_dataset():
    validate_templates()

    records = []
    ticket_id = 1001

    for category, priorities in TEMPLATES.items():
        for priority, examples in priorities.items():
            for example in examples:
                records.append({
                    "ticket_id": ticket_id,
                    "customer_id": 1000 + ticket_id,
                    "ticket_text": example,
                    "category": category,
                    "priority": priority
                })
                ticket_id += 1

    df = pd.DataFrame(records)

    if df["ticket_id"].duplicated().any():
        raise ValueError("Duplicate ticket IDs generated.")

    if df["ticket_text"].duplicated().any():
        raise ValueError("Duplicate ticket text generated.")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print("Synthetic ticket dataset created.")
    print("Total records:", len(df))
    print("\nCategory distribution:")
    print(df["category"].value_counts())
    print("\nPriority distribution:")
    print(df["priority"].value_counts())
    print("\nCategory and priority distribution:")
    print(pd.crosstab(df["category"], df["priority"]))
    print("\nSaved to:", OUTPUT_FILE)


if __name__ == "__main__":
    generate_dataset()
