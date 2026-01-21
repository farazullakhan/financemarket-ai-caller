import requests
import logging
import json

logger = logging.getLogger(__name__)

def calculate_home_loan_emi(
    employment_type: str,
    gross_salary_monthly: int,
    loan_tenure_months: int = 240,
    nationality: str = "UAE National",
    residency: str = "Resident"
) -> str:
    """
    Calculates the EMI for a home loan using the FinanceMarket API.
    
    Args:
        employment_type: "Salaried" or "Self Employed" (or "Both")
        gross_salary_monthly: Monthly gross salary in the local currency.
        loan_tenure_months: Duration of the loan in months (default: 240 i.e. 20 years).
        nationality: "UAE National" or "Other Nationality" (default: "UAE National").
        residency: "Resident" or "Non Resident" (default: "Resident").
        
    Returns:
        A formatted string containing the EMI calculation results or error message.
    """
    
    url = "http://test.admin.financemarket.ae/api/homeloancalculator"
    
    # Construct the payload based on employment type
    payload = {
        "applicant": {
            "employmentType": employment_type,
            "nationality": nationality,
            "residency": residency,
            # We don't have DOB, so omitting or using a default/dummy if needed
            # The API example had "dob": "1982-07-25" commented out, so likely optional or needs default
            # But the user provided payload had it commented out.
            
            "loanTenureMonths": loan_tenure_months
        }
    }

    # Add specific income fields based on employment type
    if employment_type.lower() == "salaried":
        payload["applicant"]["grossSalaryMonthly"] = gross_salary_monthly
    else:
        # Field mapping for Self Employed based on user's schema
        # Assuming for now we map gross_salary to net profit for simplicity
        # or we ask user to valid fields. The user provided example shows "seNetProfitAnnual"
        # Let's map monthly salary to annual net profit for SE if needed, 
        # but the tool signature asks for 'gross_salary_monthly'.
        # For robustness, we'll just send both or defaults if SE.
        payload["applicant"]["seNetProfitAnnual"] = gross_salary_monthly * 12
        payload["applicant"]["seProfitSharePercent"] = 100
    
    try:
        logger.info(f"💸 Calling EMI Calculator API: {url}")
        logger.debug(f"Payload: {payload}")
        
        response = requests.post(url, json=payload, headers={"Content-Type": "application/json"})
        response.raise_for_status()
        
        data = response.json()
        
        # The API likely returns a list of banks with EMIs?
        # The user didn't provide response structure, so we'll dump the result nicely.
        
        # Helper to format currency
        def fmt(val):
             return f"{val:,.2f}" if isinstance(val, (int, float)) else val

        # Let's assume the response has some calculated metrics.
        # Since we don't know the exact response structure, we return a summary.
        # Ideally we'd parse it. 
        # But wait, the user wants us to "use them when in agent".
        # Let's return the simplified JSON dump for the LLM to interpret.
        
        return json.dumps(data)

    except Exception as e:
        logger.error(f"Error calculating EMI: {e}")
        return f"Error calculating EMI: {str(e)}"
