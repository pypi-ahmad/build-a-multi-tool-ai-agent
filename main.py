import json
import sys
from pathlib import Path

import pandas as pd
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

CSV_PATH = Path(__file__).parent / "data" / "sales.csv"
SEARCH_QUERY = "average ecommerce order value benchmark"


def analyze_sales_csv(file_path: str) -> dict:
    df = pd.read_csv(file_path)

    df["order_revenue"] = (
        df["quantity"] * df["unit_price"] * (1 - df["discount_percent"] / 100)
    )

    total_revenue = round(df["order_revenue"].sum(), 2)
    order_count = len(df)
    average_order_value = round(total_revenue / order_count, 2)

    revenue_by_category = {
        str(k): round(float(v), 2)
        for k, v in df.groupby("product_category")["order_revenue"]
        .sum()
        .sort_values(ascending=False)
        .items()
    }

    revenue_by_region = {
        str(k): round(float(v), 2)
        for k, v in df.groupby("region")["order_revenue"].sum().sort_values(ascending=False).items()
    }

    top_payment_method = str(
        df.groupby("payment_method")["order_revenue"]
        .sum()
        .sort_values(ascending=False)
        .index[0]
    )

    return {
        "total_revenue": total_revenue,
        "average_order_value": average_order_value,
        "order_count": order_count,
        "revenue_by_category": revenue_by_category,
        "revenue_by_region": revenue_by_region,
        "top_payment_method": top_payment_method,
    }


def build_prompt(metrics_json: str, benchmarks: str) -> str:
    template = """You are a business analyst reviewing sales data for an ecommerce company.

Below are computed sales metrics from the company's internal CSV data:
{metrics}

Below are relevant industry benchmarks from a web search:
{benchmarks}

Rules:
- Use ONLY the numbers provided above in your analysis.
- Do NOT invent, estimate, or assume any values not shown in the data.
- Do NOT assume a currency; refer to amounts as "units."
- Do NOT recalculate the metrics — use them exactly as provided.

Based on the metrics and benchmarks above, provide:
3 key insights about the business performance.
3 actionable recommendations.
"""
    prompt_template = PromptTemplate.from_template(template)
    return prompt_template.format(metrics=metrics_json, benchmarks=benchmarks)


def generate_insights(prompt: str) -> str:
    llm = ChatOllama(model="qwen3.5:4b", temperature=0, think=False, num_ctx=8192)
    response = llm.invoke(prompt)
    return response.content


def main() -> None:
    if "--metrics-only" in sys.argv:
        metrics = analyze_sales_csv(str(CSV_PATH))
        print(json.dumps(metrics, indent=2))
        return

    benchmarks = sys.stdin.read().strip()
    if not benchmarks:
        print(
            "No benchmarks provided via stdin. "
            "Pipe search results or use --metrics-only.",
            file=sys.stderr,
        )
        sys.exit(1)

    metrics = analyze_sales_csv(str(CSV_PATH))
    metrics_json = json.dumps(metrics, indent=2)

    print("=== COMPUTED METRICS ===")
    print(metrics_json)
    print()

    prompt = build_prompt(metrics_json, benchmarks)
    insights = generate_insights(prompt)

    print("=== INSIGHTS ===")
    print(insights)


if __name__ == "__main__":
    main()
