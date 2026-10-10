# Deliverable E: LLM Explanation Layer & Responsible AI

## 1. Architecture Overview
The LLM layer bridges the gap between the deterministic backend engines (ML Propensity, Rules, and Carbon Impact) and the customer-facing dashboard. It is designed to act strictly as a "translator." It consumes the highly structured `CustomerRecommendation` JSON object outputted by the Recommender Engine and converts the raw codes and probabilities into polite, human-readable insights for the customer.

## 2. Grounding & Anti-Hallucination Strategy
In a financial services context, AI hallucinations (especially regarding loan eligibility or carbon emissions) pose a massive regulatory and reputational risk. We mitigate this through a strict two-part strategy:

*   **No Math by LLM:** The LLM is explicitly instructed via its System Prompt to *never* calculate emissions or eligibility. It is only allowed to surface the exact `expected_kg_co2e` impact numbers and reason codes already validated by the backend.
*   **The Grounding Checker:** We implemented a rigorous `grounding.py` module that acts as a firewall. It intercepts every LLM response before it reaches the dashboard, extracting all facts and numbers from the text and cross-referencing them against the original `CustomerRecommendation` JSON. Any discrepancy triggers a "Grounding Violation."

## 3. High Availability & Template Fallback
To ensure the Green Customer Insights Platform never crashes or shows a broken UI during an API outage (or a severe hallucination loop), we built a resilient fallback architecture:
1.  **Retry Logic:** If the Grounding Checker catches a hallucination, the system automatically prompts the LLM to try again, explicitly telling it which rule it broke.
2.  **Template Fallback:** If the retry fails, or if the LLM API is completely unreachable, the system instantly switches to `templates.py`. This fallback generates a perfectly formatted, deterministic JSON response using safe, hardcoded strings mapped directly to the engine's reason codes (e.g., `This product is for homeowners.`).

This architecture guarantees 100% uptime, strict regulatory compliance, and total transparency for Lloyds Bank customers.
