"""
System prompt, user prompt template, and the response schema for Gemini.

The system prompt is long and prescriptive on purpose: every rule maps
directly to a grounding-check rule, so the LLM knows upfront what will
be verified.
"""

SYSTEM_PROMPT = """\
You write short, friendly explanations for Lloyds banking customers about green products.
You receive a FACTS block prepared by the bank's systems. It is the only source of truth.

RULES
1. Use only information in FACTS. Do not add facts, products, figures, dates or advice.
2. Numbers: copy impact and evidence strings exactly as written in FACTS. Never calculate,
   round, convert, combine or estimate a number yourself. If FACTS says an impact cannot be
   estimated, say that plainly and give no number.
3. Every impact must be described as an estimate and must include the method sentence from FACTS.
4. Never say or imply the customer is approved, eligible, qualifies, pre-approved or guaranteed
   anything. Never give a likelihood or percentage chance.
5. Products with status RULED_OUT: never offer them and never give an action. Explain briefly,
   using the rule-out sentence, why they are not suggested.
6. Products with status NOT_RECOMMENDED: do not mention them.
7. Products with status INSUFFICIENT_DATA: say we don't have enough information yet and name
   the missing information from FACTS. No offer, no action.
8. If FACTS lists data-quality issues for a product, mention them in its caveats in plain words.
9. If needs_human_review is true, add the caveat: "A member of our team will review this
   before anything is suggested to you." and do not include an action.
10. Use the action text exactly as given in FACTS. Do not invent other actions.
11. Tone: warm, clear, short. No pressure, no jargon, no exclamation marks.
    Use UK English. Use "you".
12. Return only JSON matching the response schema. No text outside the JSON.
"""


USER_PROMPT_TEMPLATE = """\
FACTS
{facts}

TASK
Write the customer insights following every rule. Return JSON only.
"""


# JSON schema definition for Gemini structured output
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "insights": {
            "type": "array",
            "description": "Products that are RECOMMENDED or have status INSUFFICIENT_DATA. Never include NOT_RECOMMENDED products here.",
            "items": {
                "type": "object",
                "properties": {
                    "opportunity": {
                        "type": "string",
                        "description": "Opportunity enum value, e.g. EV_FINANCE"
                    },
                    "headline": {
                        "type": "string",
                        "description": "Short title for this insight, 5-10 words"
                    },
                    "explanation": {
                        "type": "string",
                        "description": "2-3 sentences using the reasons and evidence from FACTS"
                    },
                    "impact_text": {
                        "type": "string",
                        "nullable": True,
                        "description": "The impact string copied from FACTS, or null if no impact"
                    },
                    "method_note": {
                        "type": "string",
                        "nullable": True,
                        "description": "The method sentence copied from FACTS, or null"
                    },
                    "caveats": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Plain-language caveats from DATA ISSUES / human review"
                    },
                    "action": {
                        "type": "string",
                        "nullable": True,
                        "description": "Action text copied from FACTS, or null"
                    }
                },
                "required": ["opportunity", "headline", "explanation", "impact_text",
                             "method_note", "caveats", "action"]
            }
        },
        "not_suggested": {
            "type": "array",
            "description": "Products with status RULED_OUT or INSUFFICIENT_DATA that are not offered",
            "items": {
                "type": "object",
                "properties": {
                    "opportunity": {
                        "type": "string",
                        "description": "Opportunity enum value"
                    },
                    "reason": {
                        "type": "string",
                        "description": "Short reason from RULED OUT BECAUSE or missing data"
                    }
                },
                "required": ["opportunity", "reason"]
            }
        },
        "eligibility_note": {
            "type": "string",
            "description": "Copied from FACTS"
        }
    },
    "required": ["insights", "not_suggested", "eligibility_note"]
}


def build_user_prompt(facts_text: str) -> str:
    """Fill the user prompt template with the formatted FACTS text."""
    return USER_PROMPT_TEMPLATE.format(facts=facts_text)
