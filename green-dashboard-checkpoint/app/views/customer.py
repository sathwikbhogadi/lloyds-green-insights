"""Customer -> opportunity -> evidence -> impact -> action, using API values only."""
import plotly.graph_objects as go
import streamlit as st

from app import api_client as api
from app.formatting import (
    NA, gbp, impact_value, is_number, number, percent, uk_date, uk_timestamp, with_unit, yes_no,
)
from app.labels import (
    DATES, FIELDS, FLAGS, METRICS, PRODUCTS, SOURCES, STATUSES,
    code_text, field_label, readable,
)
from app.style import GREEN, badge, note


def _table_fields(data, fields, booleans=()):
    rows = []
    for key in fields:
        value = data.get(key)
        display = yes_no(value) if key in booleans else (
            number(value, 1) if is_number(value) and not float(value).is_integer()
            else number(value) if is_number(value) else readable(value)
        )
        if key in ("elec_kwh_12m", "gas_kwh_12m"):
            display = number(value, 1, impact=True)
        rows.append({"Detail": field_label(key), "Value": display})
    st.table(rows)


def _profile(profile, recommendation):
    identity = profile.get("identity") or {}
    demographics = profile.get("demographics") or {}
    vehicle = profile.get("vehicle") or {}
    products = profile.get("products") or {}
    st.subheader(f"Customer {profile.get('customer_id') or NA}")
    st.write(
        f"{readable(identity.get('region'))} · Customer since {uk_date(identity.get('customer_since'))} "
        f"· Data cutoff {uk_date(profile.get('data_cutoff'))}"
    )
    dates = profile.get("data_timestamps") or {}
    st.caption(" · ".join(f"{label}: {uk_date(dates.get(key))}" for key, label in DATES.items()
                         if key in ("last_transaction_date", "last_energy_month", "last_digital_month", "vehicles_as_of")))
    flags = profile.get("data_quality_flags") or {}
    issues = [code for key, code in FLAGS.items() if flags.get(key) == 1]
    issues.extend(recommendation.get("customer_data_quality_codes") or [])
    for code in dict.fromkeys(issues):
        note(code_text(code))

    st.subheader("Customer 360")
    home_col, vehicle_col, products_col = st.columns(3)
    with home_col, st.container(border=True):
        st.markdown("#### Home")
        _table_fields(demographics, ["home_owner", "has_solar_pv", "sustainability_preference"],
                      ["home_owner", "has_solar_pv"])
    with vehicle_col, st.container(border=True):
        st.markdown("#### Vehicle")
        _table_fields(vehicle, ["has_vehicle", "vehicle_type", "fuel_type", "vehicle_age", "annual_mileage"],
                      ["has_vehicle"])
        st.caption("Annual mileage is measured in miles.")
    with products_col, st.container(border=True):
        st.markdown("#### Products held")
        active = products.get("active_products")
        if active is None:
            st.write(NA)
        elif not active:
            st.write("No active products returned.")
        else:
            for product in active:
                st.write(readable(product).capitalize() if product not in PRODUCTS else PRODUCTS[product])
        _table_fields(products, ["n_products", "has_mortgage", "has_vehicle_loan", "has_investments"],
                      ["has_mortgage", "has_vehicle_loan", "has_investments"])

    st.markdown("#### Spending over the last 12 months")
    spend = profile.get("spend_12m_gbp") or {}
    categories = [key for key in FIELDS if key.startswith("spend_")]
    present = [key for key in categories if is_number(spend.get(key))]
    if present:
        chart_labels = [FIELDS[key].replace(" (servicing, insurance, parking...)", "<br>(servicing, insurance, parking...)") for key in present]
        fig = go.Figure(go.Bar(
            x=[spend[key] for key in present], y=chart_labels, orientation="h",
            marker_color=GREEN, customdata=[gbp(spend[key]) for key in present],
            hovertemplate="%{y}: %{customdata}<extra></extra>",
        ))
        fig.update_layout(template="green_insights", height=350, xaxis_title="Spending (£, last 12 months)",
                          yaxis={"autorange": "reversed"})
        fig.update_xaxes(tickprefix="£", tickformat=",.0f")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.caption("Recorded spending by category over the last 12 months, in pounds. Categories are shown separately.")
    else:
        st.write("Spending data: Not available")
    missing = [FIELDS[key] for key in categories if not is_number(spend.get(key))]
    if missing:
        st.caption("Not available: " + ", ".join(missing))
    with st.expander("Spending values"):
        st.table([{"Category": FIELDS[key], "Last 12 months": gbp(spend.get(key))} for key in categories])
        st.write(f"Fuel purchases per year: {number(spend.get('fuel_txn_count_12m'))}")

    energy_col, digital_col = st.columns(2)
    with energy_col, st.container(border=True):
        st.markdown("#### Recorded energy use")
        energy = profile.get("energy") or {}
        if energy.get("elec_kwh_12m") is None and energy.get("gas_kwh_12m") is None:
            st.write("No energy data")
        _table_fields(energy, ["elec_kwh_12m", "gas_kwh_12m", "energy_months_observed"])
    with digital_col, st.container(border=True):
        st.markdown("#### Digital and paper habits")
        st.write(f"Digital banking use: {readable(demographics.get('digital_usage'))}")
        _table_fields(profile.get("digital") or {}, [
            "paper_statements_last_month", "paper_statements_12m", "digital_txn_mean", "branch_visits_mean",
        ])
    with st.expander("More profile details"):
        _table_fields(identity, ["postcode", "tenure_months", "months_observed"])
        st.write(f"Age: {number(demographics.get('age'))}")
        income = demographics.get("income_band")
        st.write(f"Annual income band (GBP): {('£' + readable(income)) if income else NA}")
        st.caption("Profile source: " + readable(profile.get("source")))


def _evidence(opportunity):
    with st.expander("Evidence"):
        evidence = opportunity.get("evidence") or []
        if not evidence:
            st.write("Evidence: Not available")
            return
        st.table([{
            "Why": code_text(item.get("code")),
            "Recorded detail": field_label(item.get("feature")) if item.get("feature") else NA,
            "Value": with_unit(item.get("value"), item.get("unit")),
            "Comparison": readable(item.get("comparison")),
            "Source": SOURCES.get(item.get("source_table"), readable(item.get("source_table"))),
            "Period": f"{uk_date(item.get('period_start'))} to {uk_date(item.get('period_end'))}",
        } for item in evidence])


def _impacts(opportunity, wording):
    st.markdown("#### Potential annual impact (estimate)")
    if wording.get("impact_text"):
        st.write(readable(wording["impact_text"]))
    impacts = opportunity.get("impact") or []
    if not impacts:
        st.write("Impact estimate: Not available")
    for item in impacts:
        metric = item.get("metric")
        st.write(f"**{METRICS.get(metric, 'Impact')} estimate:** {impact_value(item)}")
        if item.get("meaning"):
            st.caption(readable(item["meaning"]))
        if item.get("note"):
            st.caption(readable(item["note"]))
        if metric == "energy_kwh":
            # These definitions are supplied in the brief; they do not infer a value.
            meaning = {
                "GP01": "Extra electricity needed to charge the EV; added demand, not a saving.",
                "GP02": "Energy saved by home energy upgrades.",
                "GP03": "Solar electricity generated and used.",
            }.get(opportunity.get("product_id"))
            if meaning and not item.get("meaning"):
                st.caption(meaning)
        if metric == "digital_adoption":
            st.caption("Digital adoption is not a carbon reduction.")

    with st.expander("How we estimated this"):
        st.write(readable(wording.get("method_note")))
        for item in impacts:
            st.markdown(f"**{METRICS.get(item.get('metric'), 'Impact')} estimate**")
            st.write("Methodology: " + readable(item.get("methodology")))
            st.write("Formula: " + readable(item.get("formula")))
            inputs = item.get("inputs") or {}
            if inputs:
                st.table([{"Input": field_label(key), "Value": with_unit(value, None)} for key, value in inputs.items()])
            else:
                st.write("Method inputs: Not available")
            factors = item.get("factors") or []
            if factors:
                st.table([{
                    "Factor": readable(factor.get("activity")),
                    "Value and unit": with_unit(factor.get("value"), factor.get("unit")),
                    "Source": readable(factor.get("source")),
                } for factor in factors])
            else:
                st.write("Conversion factors: Not available")
            assumptions = item.get("assumptions") or []
            if assumptions:
                st.markdown("**Assumptions**")
                for assumption in assumptions:
                    st.write(readable(assumption))
            else:
                st.write("Assumptions: Not available")


def _reasons(opportunity, wording, not_suggested):
    codes = (opportunity.get("rule_out_codes") or []) + (opportunity.get("data_quality_codes") or [])
    reason = not_suggested.get("reason")
    if reason:
        st.write(readable(reason))
    for code in dict.fromkeys(codes):
        if code in (opportunity.get("data_quality_codes") or []):
            note(code_text(code))
        elif code_text(code) != readable(reason):
            st.write(code_text(code))
    for caveat in wording.get("caveats") or []:
        note(readable(caveat))
    if not codes and not reason:
        st.write("Reason: Not available from the API")


def _opportunity(opportunity, wording, not_suggested, customer_id):
    status = opportunity.get("status")
    product = opportunity.get("product_id")
    with st.container(border=True):
        st.markdown(f"### {PRODUCTS.get(product, 'Product name not available')}")
        if opportunity.get("needs_human_review"):
            badge("Needs human review: conflicting data", "REVIEW")
            _reasons(opportunity, wording, not_suggested)
            return
        badge(STATUSES.get(status, STATUSES["UNKNOWN"]), status)
        if status != "RECOMMENDED":
            _reasons(opportunity, wording, not_suggested)
            st.caption("Likelihood of interest: " + percent(opportunity.get("propensity")))
            st.caption("Confidence in this estimate: " + percent(opportunity.get("confidence")))
            st.caption("Interest and confidence are separate estimates. Neither is financial eligibility.")
            if status == "INSUFFICIENT_DATA":
                _impacts(opportunity, {})
            return
        if wording.get("headline"):
            st.markdown("#### " + readable(wording["headline"]))
        st.write(readable(wording.get("explanation")))
        interest, confidence = st.columns(2)
        with interest:
            st.metric("Likelihood of interest", percent(opportunity.get("propensity")))
            st.caption("Estimated chance of taking up this product during the outcome window; not financial eligibility.")
        with confidence:
            st.metric("Confidence in this estimate", percent(opportunity.get("confidence")))
            st.caption("How confident the system is in this estimate; separate from interest and financial eligibility.")
        st.markdown("#### Why we suggested this")
        reasons = opportunity.get("reason_codes") or []
        for code in reasons:
            st.write(code_text(code))
        if not reasons:
            st.write("Reasons: Not available")
        _evidence(opportunity)
        _impacts(opportunity, wording)
        for code in opportunity.get("data_quality_codes") or []:
            note(code_text(code))
        for caveat in wording.get("caveats") or []:
            note(readable(caveat))
        st.caption("Model version: " + str(opportunity.get("model_version") or NA))
        # Fail closed if the review flag is absent. Never use the LLM's action field.
        action = opportunity.get("action")
        if action and opportunity.get("needs_human_review") is False:
            if st.button(readable(action), type="primary", key=f"action_{customer_id}_{product}"):
                st.toast("Recorded (demo)")


def render(customer_id, use_llm):
    if not customer_id:
        st.info("Enter a customer ID or choose one in the sidebar.")
        return
    with st.spinner("Loading customer insights… AI wording may take a few seconds." if use_llm else "Loading customer insights…"):
        profile = api.profile(customer_id)
        payload = api.insights(customer_id, use_llm)
    recommendation = payload.get("recommendation")
    if not isinstance(recommendation, dict) or not isinstance(recommendation.get("opportunities"), list):
        raise api.APIError("The API did not return a complete customer recommendation.")
    if not profile.get("customer_id"):
        raise api.APIError("The API did not return a customer profile.")
    insight = payload.get("insight") or {}
    response = insight.get("response") or {}
    wording = {item.get("opportunity"): item for item in response.get("insights") or []}
    not_suggested = {item.get("opportunity"): item for item in response.get("not_suggested") or []}
    _profile(profile, recommendation)
    st.subheader("Opportunities")
    if recommendation.get("eligibility_note"):
        st.info(recommendation["eligibility_note"])
    else:
        note("Eligibility note: Not available from the API")
    order = {"RECOMMENDED": 0, "INSUFFICIENT_DATA": 1, "NOT_RECOMMENDED": 2, "RULED_OUT": 3}
    opportunities = sorted(recommendation["opportunities"], key=lambda item: order.get(item.get("status"), 4))
    ruled_out = []
    for opportunity in opportunities:
        if opportunity.get("status") == "RULED_OUT" and not opportunity.get("needs_human_review"):
            ruled_out.append(opportunity)
            continue
        key = opportunity.get("opportunity")
        _opportunity(opportunity, wording.get(key, {}), not_suggested.get(key, {}), customer_id)
    if ruled_out:
        st.markdown("#### Not suggested")
        for opportunity in ruled_out:
            st.markdown("**" + PRODUCTS.get(opportunity.get("product_id"), "Product name not available") + "**")
            _reasons(opportunity, {}, not_suggested.get(opportunity.get("opportunity"), {}))
    if not opportunities:
        st.write("No opportunities returned by the API.")
    st.caption(recommendation.get("eligibility_note") or "Eligibility note: Not available from the API")
    path = insight.get("path")
    badge("AI-written, fact-checked" if path in ("llm", "llm_retry") else
          "Standard wording" if path == "template" else "Wording source not available")
    with st.expander("Recommendation dates and data sources"):
        st.write("Data cutoff: " + uk_date(recommendation.get("data_cutoff")))
        st.write("Generated: " + uk_timestamp(recommendation.get("generated_at")))
        dates = recommendation.get("data_timestamps") or {}
        if dates:
            st.table([{"Source": DATES.get(key, readable(key)), "As of": uk_date(value)} for key, value in dates.items()])
        else:
            st.write("Data timestamps: Not available")
