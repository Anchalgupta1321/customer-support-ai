import streamlit as st
import traceback
from main_pipeline import process_ticket  # ✅ only import process_ticket

# -------------------------------
# 📝 REPORT BUILDER FUNCTION
# -------------------------------
def build_report(result, ticket_text):
    """Build a downloadable text report for the ticket analysis."""
    
    report = []
    report.append("===== Customer Support Ticket Analysis Report =====\n")
    
    report.append("=== Original Ticket ===")
    report.append(ticket_text + "\n")
    
    report.append("\n=== Classification ===")
    report.append(f"Topic: {result['topic']}")
    report.append(f"Sentiment: {result['sentiment']}")
    report.append(f"Urgency: {result['urgency']}\n")

    report.append("=== Priority & Routing ===")
    report.append(f"Priority Score: {result['priority_score']}")
    report.append(f"Assigned Team: {result['assigned_team']}\n")

    report.append("=== Extracted Entities ===")
    if result["entities"]:
        for k, v in result["entities"].items():
            report.append(f"{k}: {v}")
    else:
        report.append("No entities detected.")
    report.append("")

    report.append("=== Summary ===")
    report.append(result["summary"] + "\n")

    report.append("=== Suggested Response ===")
    report.append(result["suggested_response"] + "\n")

    report.append("=== Similar Tickets ===")
    if result["similar_tickets"]:
        for sim in result["similar_tickets"]:
            report.append(f"- Ticket ID: {sim.get('ticket_id', 'N/A')}")
            report.append(f"  Summary: {sim.get('summary', '')}")
            report.append(f"  Score: {sim.get('similarity', 0.0)}")
            report.append(f"  Text Excerpt: {sim.get('similar_text', '')[:200]}...\n")
    else:
        report.append("No similar tickets found.\n")

    return "\n".join(report)

# -------------------------------
# 🌟 Streamlit Page Configuration
# -------------------------------
st.set_page_config(
    page_title="Customer Support AI Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------
# 🎨 Custom Styling
# -------------------------------
st.markdown("""
    <style>
    .main {
        background-color: #F9FAFB;
    }
    div[data-testid="stSidebar"] {
        background-color: #1E293B;
        color: white;
    }
    h1, h2, h3 {
        color: #1E3A8A;
    }
    .stButton>button {
        background-color: #2563EB;
        color: white;
        border-radius: 10px;
        height: 3em;
        width: 100%;
        font-size: 1em;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #1E40AF;
        transform: scale(1.02);
    }
    </style>
""", unsafe_allow_html=True)

# -------------------------------
# 🧠 Model Initialization
# -------------------------------
st.sidebar.title("⚙️ Configuration")
st.sidebar.markdown("Customize how the AI processes tickets.")

st.sidebar.markdown("Customer Value is fixed to **Standard Tier**.")
customer_value = "standard" 

st.sidebar.info("""
### 🧠 About This App
This AI assistant performs:
- Ticket **classification** (topic, sentiment, urgency)  
- **Entity extraction** (NER)  
- **Summarization** of ticket text  
- **Automated response** generation  
- **Similarity search** (FAISS)  
- **Priority scoring & routing**
""")

# -------------------------------
# 🧾 Main Interface
# -------------------------------
st.title("🤖 Customer Support AI Assistant")
st.subheader("Transforming customer support with intelligent automation")

ticket_text = st.text_area(
    "📝 Paste or type your customer ticket below:",
    placeholder="Example: Hi, I’ve been charged twice for my invoice INV-1290. Please refund the extra $199.99 immediately.",
    height=180
)

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    run_btn = st.button("🚀 Analyze Ticket")

# -------------------------------
# 🔍 Run Pipeline
# -------------------------------
if run_btn:
    if not ticket_text.strip():
        st.warning("⚠️ Please enter a ticket description first.")
    else:
        try:
            with st.spinner("🤖 Processing ticket through AI pipeline..."):
                result = process_ticket(ticket_text, customer_value=customer_value)

            st.success("✅ Analysis complete!")

            # -------------------------------
            # 🎯 Classification Results
            # -------------------------------
            st.header("🎯 Classification Overview")
            colA, colB, colC = st.columns(3)
            colA.metric("🗂️ Topic", result["topic"])
            colB.metric("😊 Sentiment", result["sentiment"])
            colC.metric("🔥 Urgency", result["urgency"])

            # -------------------------------
            # ⚡ Priority & Routing
            # -------------------------------
            st.header("⚡ Priority & Routing")
            colP1, colP2 = st.columns(2)
            colP1.metric("⭐ Priority Score", result["priority_score"])
            colP2.metric("🏢 Assigned Team", result["assigned_team"])

            # -------------------------------
            # 🧠 Key Entities
            # -------------------------------
            st.header("🧠 Extracted Entities")
            if result["entities"]:
                with st.expander("📋 View Detected Entities", expanded=True):
                    for label, ent in result["entities"].items():
                        st.markdown(f"- **{label}** → `{ent}`")
            else:
                st.info("No entities detected in this ticket.")

            # -------------------------------
            # 📝 Summary
            # -------------------------------
            st.header("📝 Ticket Summary")
            st.markdown(f"> {result['summary']}")

            # -------------------------------
            # 💬 Suggested Response
            # -------------------------------
            st.header("💬 Suggested AI Response")
            if result["suggested_response"].strip():
                st.success(result["suggested_response"])
            else:
                st.info("No automated response generated for this ticket.")

            # -------------------------------
            # 📚 Similar Tickets
            # -------------------------------
            st.header("📚 Similar Historical Tickets")
            if result["similar_tickets"]:
                for i, sim in enumerate(result["similar_tickets"], 1):
                    with st.expander(f"🪄 Similar Ticket #{i} (score: {sim['similarity']:.2f})"):
                        st.markdown(f"**Ticket ID:** {sim['ticket_id']}")
                        st.markdown(f"**Summary:** {sim['summary']}")
                        st.markdown(f"**Resolution:** {sim['resolution']}")
                        st.markdown(f"**Excerpt:** {sim['similar_text'][:500]}...")
            else:
                st.info("No similar tickets found in historical data.")

        except Exception as e:
            st.error(f"❌ An error occurred while processing the ticket:\n\n```\n{e}\n```")
            st.text("Traceback:")
            st.code(traceback.format_exc())
            
        # -------------------------------
        # 📥 Download Report
        # -------------------------------
        st.header("📥 Download Report")

        report_text = build_report(result, ticket_text)

        st.download_button(
            label="📄 Download Analysis Report",
            data=report_text,
            file_name="ticket_analysis_report.txt",
            mime="text/plain"
        )


# -------------------------------
# 📞 Footer
# -------------------------------
st.markdown("---")
st.caption("Developed with ❤️ using Streamlit & Transformers | © 2025 Smart Support AI")

