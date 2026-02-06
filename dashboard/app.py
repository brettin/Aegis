"""
Streamlit dashboard for Aegis - Calibrated Hypothesis Landscape.

Displays experiment progress, calibration curves, hypothesis clusters,
and analysis results.
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime

from src.config import load_config, set_config
from src.models import (
    get_session, Run, Question, Response, Cluster, CalibrationResult
)
from src.queue import JobQueue
from src.discovery import EndpointDiscovery

# Page config
st.set_page_config(
    page_title="Aegis - Calibrated Hypothesis Landscape",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load config
@st.cache_resource
def get_config():
    config = load_config()
    set_config(config)
    return config

config = get_config()

# Database session
@st.cache_resource
def get_db_session():
    return get_session(config)

session = get_db_session()


def get_runs():
    """Get all experiment runs."""
    return session.query(Run).order_by(Run.created_at.desc()).all()


def get_queue_stats(run_id=None):
    """Get current queue statistics."""
    try:
        queue = JobQueue(config)
        return queue.get_stats(run_id)
    except Exception:
        return {}


def get_endpoint_status():
    """Get current endpoint status."""
    try:
        discovery = EndpointDiscovery(config)
        endpoints = discovery.get_all_endpoints()
        healthy = [e for e in endpoints if e.status == "healthy"]
        return {
            "total": len(endpoints),
            "healthy": len(healthy),
            "endpoints": endpoints
        }
    except Exception:
        return {"total": 0, "healthy": 0, "endpoints": []}


# Sidebar
st.sidebar.title("🔬 Aegis")
st.sidebar.markdown("Calibrated Hypothesis Landscape")

# Run selector
runs = get_runs()
run_options = {f"{r.name} (ID: {r.id})": r.id for r in runs}

if run_options:
    selected_run_name = st.sidebar.selectbox(
        "Select Run",
        options=list(run_options.keys()),
        index=0
    )
    selected_run_id = run_options[selected_run_name]
    selected_run = session.query(Run).filter(Run.id == selected_run_id).first()
else:
    selected_run = None
    st.sidebar.warning("No runs found. Start an experiment first.")

# Navigation
page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Calibration", "Hypotheses", "Model Analysis", "Scale Analysis"]
)

# Auto-refresh
auto_refresh = st.sidebar.checkbox("Auto-refresh (5s)", value=False)
if auto_refresh:
    st.rerun()


# Main content
if page == "Overview":
    st.title("📊 Experiment Overview")
    
    # Endpoint status
    col1, col2, col3, col4 = st.columns(4)
    
    endpoint_status = get_endpoint_status()
    
    with col1:
        st.metric("Endpoints Available", endpoint_status["healthy"])
    
    if selected_run:
        queue_stats = get_queue_stats(selected_run.id)
        
        with col2:
            st.metric("Jobs Completed", queue_stats.get("run_completed", 0))
        
        with col3:
            total = selected_run.total_jobs or 0
            completed = queue_stats.get("run_completed", 0)
            pct = (completed / total * 100) if total > 0 else 0
            st.metric("Progress", f"{pct:.1f}%")
        
        with col4:
            st.metric("Failed", queue_stats.get("run_failed", 0))
        
        # Run details
        st.subheader("Run Details")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(f"**Name:** {selected_run.name}")
            st.markdown(f"**Status:** {selected_run.status}")
            st.markdown(f"**Created:** {selected_run.created_at}")
            if selected_run.started_at:
                st.markdown(f"**Started:** {selected_run.started_at}")
            if selected_run.completed_at:
                st.markdown(f"**Completed:** {selected_run.completed_at}")
        
        with col2:
            st.markdown(f"**Total Questions:** {selected_run.total_questions}")
            st.markdown(f"**Total Jobs:** {selected_run.total_jobs}")
            
            if selected_run.config:
                st.markdown(f"**Endpoints Used:** {selected_run.config.get('endpoints', 'N/A')}")
                families = selected_run.config.get('model_families', [])
                st.markdown(f"**Model Families:** {', '.join(families) if families else 'N/A'}")
        
        # Progress over time (if we had timestamps)
        responses = session.query(Response).filter(Response.run_id == selected_run.id).all()
        
        if responses:
            st.subheader("Response Summary")
            
            # By model family
            family_counts = {}
            for r in responses:
                family_counts[r.model_family] = family_counts.get(r.model_family, 0) + 1
            
            df_families = pd.DataFrame([
                {"Model Family": k, "Count": v}
                for k, v in family_counts.items()
            ])
            
            fig = px.bar(df_families, x="Model Family", y="Count", 
                        title="Responses by Model Family")
            st.plotly_chart(fig, use_container_width=True)
    
    # Endpoint details
    st.subheader("Endpoint Status")
    
    if endpoint_status["endpoints"]:
        endpoint_data = []
        for ep in endpoint_status["endpoints"]:
            endpoint_data.append({
                "Service ID": ep.service_id,
                "Model": ep.model,
                "Family": ep.model_family,
                "Host": ep.host,
                "Port": ep.port,
                "Status": ep.status,
            })
        
        df_endpoints = pd.DataFrame(endpoint_data)
        st.dataframe(df_endpoints, use_container_width=True)
    else:
        st.info("No endpoints registered")


elif page == "Calibration":
    st.title("📈 Calibration Analysis")
    
    if not selected_run:
        st.warning("Select a run to view calibration results")
    else:
        # Get calibration results
        cal_results = session.query(CalibrationResult).filter(
            CalibrationResult.run_id == selected_run.id
        ).all()
        
        if not cal_results:
            st.info("No calibration results available yet. Run analysis first.")
        else:
            # Aggregate curve
            aggregate = [c for c in cal_results if c.model_family is None]
            by_family = {}
            for c in cal_results:
                if c.model_family:
                    if c.model_family not in by_family:
                        by_family[c.model_family] = []
                    by_family[c.model_family].append(c)
            
            # Plot aggregate calibration curve
            st.subheader("Aggregate Calibration Curve")
            st.markdown("*How well does model agreement predict correctness?*")
            
            if aggregate:
                df_agg = pd.DataFrame([
                    {
                        "Agreement": c.agreement_bucket,
                        "Accuracy": c.accuracy,
                        "CI Low": c.accuracy_ci_low,
                        "CI High": c.accuracy_ci_high,
                        "Samples": c.sample_count
                    }
                    for c in aggregate
                ])
                
                fig = go.Figure()
                
                # Perfect calibration line
                fig.add_trace(go.Scatter(
                    x=[0, 1], y=[0, 1],
                    mode='lines',
                    name='Perfect Calibration',
                    line=dict(dash='dash', color='gray')
                ))
                
                # Actual calibration
                fig.add_trace(go.Scatter(
                    x=df_agg["Agreement"],
                    y=df_agg["Accuracy"],
                    mode='lines+markers',
                    name='Observed',
                    line=dict(color='blue'),
                    error_y=dict(
                        type='data',
                        symmetric=False,
                        array=df_agg["CI High"] - df_agg["Accuracy"],
                        arrayminus=df_agg["Accuracy"] - df_agg["CI Low"]
                    )
                ))
                
                fig.update_layout(
                    xaxis_title="Agreement Level",
                    yaxis_title="Accuracy",
                    xaxis=dict(range=[0, 1]),
                    yaxis=dict(range=[0, 1])
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # R² metric
                # Compute correlation
                if len(df_agg) >= 2:
                    corr = np.corrcoef(df_agg["Agreement"], df_agg["Accuracy"])[0, 1]
                    r_squared = corr ** 2 if not np.isnan(corr) else 0
                    st.metric("Calibration R²", f"{r_squared:.3f}")
            
            # Per-family curves
            if by_family:
                st.subheader("Calibration by Model Family")
                
                fig = go.Figure()
                
                colors = px.colors.qualitative.Set1
                
                for i, (family, points) in enumerate(by_family.items()):
                    df_family = pd.DataFrame([
                        {"Agreement": c.agreement_bucket, "Accuracy": c.accuracy}
                        for c in points
                    ]).sort_values("Agreement")
                    
                    fig.add_trace(go.Scatter(
                        x=df_family["Agreement"],
                        y=df_family["Accuracy"],
                        mode='lines+markers',
                        name=family,
                        line=dict(color=colors[i % len(colors)])
                    ))
                
                # Perfect calibration
                fig.add_trace(go.Scatter(
                    x=[0, 1], y=[0, 1],
                    mode='lines',
                    name='Perfect',
                    line=dict(dash='dash', color='gray')
                ))
                
                fig.update_layout(
                    xaxis_title="Agreement Level",
                    yaxis_title="Accuracy",
                    xaxis=dict(range=[0, 1]),
                    yaxis=dict(range=[0, 1])
                )
                
                st.plotly_chart(fig, use_container_width=True)


elif page == "Hypotheses":
    st.title("🧬 Hypothesis Landscape")
    
    if not selected_run:
        st.warning("Select a run to view hypotheses")
    else:
        # Get questions
        questions = session.query(Question).all()
        
        # Question selector
        question_options = {
            f"{q.text[:80]}..." if len(q.text) > 80 else q.text: q.id
            for q in questions
        }
        
        if question_options:
            selected_q_text = st.selectbox(
                "Select Question",
                options=list(question_options.keys())
            )
            selected_q_id = question_options[selected_q_text]
            selected_question = session.query(Question).filter(Question.id == selected_q_id).first()
            
            st.markdown("---")
            st.markdown(f"**Question:** {selected_question.text}")
            
            if selected_question.question_type == "calibration":
                st.markdown(f"**Type:** Calibration (known answer)")
                st.markdown(f"**Ground Truth:** {selected_question.ground_truth}")
            else:
                st.markdown(f"**Type:** Open research question")
            
            # Get clusters for this question
            clusters = session.query(Cluster).filter(
                Cluster.run_id == selected_run.id,
                Cluster.question_id == selected_q_id
            ).order_by(Cluster.member_count.desc()).all()
            
            if clusters:
                st.subheader("Hypothesis Clusters")
                st.markdown("*Grouped by semantic similarity, ranked by calibrated confidence*")
                
                for i, cluster in enumerate(clusters):
                    with st.expander(
                        f"Cluster {i+1}: {cluster.member_count} responses "
                        f"({cluster.agreement_pct:.1f}% agreement) - "
                        f"Confidence: {cluster.calibrated_confidence*100:.0f}% "
                        f"[{cluster.confidence_interval_low*100:.0f}-{cluster.confidence_interval_high*100:.0f}%]",
                        expanded=(i == 0)
                    ):
                        st.markdown("**Representative Hypothesis:**")
                        st.markdown(f"> {cluster.representative_hypothesis}")
                        
                        # Model family breakdown
                        if cluster.model_family_counts:
                            st.markdown("**Model Family Breakdown:**")
                            df_families = pd.DataFrame([
                                {"Family": k, "Count": v}
                                for k, v in cluster.model_family_counts.items()
                            ])
                            fig = px.pie(df_families, values="Count", names="Family")
                            fig.update_layout(height=200, margin=dict(t=0, b=0, l=0, r=0))
                            st.plotly_chart(fig, use_container_width=True)
            else:
                # Show raw responses if no clusters
                responses = session.query(Response).filter(
                    Response.run_id == selected_run.id,
                    Response.question_id == selected_q_id
                ).limit(20).all()
                
                if responses:
                    st.subheader("Sample Responses")
                    
                    for r in responses[:5]:
                        with st.expander(f"{r.model_name} ({r.persona}, T={r.temperature})"):
                            st.markdown(r.hypothesis or r.raw_response[:500])
                            if r.is_correct is not None:
                                st.markdown(f"**Correct:** {'✅' if r.is_correct else '❌'}")
                else:
                    st.info("No responses for this question yet")
        else:
            st.info("No questions loaded")


elif page == "Model Analysis":
    st.title("🤖 Model Family Analysis")
    
    if not selected_run:
        st.warning("Select a run to view model analysis")
    else:
        # Get responses
        responses = session.query(Response).filter(
            Response.run_id == selected_run.id,
            Response.is_correct.isnot(None)
        ).all()
        
        if not responses:
            st.info("No calibration responses available")
        else:
            # Compute per-family metrics
            by_family = {}
            for r in responses:
                if r.model_family not in by_family:
                    by_family[r.model_family] = {"correct": 0, "total": 0, "confidences": []}
                by_family[r.model_family]["total"] += 1
                if r.is_correct:
                    by_family[r.model_family]["correct"] += 1
                if r.confidence:
                    by_family[r.model_family]["confidences"].append(r.confidence)
            
            # Build comparison table
            family_data = []
            for family, stats in by_family.items():
                accuracy = stats["correct"] / stats["total"] if stats["total"] > 0 else 0
                mean_conf = np.mean(stats["confidences"]) if stats["confidences"] else 5
                overconfidence = (mean_conf / 10) - accuracy
                
                family_data.append({
                    "Model Family": family,
                    "Accuracy": accuracy,
                    "Sample Count": stats["total"],
                    "Mean Confidence": mean_conf,
                    "Overconfidence": overconfidence
                })
            
            df_families = pd.DataFrame(family_data)
            
            # Accuracy comparison
            st.subheader("Accuracy by Model Family")
            
            fig = px.bar(
                df_families.sort_values("Accuracy", ascending=False),
                x="Model Family",
                y="Accuracy",
                color="Accuracy",
                color_continuous_scale="RdYlGn"
            )
            fig.update_layout(yaxis=dict(range=[0, 1]))
            st.plotly_chart(fig, use_container_width=True)
            
            # Calibration comparison
            st.subheader("Confidence vs Accuracy (Calibration)")
            
            fig = go.Figure()
            
            for _, row in df_families.iterrows():
                fig.add_trace(go.Scatter(
                    x=[row["Mean Confidence"] / 10],
                    y=[row["Accuracy"]],
                    mode='markers+text',
                    name=row["Model Family"],
                    text=[row["Model Family"]],
                    textposition="top center",
                    marker=dict(size=15)
                ))
            
            # Perfect calibration line
            fig.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1],
                mode='lines',
                name='Perfect Calibration',
                line=dict(dash='dash', color='gray')
            ))
            
            fig.update_layout(
                xaxis_title="Mean Self-Reported Confidence",
                yaxis_title="Actual Accuracy",
                xaxis=dict(range=[0, 1]),
                yaxis=dict(range=[0, 1])
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Detailed table
            st.subheader("Detailed Metrics")
            
            df_display = df_families.copy()
            df_display["Accuracy"] = df_display["Accuracy"].apply(lambda x: f"{x:.1%}")
            df_display["Mean Confidence"] = df_display["Mean Confidence"].apply(lambda x: f"{x:.1f}/10")
            df_display["Overconfidence"] = df_display["Overconfidence"].apply(
                lambda x: f"+{x:.1%}" if x > 0 else f"{x:.1%}"
            )
            
            st.dataframe(df_display, use_container_width=True)


elif page == "Scale Analysis":
    st.title("📐 Scale Analysis")
    st.markdown("*How do metrics change as we add more endpoints/responses?*")
    
    if not selected_run:
        st.warning("Select a run to view scale analysis")
    else:
        responses = session.query(Response).filter(
            Response.run_id == selected_run.id,
            Response.is_correct.isnot(None)
        ).all()
        
        if len(responses) < 50:
            st.info("Need more responses for scale analysis (at least 50)")
        else:
            st.info("Scale analysis shows how calibration quality improves with more data points.")
            
            # Simulate scale analysis
            from src.analysis.calibrate import compute_scale_effects
            
            scale_points = [10, 25, 50, 100, 250, 500, 1000]
            scale_points = [s for s in scale_points if s <= len(responses)]
            
            with st.spinner("Computing scale effects..."):
                scale_results = compute_scale_effects(responses, scale_points)
            
            if scale_results:
                df_scale = pd.DataFrame(scale_results)
                
                # R² vs scale
                fig = px.line(
                    df_scale,
                    x="sample_size",
                    y="r_squared",
                    markers=True,
                    title="Calibration Quality vs Sample Size"
                )
                fig.update_layout(
                    xaxis_title="Number of Responses",
                    yaxis_title="Calibration R²",
                    xaxis_type="log"
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Summary
                if len(df_scale) >= 2:
                    improvement = df_scale.iloc[-1]["r_squared"] - df_scale.iloc[0]["r_squared"]
                    st.metric(
                        "R² Improvement",
                        f"+{improvement:.3f}",
                        f"From {df_scale.iloc[0]['sample_size']} to {df_scale.iloc[-1]['sample_size']} samples"
                    )


# Footer
st.sidebar.markdown("---")
st.sidebar.markdown(
    f"*Last updated: {datetime.now().strftime('%H:%M:%S')}*"
)
