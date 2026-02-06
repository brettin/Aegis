#!/usr/bin/env python3
"""
Main orchestration script for running Aegis experiments.

This script:
1. Discovers available vLLM endpoints
2. Loads questions (calibration + open)
3. Creates jobs for all question × endpoint × persona × temperature combinations
4. Runs workers to process jobs
5. Performs analysis (embedding, clustering, calibration)
6. Saves results to database
"""

import argparse
import asyncio
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import load_config, set_config, AegisConfig
from src.discovery import EndpointDiscovery
from src.queue import JobQueue, create_job
from src.models import (
    init_db, get_session, create_run, get_run,
    Run, Question, Response, Cluster, CalibrationResult
)
from src.mcq_loader import (
    load_mcq_file, load_mcq_directory, import_mcqs_to_db,
    load_open_questions, get_calibration_questions, get_open_questions
)
from src.prompts import get_all_personas
from src.worker import run_workers, ResultSaver
from src.analysis import HypothesisEmbedder, HypothesisClusterer, CalibrationAnalyzer


def setup_database(config: AegisConfig, reset: bool = False) -> None:
    """Initialize or reset the database."""
    if reset:
        from src.models import reset_db
        print("Resetting database...")
        reset_db(config)
    else:
        print("Initializing database...")
        init_db(config)


def load_questions(
    session,
    mcq_path: Optional[str],
    open_questions_path: Optional[str],
    max_calibration: Optional[int] = None
) -> tuple:
    """Load questions into database."""
    calibration_count = 0
    open_count = 0
    
    # Check if questions already exist
    existing_cal = session.query(Question).filter(Question.question_type == "calibration").count()
    existing_open = session.query(Question).filter(Question.question_type == "open").count()
    
    if existing_cal > 0 or existing_open > 0:
        print(f"Found existing questions: {existing_cal} calibration, {existing_open} open")
        return existing_cal, existing_open
    
    # Load calibration MCQs
    if mcq_path:
        path = Path(mcq_path)
        if path.is_file():
            mcqs = load_mcq_file(str(path))
        elif path.is_dir():
            mcqs = load_mcq_directory(str(path))
        else:
            print(f"Warning: MCQ path not found: {mcq_path}")
            mcqs = []
        
        if max_calibration and len(mcqs) > max_calibration:
            print(f"Limiting to {max_calibration} calibration questions")
            mcqs = mcqs[:max_calibration]
        
        calibration_count = import_mcqs_to_db(session, mcqs, "calibration")
        print(f"Loaded {calibration_count} calibration questions")
    
    # Load open questions
    if open_questions_path:
        path = Path(open_questions_path)
        if path.exists():
            open_count = load_open_questions(str(path), session)
            print(f"Loaded {open_count} open questions")
        else:
            print(f"Warning: Open questions path not found: {open_questions_path}")
    
    return calibration_count, open_count


def create_jobs(
    session,
    run: Run,
    endpoints: list,
    config: AegisConfig,
    calibration_only: bool = False,
    open_only: bool = False,
    max_jobs: Optional[int] = None
) -> list:
    """Create inference jobs for all combinations."""
    queue = JobQueue(config)
    
    # Get questions
    if open_only:
        questions = get_open_questions(session)
    elif calibration_only:
        questions = get_calibration_questions(session)
    else:
        questions = get_calibration_questions(session) + get_open_questions(session)
    
    if not questions:
        print("No questions found!")
        return []
    
    print(f"Creating jobs for {len(questions)} questions × {len(endpoints)} endpoints")
    
    personas = list(get_all_personas().keys())
    temperatures = config.experiment.temperatures
    
    jobs = []
    total_combinations = len(questions) * len(endpoints) * len(personas) * len(temperatures)
    
    print(f"Total job combinations: {total_combinations}")
    
    if max_jobs and total_combinations > max_jobs:
        print(f"Limiting to {max_jobs} jobs")
    
    job_count = 0
    for question in questions:
        for endpoint in endpoints:
            for persona in personas:
                for temp in temperatures:
                    if max_jobs and job_count >= max_jobs:
                        break
                    
                    job = create_job(
                        run_id=run.id,
                        question_id=question.id,
                        question_text=question.text,
                        question_type=question.question_type,
                        endpoint_id=endpoint.service_id,
                        endpoint_url=endpoint.chat_url,
                        model_name=endpoint.model,
                        model_family=endpoint.model_family,
                        persona=persona,
                        temperature=temp,
                        ground_truth=question.ground_truth
                    )
                    jobs.append(job)
                    job_count += 1
                
                if max_jobs and job_count >= max_jobs:
                    break
            if max_jobs and job_count >= max_jobs:
                break
        if max_jobs and job_count >= max_jobs:
            break
    
    # Enqueue jobs
    print(f"Enqueueing {len(jobs)} jobs...")
    queue.enqueue_batch(jobs)
    
    # Update run
    run.total_jobs = len(jobs)
    run.total_questions = len(questions)
    session.commit()
    
    return jobs


def run_analysis(session, run: Run, config: AegisConfig) -> None:
    """Run post-processing analysis."""
    print("\n" + "="*60)
    print("Running analysis...")
    print("="*60)
    
    # Get all responses for this run
    responses = session.query(Response).filter(Response.run_id == run.id).all()
    
    if not responses:
        print("No responses to analyze")
        return
    
    print(f"Analyzing {len(responses)} responses...")
    
    # 1. Embed all responses
    print("\n1. Computing embeddings...")
    embedder = HypothesisEmbedder(config)
    
    # Batch embed
    hypotheses = [r.hypothesis or "" for r in responses]
    embeddings = embedder.embed_batch(hypotheses)
    
    # Save embeddings to responses
    for i, response in enumerate(responses):
        response.embedding = embeddings[i].tolist()
    session.commit()
    print(f"   Embedded {len(responses)} responses")
    
    # 2. Compute calibration curves
    print("\n2. Computing calibration curves...")
    calibration_responses = [r for r in responses if r.is_correct is not None]
    
    if calibration_responses:
        analyzer = CalibrationAnalyzer(config)
        curves = analyzer.compute_calibration_curve(calibration_responses, by_model_family=True)
        
        # Save calibration results
        for model_family, curve in curves.items():
            for point in curve.points:
                cal_result = CalibrationResult(
                    run_id=run.id,
                    agreement_bucket=point.agreement_bucket,
                    accuracy=point.accuracy,
                    sample_count=point.sample_count,
                    accuracy_ci_low=point.accuracy_ci_low,
                    accuracy_ci_high=point.accuracy_ci_high,
                    model_family=model_family
                )
                session.add(cal_result)
        
        session.commit()
        
        # Print summary
        if None in curves:
            agg_curve = curves[None]
            print(f"   Aggregate calibration R²: {agg_curve.r_squared:.3f}")
        
        for family, curve in curves.items():
            if family is not None:
                print(f"   {family} calibration R²: {curve.r_squared:.3f}")
    else:
        print("   No calibration responses to analyze")
    
    # 3. Cluster responses by question
    print("\n3. Clustering hypotheses by question...")
    
    questions = session.query(Question).all()
    question_ids = {q.id for q in questions}
    
    clusterer = HypothesisClusterer(config)
    
    for q_id in question_ids:
        q_responses = [r for r in responses if r.question_id == q_id]
        
        if len(q_responses) < 5:
            continue
        
        # Get embeddings for this question's responses
        q_embeddings = embedder.embed_batch([r.hypothesis or "" for r in q_responses])
        
        # Cluster
        labels = clusterer.fit(q_embeddings)
        stats = clusterer.get_cluster_statistics(q_embeddings, q_responses)
        
        # Save clusters
        for stat in stats:
            if stat["is_noise"]:
                continue  # Skip noise cluster
            
            # Calibrate confidence if we have a curve
            calibrated_conf = stat["agreement_pct"] / 100
            ci_low = calibrated_conf * 0.8
            ci_high = min(1.0, calibrated_conf * 1.2)
            
            if None in curves if 'curves' in dir() else False:
                analyzer.fit_isotonic_model(curves[None])
                calibrated_conf, ci_low, ci_high = analyzer.calibrate_confidence(
                    stat["agreement_pct"] / 100
                )
            
            cluster = Cluster(
                run_id=run.id,
                question_id=q_id,
                cluster_label=stat["cluster_label"],
                member_count=stat["member_count"],
                agreement_pct=stat["agreement_pct"],
                representative_hypothesis=stat["representative_hypothesis"],
                centroid_embedding=stat["centroid"],
                calibrated_confidence=calibrated_conf,
                confidence_interval_low=ci_low,
                confidence_interval_high=ci_high,
                model_family_counts=stat["model_family_counts"]
            )
            session.add(cluster)
            
            # Update response cluster assignments
            for idx in clusterer.get_cluster_members(stat["cluster_label"]):
                if idx < len(q_responses):
                    q_responses[idx].cluster_id = cluster.id
    
    session.commit()
    print(f"   Created clusters for {len(question_ids)} questions")
    
    # 4. Update run status
    run.status = "completed"
    run.completed_at = datetime.utcnow()
    run.completed_jobs = session.query(Response).filter(Response.run_id == run.id).count()
    session.commit()
    
    print("\nAnalysis complete!")


async def main_async(args):
    """Async main function."""
    # Load config
    config_path = args.config if args.config else None
    config = load_config(config_path)
    set_config(config)
    
    # Override config from args
    if args.redis_host:
        config.redis.host = args.redis_host
    if args.redis_port:
        config.redis.port = args.redis_port
    
    print("="*60)
    print("Aegis - Calibrated Hypothesis Landscape")
    print("="*60)
    print(f"Config: {config_path or 'default'}")
    print(f"Redis: {config.redis.host}:{config.redis.port}")
    print()
    
    # Setup database
    setup_database(config, reset=args.reset_db)
    session = get_session(config)
    
    # Load questions
    mcq_path = args.mcq_path or str(config.base_path / "LD_MCQ")
    open_path = args.open_questions or str(config.base_path / "data" / "open_questions.json")
    
    cal_count, open_count = load_questions(
        session, mcq_path, open_path,
        max_calibration=args.max_calibration
    )
    
    if cal_count == 0 and open_count == 0:
        print("Error: No questions loaded")
        return 1
    
    # Discover endpoints
    print("\nDiscovering vLLM endpoints...")
    discovery = EndpointDiscovery(config)
    
    try:
        endpoints = discovery.wait_for_endpoints(
            min_count=args.min_endpoints,
            timeout=args.endpoint_timeout
        )
    except TimeoutError as e:
        print(f"Error: {e}")
        return 1
    
    print(f"Found {len(endpoints)} healthy endpoints:")
    for ep in endpoints:
        print(f"  - {ep.service_id}: {ep.model} ({ep.model_family})")
    
    # Create run
    run = create_run(
        session,
        name=args.name,
        description=args.description or f"Experiment run with {len(endpoints)} endpoints",
        config={
            "endpoints": len(endpoints),
            "model_families": list(set(ep.model_family for ep in endpoints)),
            "temperatures": config.experiment.temperatures,
            "personas": config.experiment.personas,
        }
    )
    print(f"\nCreated run: {run.name} (ID: {run.id})")
    
    # Create jobs
    jobs = create_jobs(
        session, run, endpoints, config,
        calibration_only=args.calibration_only,
        open_only=args.open_only,
        max_jobs=args.max_jobs
    )
    
    if not jobs:
        print("No jobs created")
        return 1
    
    # Update run status
    run.status = "running"
    run.started_at = datetime.utcnow()
    session.commit()
    
    # Run workers
    print(f"\nProcessing {len(jobs)} jobs with {args.num_workers} workers...")
    queue = JobQueue(config)
    
    def progress_callback(completed, total):
        pct = completed / total * 100 if total > 0 else 0
        print(f"\rProgress: {completed}/{total} ({pct:.1f}%)", end="", flush=True)
    
    # Create result saver
    result_saver = ResultSaver(session)
    
    start_time = time.time()
    
    stats = await run_workers(
        queue=queue,
        num_workers=args.num_workers,
        config=config,
        on_progress=progress_callback
    )
    
    result_saver.flush()
    
    elapsed = time.time() - start_time
    print(f"\n\nProcessed {stats['processed']} jobs in {elapsed:.1f}s")
    print(f"Errors: {stats['errors']}")
    
    # Run analysis
    if not args.skip_analysis:
        run_analysis(session, run, config)
    
    print(f"\nRun completed: {run.name} (ID: {run.id})")
    print(f"View results with: streamlit run dashboard/app.py")
    
    return 0


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Run Aegis experiment",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Run configuration
    parser.add_argument("--name", "-n", default=f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                        help="Name for this experiment run")
    parser.add_argument("--description", "-d", help="Description of the run")
    
    # Data paths
    parser.add_argument("--mcq-path", help="Path to MCQ JSON file or directory")
    parser.add_argument("--open-questions", help="Path to open questions JSON file")
    parser.add_argument("--config", "-c", help="Path to config.yaml")
    
    # Redis
    parser.add_argument("--redis-host", help="Redis host")
    parser.add_argument("--redis-port", type=int, help="Redis port")
    
    # Endpoints
    parser.add_argument("--min-endpoints", type=int, default=1,
                        help="Minimum number of endpoints required")
    parser.add_argument("--endpoint-timeout", type=int, default=300,
                        help="Timeout waiting for endpoints (seconds)")
    
    # Job limits
    parser.add_argument("--max-calibration", type=int,
                        help="Maximum number of calibration questions to use")
    parser.add_argument("--max-jobs", type=int,
                        help="Maximum number of jobs to create")
    parser.add_argument("--calibration-only", action="store_true",
                        help="Only run calibration questions")
    parser.add_argument("--open-only", action="store_true",
                        help="Only run open questions")
    
    # Workers
    parser.add_argument("--num-workers", type=int, default=4,
                        help="Number of concurrent workers")
    
    # Database
    parser.add_argument("--reset-db", action="store_true",
                        help="Reset database before running")
    
    # Analysis
    parser.add_argument("--skip-analysis", action="store_true",
                        help="Skip post-processing analysis")
    
    args = parser.parse_args()
    
    # Run async main
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
