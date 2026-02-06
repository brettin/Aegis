"""
Redis-based job queue for distributing inference requests.

Uses Redis lists for reliable FIFO queue with atomic operations.
"""

import redis
import json
import time
import uuid
from dataclasses import dataclass, asdict
from typing import Optional, List, Dict, Any
from enum import Enum
from .config import get_config, AegisConfig


class JobStatus(Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class InferenceJob:
    """Represents a single inference job."""
    job_id: str
    run_id: int
    question_id: int
    question_text: str
    question_type: str  # "calibration" or "open"
    endpoint_id: str
    endpoint_url: str
    model_name: str
    model_family: str
    persona: str
    temperature: float
    ground_truth: Optional[str] = None  # For calibration questions
    status: str = JobStatus.PENDING.value
    created_at: float = None
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    error: Optional[str] = None
    
    def __post_init__(self):
        if self.created_at is None:
            self.created_at = time.time()
    
    def to_json(self) -> str:
        """Serialize to JSON."""
        return json.dumps(asdict(self))
    
    @classmethod
    def from_json(cls, data: str) -> 'InferenceJob':
        """Deserialize from JSON."""
        return cls(**json.loads(data))


@dataclass
class JobResult:
    """Result of an inference job."""
    job_id: str
    run_id: int
    question_id: int
    endpoint_id: str
    model_name: str
    model_family: str
    persona: str
    temperature: float
    hypothesis: str
    assumptions: str
    confidence: int  # 1-10
    is_correct: Optional[bool]  # None for open questions
    raw_response: str
    latency_ms: int
    created_at: float
    
    def to_json(self) -> str:
        """Serialize to JSON."""
        return json.dumps(asdict(self))
    
    @classmethod
    def from_json(cls, data: str) -> 'JobResult':
        """Deserialize from JSON."""
        return cls(**json.loads(data))


class JobQueue:
    """
    Redis-based job queue for managing inference requests.
    
    Uses Redis lists with LPUSH/BRPOP for reliable FIFO queuing.
    """
    
    # Queue key names
    PENDING_QUEUE = "aegis:jobs:pending"
    PROCESSING_SET = "aegis:jobs:processing"
    COMPLETED_LIST = "aegis:jobs:completed"
    FAILED_LIST = "aegis:jobs:failed"
    RESULTS_HASH = "aegis:results"
    STATS_HASH = "aegis:stats"
    
    def __init__(self, config: Optional[AegisConfig] = None):
        """
        Initialize job queue.
        
        Args:
            config: Optional AegisConfig. If None, uses global config.
        """
        self.config = config or get_config()
        self.redis_client = redis.Redis(
            host=self.config.redis.host,
            port=self.config.redis.port,
            db=self.config.redis.db,
            decode_responses=True
        )
    
    def enqueue(self, job: InferenceJob) -> str:
        """
        Add a job to the pending queue.
        
        Args:
            job: InferenceJob to enqueue
        
        Returns:
            Job ID
        """
        self.redis_client.lpush(self.PENDING_QUEUE, job.to_json())
        self.redis_client.hincrby(self.STATS_HASH, "total_enqueued", 1)
        self.redis_client.hincrby(self.STATS_HASH, f"run:{job.run_id}:enqueued", 1)
        return job.job_id
    
    def enqueue_batch(self, jobs: List[InferenceJob]) -> List[str]:
        """
        Add multiple jobs to the pending queue.
        
        Args:
            jobs: List of InferenceJob objects
        
        Returns:
            List of job IDs
        """
        if not jobs:
            return []
        
        pipeline = self.redis_client.pipeline()
        for job in jobs:
            pipeline.lpush(self.PENDING_QUEUE, job.to_json())
        
        pipeline.hincrby(self.STATS_HASH, "total_enqueued", len(jobs))
        
        # Group by run_id for stats
        run_counts: Dict[int, int] = {}
        for job in jobs:
            run_counts[job.run_id] = run_counts.get(job.run_id, 0) + 1
        
        for run_id, count in run_counts.items():
            pipeline.hincrby(self.STATS_HASH, f"run:{run_id}:enqueued", count)
        
        pipeline.execute()
        return [job.job_id for job in jobs]
    
    def dequeue(self, timeout: int = 0) -> Optional[InferenceJob]:
        """
        Get next job from the queue.
        
        Args:
            timeout: Seconds to wait for job (0 = no wait)
        
        Returns:
            InferenceJob or None if queue is empty
        """
        if timeout > 0:
            result = self.redis_client.brpop(self.PENDING_QUEUE, timeout=timeout)
        else:
            result = self.redis_client.rpop(self.PENDING_QUEUE)
        
        if result is None:
            return None
        
        # brpop returns (key, value), rpop returns just value
        job_data = result[1] if isinstance(result, tuple) else result
        job = InferenceJob.from_json(job_data)
        job.status = JobStatus.PROCESSING.value
        job.started_at = time.time()
        
        # Track processing job
        self.redis_client.sadd(self.PROCESSING_SET, job.job_id)
        self.redis_client.hincrby(self.STATS_HASH, "total_processing", 1)
        
        return job
    
    def complete(self, job: InferenceJob, result: JobResult) -> None:
        """
        Mark a job as completed and store its result.
        
        Args:
            job: The completed job
            result: The job result
        """
        job.status = JobStatus.COMPLETED.value
        job.completed_at = time.time()
        
        pipeline = self.redis_client.pipeline()
        
        # Remove from processing, add to completed
        pipeline.srem(self.PROCESSING_SET, job.job_id)
        pipeline.lpush(self.COMPLETED_LIST, job.job_id)
        
        # Store result
        pipeline.hset(self.RESULTS_HASH, job.job_id, result.to_json())
        
        # Update stats
        pipeline.hincrby(self.STATS_HASH, "total_processing", -1)
        pipeline.hincrby(self.STATS_HASH, "total_completed", 1)
        pipeline.hincrby(self.STATS_HASH, f"run:{job.run_id}:completed", 1)
        
        pipeline.execute()
    
    def fail(self, job: InferenceJob, error: str) -> None:
        """
        Mark a job as failed.
        
        Args:
            job: The failed job
            error: Error message
        """
        job.status = JobStatus.FAILED.value
        job.completed_at = time.time()
        job.error = error
        
        pipeline = self.redis_client.pipeline()
        
        # Remove from processing, add to failed
        pipeline.srem(self.PROCESSING_SET, job.job_id)
        pipeline.lpush(self.FAILED_LIST, job.to_json())
        
        # Update stats
        pipeline.hincrby(self.STATS_HASH, "total_processing", -1)
        pipeline.hincrby(self.STATS_HASH, "total_failed", 1)
        pipeline.hincrby(self.STATS_HASH, f"run:{job.run_id}:failed", 1)
        
        pipeline.execute()
    
    def requeue_failed(self, job_id: str) -> bool:
        """
        Requeue a failed job.
        
        Args:
            job_id: ID of failed job to requeue
        
        Returns:
            True if job was requeued
        """
        # Find job in failed list
        failed_jobs = self.redis_client.lrange(self.FAILED_LIST, 0, -1)
        
        for job_json in failed_jobs:
            job = InferenceJob.from_json(job_json)
            if job.job_id == job_id:
                # Remove from failed list
                self.redis_client.lrem(self.FAILED_LIST, 1, job_json)
                
                # Reset and requeue
                job.status = JobStatus.PENDING.value
                job.started_at = None
                job.completed_at = None
                job.error = None
                
                self.enqueue(job)
                return True
        
        return False
    
    def get_result(self, job_id: str) -> Optional[JobResult]:
        """Get result for a completed job."""
        result_json = self.redis_client.hget(self.RESULTS_HASH, job_id)
        if result_json:
            return JobResult.from_json(result_json)
        return None
    
    def get_stats(self, run_id: Optional[int] = None) -> Dict[str, int]:
        """
        Get queue statistics.
        
        Args:
            run_id: Optional run ID to get stats for specific run
        
        Returns:
            Dictionary of statistics
        """
        stats = {
            "pending": self.redis_client.llen(self.PENDING_QUEUE),
            "processing": self.redis_client.scard(self.PROCESSING_SET),
            "completed": self.redis_client.llen(self.COMPLETED_LIST),
            "failed": self.redis_client.llen(self.FAILED_LIST),
        }
        
        # Get totals from stats hash
        all_stats = self.redis_client.hgetall(self.STATS_HASH)
        stats["total_enqueued"] = int(all_stats.get("total_enqueued", 0))
        stats["total_completed"] = int(all_stats.get("total_completed", 0))
        stats["total_failed"] = int(all_stats.get("total_failed", 0))
        
        if run_id is not None:
            stats["run_enqueued"] = int(all_stats.get(f"run:{run_id}:enqueued", 0))
            stats["run_completed"] = int(all_stats.get(f"run:{run_id}:completed", 0))
            stats["run_failed"] = int(all_stats.get(f"run:{run_id}:failed", 0))
        
        return stats
    
    def clear_queue(self, run_id: Optional[int] = None) -> None:
        """
        Clear all queue data.
        
        Args:
            run_id: If provided, only clear stats for this run
        """
        if run_id is not None:
            # Only clear run-specific stats
            self.redis_client.hdel(
                self.STATS_HASH,
                f"run:{run_id}:enqueued",
                f"run:{run_id}:completed",
                f"run:{run_id}:failed"
            )
        else:
            # Clear everything
            self.redis_client.delete(
                self.PENDING_QUEUE,
                self.PROCESSING_SET,
                self.COMPLETED_LIST,
                self.FAILED_LIST,
                self.RESULTS_HASH,
                self.STATS_HASH
            )
    
    def get_pending_count(self) -> int:
        """Get number of pending jobs."""
        return self.redis_client.llen(self.PENDING_QUEUE)
    
    def is_empty(self) -> bool:
        """Check if queue is empty (no pending or processing jobs)."""
        return (
            self.redis_client.llen(self.PENDING_QUEUE) == 0 and
            self.redis_client.scard(self.PROCESSING_SET) == 0
        )


def create_job(
    run_id: int,
    question_id: int,
    question_text: str,
    question_type: str,
    endpoint_id: str,
    endpoint_url: str,
    model_name: str,
    model_family: str,
    persona: str,
    temperature: float,
    ground_truth: Optional[str] = None
) -> InferenceJob:
    """
    Factory function to create an InferenceJob.
    """
    return InferenceJob(
        job_id=str(uuid.uuid4()),
        run_id=run_id,
        question_id=question_id,
        question_text=question_text,
        question_type=question_type,
        endpoint_id=endpoint_id,
        endpoint_url=endpoint_url,
        model_name=model_name,
        model_family=model_family,
        persona=persona,
        temperature=temperature,
        ground_truth=ground_truth
    )
