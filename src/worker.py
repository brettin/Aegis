"""
Async worker for calling vLLM inference endpoints.

Handles concurrent requests to multiple vLLM endpoints with
retry logic, timeout handling, and result parsing.
"""

import asyncio
import aiohttp
import time
import json
from typing import Optional, List, Dict, Any, Callable
from dataclasses import dataclass

from .config import get_config, AegisConfig
from .queue import JobQueue, InferenceJob, JobResult, JobStatus
from .prompts import (
    get_persona, 
    build_calibration_prompt, 
    build_hypothesis_prompt,
    parse_calibration_response,
    parse_hypothesis_response
)
from .mcq_loader import check_answer_correctness


@dataclass
class WorkerConfig:
    """Configuration for a worker."""
    batch_size: int = 10
    request_timeout: int = 120
    max_retries: int = 3
    retry_delay: float = 1.0


class VLLMWorker:
    """
    Async worker that processes inference jobs from the queue.
    """
    
    def __init__(
        self,
        queue: JobQueue,
        config: Optional[AegisConfig] = None,
        worker_id: str = "worker-1"
    ):
        """
        Initialize worker.
        
        Args:
            queue: Job queue to pull from
            config: Optional config. If None, uses global config.
            worker_id: Identifier for this worker
        """
        self.queue = queue
        self.config = config or get_config()
        self.worker_id = worker_id
        
        self.worker_config = WorkerConfig(
            batch_size=self.config.experiment.batch_size,
            request_timeout=self.config.experiment.request_timeout,
            max_retries=self.config.experiment.max_retries,
        )
        
        self._running = False
        self._processed_count = 0
        self._error_count = 0
    
    async def call_vllm(
        self,
        session: aiohttp.ClientSession,
        endpoint_url: str,
        messages: List[Dict[str, str]],
        temperature: float,
        model: str,
    ) -> Dict[str, Any]:
        """
        Make a single call to a vLLM endpoint.
        
        Args:
            session: aiohttp session
            endpoint_url: vLLM chat completions URL
            messages: Chat messages
            temperature: Sampling temperature
            model: Model name
        
        Returns:
            Response dictionary
        """
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 2048,
            "stream": False,
        }
        
        async with session.post(
            endpoint_url,
            json=payload,
            timeout=aiohttp.ClientTimeout(total=self.worker_config.request_timeout)
        ) as response:
            response.raise_for_status()
            return await response.json()
    
    async def process_job(
        self,
        session: aiohttp.ClientSession,
        job: InferenceJob
    ) -> Optional[JobResult]:
        """
        Process a single inference job.
        
        Args:
            session: aiohttp session
            job: Job to process
        
        Returns:
            JobResult or None if failed
        """
        start_time = time.time()
        
        try:
            # Get persona
            persona = get_persona(job.persona)
            
            # Build prompt based on question type
            if job.question_type == "calibration":
                prompt_data = build_calibration_prompt(job.question_text, persona)
            else:
                prompt_data = build_hypothesis_prompt(job.question_text, persona)
            
            # Call vLLM
            response = await self.call_vllm(
                session=session,
                endpoint_url=job.endpoint_url,
                messages=prompt_data["messages"],
                temperature=job.temperature,
                model=job.model_name,
            )
            
            # Extract response content
            raw_response = response.get("choices", [{}])[0].get("message", {}).get("content", "")
            
            # Parse response based on question type
            if job.question_type == "calibration":
                parsed = parse_calibration_response(raw_response)
                hypothesis = parsed.get("reasoning", "")
                assumptions = parsed.get("assumptions", "")
                confidence = parsed.get("confidence", 5)
                selected_option = parsed.get("selected_option")
                
                # Check correctness
                is_correct = None
                if job.ground_truth:
                    is_correct = check_answer_correctness(
                        raw_response, selected_option, job.ground_truth
                    )
            else:
                parsed = parse_hypothesis_response(raw_response)
                hypothesis = parsed.get("hypothesis", "")
                if parsed.get("mechanism"):
                    hypothesis += f"\n\nMechanism: {parsed['mechanism']}"
                assumptions = parsed.get("assumptions", "")
                confidence = parsed.get("confidence", 5)
                selected_option = None
                is_correct = None
            
            latency_ms = int((time.time() - start_time) * 1000)
            
            return JobResult(
                job_id=job.job_id,
                run_id=job.run_id,
                question_id=job.question_id,
                endpoint_id=job.endpoint_id,
                model_name=job.model_name,
                model_family=job.model_family,
                persona=job.persona,
                temperature=job.temperature,
                hypothesis=hypothesis,
                assumptions=assumptions,
                confidence=confidence,
                is_correct=is_correct,
                raw_response=raw_response,
                latency_ms=latency_ms,
                created_at=time.time()
            )
            
        except asyncio.TimeoutError:
            raise Exception(f"Request timed out after {self.worker_config.request_timeout}s")
        except aiohttp.ClientError as e:
            raise Exception(f"HTTP error: {str(e)}")
        except Exception as e:
            raise Exception(f"Processing error: {str(e)}")
    
    async def process_job_with_retry(
        self,
        session: aiohttp.ClientSession,
        job: InferenceJob
    ) -> Optional[JobResult]:
        """
        Process a job with retry logic.
        
        Args:
            session: aiohttp session
            job: Job to process
        
        Returns:
            JobResult or None if all retries failed
        """
        last_error = None
        
        for attempt in range(self.worker_config.max_retries):
            try:
                return await self.process_job(session, job)
            except Exception as e:
                last_error = str(e)
                if attempt < self.worker_config.max_retries - 1:
                    await asyncio.sleep(self.worker_config.retry_delay * (attempt + 1))
        
        # All retries failed
        self.queue.fail(job, f"Failed after {self.worker_config.max_retries} attempts: {last_error}")
        self._error_count += 1
        return None
    
    async def run_batch(
        self,
        session: aiohttp.ClientSession,
        jobs: List[InferenceJob]
    ) -> List[JobResult]:
        """
        Process a batch of jobs concurrently.
        
        Args:
            session: aiohttp session
            jobs: Jobs to process
        
        Returns:
            List of successful results
        """
        tasks = [
            self.process_job_with_retry(session, job)
            for job in jobs
        ]
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        successful_results = []
        for job, result in zip(jobs, results):
            if isinstance(result, Exception):
                self.queue.fail(job, str(result))
                self._error_count += 1
            elif result is not None:
                self.queue.complete(job, result)
                successful_results.append(result)
                self._processed_count += 1
        
        return successful_results
    
    async def run(
        self,
        on_result: Optional[Callable[[JobResult], None]] = None,
        on_progress: Optional[Callable[[int, int], None]] = None,
    ) -> None:
        """
        Run the worker, processing jobs until queue is empty.
        
        Args:
            on_result: Optional callback for each result
            on_progress: Optional callback for progress updates (processed, total)
        """
        self._running = True
        self._processed_count = 0
        self._error_count = 0
        
        connector = aiohttp.TCPConnector(limit=self.worker_config.batch_size * 2)
        
        async with aiohttp.ClientSession(connector=connector) as session:
            while self._running:
                # Collect a batch of jobs
                jobs = []
                for _ in range(self.worker_config.batch_size):
                    job = self.queue.dequeue(timeout=1)
                    if job is None:
                        break
                    jobs.append(job)
                
                if not jobs:
                    # Queue is empty, check if we should continue
                    if self.queue.is_empty():
                        break
                    continue
                
                # Process batch
                results = await self.run_batch(session, jobs)
                
                # Callbacks
                if on_result:
                    for result in results:
                        on_result(result)
                
                if on_progress:
                    stats = self.queue.get_stats()
                    total = stats.get("total_enqueued", 0)
                    completed = stats.get("total_completed", 0)
                    on_progress(completed, total)
        
        self._running = False
    
    def stop(self) -> None:
        """Signal worker to stop."""
        self._running = False
    
    @property
    def stats(self) -> Dict[str, int]:
        """Get worker statistics."""
        return {
            "processed": self._processed_count,
            "errors": self._error_count,
        }


async def run_workers(
    queue: JobQueue,
    num_workers: int = 4,
    config: Optional[AegisConfig] = None,
    on_progress: Optional[Callable[[int, int], None]] = None,
) -> Dict[str, int]:
    """
    Run multiple workers to process the queue.
    
    Args:
        queue: Job queue
        num_workers: Number of concurrent workers
        config: Optional config
        on_progress: Optional progress callback
    
    Returns:
        Aggregate statistics
    """
    workers = [
        VLLMWorker(queue, config, f"worker-{i}")
        for i in range(num_workers)
    ]
    
    # Run all workers concurrently
    tasks = [worker.run(on_progress=on_progress) for worker in workers]
    await asyncio.gather(*tasks)
    
    # Aggregate stats
    total_processed = sum(w.stats["processed"] for w in workers)
    total_errors = sum(w.stats["errors"] for w in workers)
    
    return {
        "processed": total_processed,
        "errors": total_errors,
    }


class ResultSaver:
    """
    Callback class for saving results to the database.
    """
    
    def __init__(self, session):
        """
        Initialize result saver.
        
        Args:
            session: SQLAlchemy database session
        """
        self.session = session
        self.saved_count = 0
    
    def __call__(self, result: JobResult) -> None:
        """
        Save a result to the database.
        
        Args:
            result: Job result to save
        """
        from .models import Response
        
        response = Response(
            run_id=result.run_id,
            question_id=result.question_id,
            endpoint_id=result.endpoint_id,
            model_name=result.model_name,
            model_family=result.model_family,
            persona=result.persona,
            temperature=result.temperature,
            hypothesis=result.hypothesis,
            assumptions=result.assumptions,
            confidence=result.confidence,
            is_correct=result.is_correct,
            raw_response=result.raw_response,
            latency_ms=result.latency_ms,
        )
        
        self.session.add(response)
        self.saved_count += 1
        
        # Commit periodically
        if self.saved_count % 100 == 0:
            self.session.commit()
    
    def flush(self) -> None:
        """Commit any pending changes."""
        self.session.commit()
