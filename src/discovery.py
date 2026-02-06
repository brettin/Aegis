"""
Service discovery for vLLM endpoints using Redis service registry.

This module interfaces with the existing Redis-based service registry
used by the Aurora vLLM deployment scripts.
"""

import redis
import json
import time
from dataclasses import dataclass
from typing import List, Optional, Dict, Any
from .config import get_config, AegisConfig


@dataclass
class VLLMEndpoint:
    """Represents a vLLM inference endpoint."""
    service_id: str
    host: str
    port: int
    model: str
    status: str
    last_seen: float
    metadata: Dict[str, Any]
    
    @property
    def url(self) -> str:
        """Get the base URL for this endpoint."""
        return f"http://{self.host}:{self.port}"
    
    @property
    def chat_url(self) -> str:
        """Get the chat completions URL."""
        return f"{self.url}/v1/chat/completions"
    
    @property
    def health_url(self) -> str:
        """Get the health check URL."""
        return f"{self.url}/health"
    
    @property
    def model_family(self) -> str:
        """Extract model family from model name."""
        model_lower = self.model.lower()
        
        if "llama" in model_lower:
            return "llama"
        elif "qwen" in model_lower:
            return "qwen"
        elif "mistral" in model_lower or "mixtral" in model_lower:
            return "mistral"
        elif "deepseek" in model_lower:
            return "deepseek"
        elif "gemma" in model_lower:
            return "gemma"
        elif "phi" in model_lower:
            return "phi"
        elif "falcon" in model_lower:
            return "falcon"
        elif "yi" in model_lower:
            return "yi"
        else:
            return "other"
    
    def is_responsive(self, timeout_seconds: int = 60) -> bool:
        """Check if endpoint has sent heartbeat recently."""
        return (time.time() - self.last_seen) < timeout_seconds


class EndpointDiscovery:
    """
    Discovers and manages vLLM endpoints from the Redis service registry.
    """
    
    def __init__(self, config: Optional[AegisConfig] = None):
        """
        Initialize endpoint discovery.
        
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
        self.key_prefix = self.config.redis.key_prefix
    
    def _key(self, key: str) -> str:
        """Generate prefixed key."""
        return f"{self.key_prefix}{key}" if self.key_prefix else key
    
    def _parse_service(self, service_id: str, data: Dict[str, str]) -> Optional[VLLMEndpoint]:
        """Parse service data from Redis hash into VLLMEndpoint."""
        try:
            metadata = json.loads(data.get('metadata', '{}'))
            
            return VLLMEndpoint(
                service_id=service_id,
                host=data.get('host', ''),
                port=int(data.get('port', 0)),
                model=metadata.get('model', data.get('model', 'unknown')),
                status=data.get('status', 'unknown'),
                last_seen=float(data.get('last_seen', 0)),
                metadata=metadata
            )
        except (ValueError, json.JSONDecodeError) as e:
            print(f"Error parsing service {service_id}: {e}")
            return None
    
    def get_all_endpoints(self) -> List[VLLMEndpoint]:
        """
        Get all registered vLLM endpoints.
        
        Returns:
            List of all VLLMEndpoint objects
        """
        service_type = self.config.service_registry.service_type
        type_set = self._key(f"services:type:{service_type}")
        
        try:
            service_ids = self.redis_client.smembers(type_set)
        except redis.RedisError as e:
            print(f"Redis error getting services: {e}")
            return []
        
        endpoints = []
        for service_id in service_ids:
            service_key = self._key(f"service:{service_id}")
            data = self.redis_client.hgetall(service_key)
            
            if data:
                endpoint = self._parse_service(service_id, data)
                if endpoint:
                    endpoints.append(endpoint)
        
        return endpoints
    
    def get_healthy_endpoints(self) -> List[VLLMEndpoint]:
        """
        Get all healthy vLLM endpoints with recent heartbeats.
        
        Returns:
            List of healthy VLLMEndpoint objects
        """
        timeout = self.config.service_registry.heartbeat_timeout
        all_endpoints = self.get_all_endpoints()
        
        healthy = [
            ep for ep in all_endpoints
            if ep.status == "healthy" and ep.is_responsive(timeout)
        ]
        
        return healthy
    
    def get_endpoints_by_model_family(self) -> Dict[str, List[VLLMEndpoint]]:
        """
        Get healthy endpoints grouped by model family.
        
        Returns:
            Dictionary mapping model family to list of endpoints
        """
        endpoints = self.get_healthy_endpoints()
        by_family: Dict[str, List[VLLMEndpoint]] = {}
        
        for ep in endpoints:
            family = ep.model_family
            if family not in by_family:
                by_family[family] = []
            by_family[family].append(ep)
        
        return by_family
    
    def get_endpoint_count(self) -> int:
        """Get count of healthy endpoints."""
        return len(self.get_healthy_endpoints())
    
    def get_model_families(self) -> List[str]:
        """Get list of unique model families among healthy endpoints."""
        endpoints = self.get_healthy_endpoints()
        return list(set(ep.model_family for ep in endpoints))
    
    def wait_for_endpoints(
        self, 
        min_count: int = 1, 
        timeout: int = 300, 
        poll_interval: int = 5
    ) -> List[VLLMEndpoint]:
        """
        Wait until at least min_count healthy endpoints are available.
        
        Args:
            min_count: Minimum number of endpoints to wait for
            timeout: Maximum seconds to wait
            poll_interval: Seconds between polls
        
        Returns:
            List of healthy endpoints
        
        Raises:
            TimeoutError if timeout reached without enough endpoints
        """
        start_time = time.time()
        
        while (time.time() - start_time) < timeout:
            endpoints = self.get_healthy_endpoints()
            if len(endpoints) >= min_count:
                return endpoints
            
            elapsed = int(time.time() - start_time)
            print(f"Waiting for endpoints... {len(endpoints)}/{min_count} available ({elapsed}s elapsed)")
            time.sleep(poll_interval)
        
        endpoints = self.get_healthy_endpoints()
        if len(endpoints) < min_count:
            raise TimeoutError(
                f"Timeout waiting for endpoints. Got {len(endpoints)}, needed {min_count}"
            )
        return endpoints
