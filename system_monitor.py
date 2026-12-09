"""
System resource monitoring utility for diagnosing federated learning issues.
Provides detailed monitoring of memory, CPU, disk, and process resources.
"""

import os
import sys
import time
import threading
import logging
import psutil
import gc
from typing import Dict, Any, Optional
from pathlib import Path


class SystemMonitor:
    """Monitor system resources and log detailed information."""
    
    def __init__(self, logger: Optional[logging.Logger] = None, monitor_interval: float = 10.0, enable_resource_logging: bool = True):
        """
        Initialise system monitor.
        
        Args:
            logger: Logger instance to use (creates one if None)
            monitor_interval: Interval in seconds for continuous monitoring
            enable_resource_logging: Whether to enable detailed resource logging (default: True)
        """
        self.logger = logger or logging.getLogger(__name__)
        self.monitor_interval = monitor_interval
        self.enable_resource_logging = enable_resource_logging
        self.monitoring = False
        self.monitor_thread = None
        self.process = psutil.Process()
        
    def get_system_resources(self) -> Dict[str, Any]:
        """Get comprehensive system resource information."""
        try:
            # System-wide memory info
            memory = psutil.virtual_memory()
            swap = psutil.swap_memory()
            
            # CPU information
            cpu_percent = psutil.cpu_percent(interval=1)
            cpu_count = psutil.cpu_count(logical=True)
            cpu_count_physical = psutil.cpu_count(logical=False)
            
            # Disk information
            disk = psutil.disk_usage('/')
            
            # Process-specific information
            process_memory = self.process.memory_info()
            process_cpu = self.process.cpu_percent()
            
            # Python-specific memory info
            try:
                import gc
                garbage_count = len(gc.get_objects())
                gc_stats = gc.get_stats()
            except Exception:
                garbage_count = -1
                gc_stats = []
            
            return {
                'timestamp': time.time(),
                'system_memory': {
                    'total': memory.total,
                    'available': memory.available,
                    'percent': memory.percent,
                    'used': memory.used,
                    'free': memory.free,
                    'buffers': getattr(memory, 'buffers', 0),
                    'cached': getattr(memory, 'cached', 0)
                },
                'swap_memory': {
                    'total': swap.total,
                    'used': swap.used,
                    'free': swap.free,
                    'percent': swap.percent
                },
                'cpu': {
                    'percent': cpu_percent,
                    'count_logical': cpu_count,
                    'count_physical': cpu_count_physical,
                    'load_avg': os.getloadavg() if hasattr(os, 'getloadavg') else None
                },
                'disk': {
                    'total': disk.total,
                    'used': disk.used,
                    'free': disk.free,
                    'percent': disk.percent
                },
                'process': {
                    'pid': self.process.pid,
                    'memory_rss': process_memory.rss,
                    'memory_vms': process_memory.vms,
                    'memory_percent': self.process.memory_percent(),
                    'cpu_percent': process_cpu,
                    'num_threads': self.process.num_threads(),
                    'status': self.process.status(),
                    'create_time': self.process.create_time()
                },
                'python_gc': {
                    'object_count': garbage_count,
                    'gc_stats': gc_stats
                }
            }
        except Exception as e:
            self.logger.error(f"Error getting system resources: {e}")
            return {'error': str(e), 'timestamp': time.time()}
    
    def log_system_resources(self, prefix: str = ""):
        """Log current system resources with detailed breakdown."""
        # Check if resource logging is enabled
        if not self.enable_resource_logging:
            return
            
        resources = self.get_system_resources()
        
        if 'error' in resources:
            self.logger.error(f"{prefix}Failed to get system resources: {resources['error']}")
            return
        
        # Format memory values in MB/GB for readability
        def format_bytes(bytes_val):
            if bytes_val < 1024**3:  # Less than 1GB
                return f"{bytes_val / (1024**2):.1f}MB"
            else:
                return f"{bytes_val / (1024**3):.2f}GB"
        
        mem = resources['system_memory']
        swap = resources['swap_memory']
        cpu = resources['cpu']
        disk = resources['disk']
        proc = resources['process']
        gc_info = resources['python_gc']
        
        self.logger.info(f"{prefix}=== SYSTEM RESOURCES ===")
        self.logger.info(f"{prefix}Memory: {format_bytes(mem['used'])}/{format_bytes(mem['total'])} "
                        f"({mem['percent']:.1f}% used, {format_bytes(mem['available'])} available)")
        self.logger.info(f"{prefix}Swap: {format_bytes(swap['used'])}/{format_bytes(swap['total'])} "
                        f"({swap['percent']:.1f}% used)")
        self.logger.info(f"{prefix}CPU: {cpu['percent']:.1f}% usage, {cpu['count_logical']} logical cores")
        if cpu['load_avg']:
            self.logger.info(f"{prefix}Load Average: {cpu['load_avg']}")
        self.logger.info(f"{prefix}Disk: {format_bytes(disk['used'])}/{format_bytes(disk['total'])} "
                        f"({disk['percent']:.1f}% used)")
        
        self.logger.info(f"{prefix}=== PROCESS RESOURCES (PID: {proc['pid']}) ===")
        self.logger.info(f"{prefix}Process Memory: RSS={format_bytes(proc['memory_rss'])}, "
                        f"VMS={format_bytes(proc['memory_vms'])}, {proc['memory_percent']:.2f}% of system")
        self.logger.info(f"{prefix}Process CPU: {proc['cpu_percent']:.1f}%, Threads: {proc['num_threads']}, "
                        f"Status: {proc['status']}")
        self.logger.info(f"{prefix}Python Objects: {gc_info['object_count']}, GC Collections: {len(gc_info['gc_stats'])}")
    
    def check_memory_pressure(self) -> Dict[str, Any]:
        """Check if system or process is under memory pressure."""
        resources = self.get_system_resources()
        
        if 'error' in resources:
            return {'error': resources['error']}
        
        warnings = []
        critical = []
        
        mem = resources['system_memory']
        proc = resources['process']
        
        # System memory checks
        if mem['percent'] > 90:
            critical.append(f"System memory critically high: {mem['percent']:.1f}%")
        elif mem['percent'] > 80:
            warnings.append(f"System memory high: {mem['percent']:.1f}%")
        
        # Process memory checks
        if proc['memory_percent'] > 50:
            critical.append(f"Process memory very high: {proc['memory_percent']:.2f}% of system")
        elif proc['memory_percent'] > 25:
            warnings.append(f"Process memory high: {proc['memory_percent']:.2f}% of system")
        
        # Available memory check
        available_gb = mem['available'] / (1024**3)
        if available_gb < 1:
            critical.append(f"Very low available memory: {available_gb:.2f}GB")
        elif available_gb < 5:
            warnings.append(f"Low available memory: {available_gb:.2f}GB")
        
        return {
            'warnings': warnings,
            'critical': critical,
            'safe': len(warnings) == 0 and len(critical) == 0,
            'resources': resources
        }
    
    def start_monitoring(self):
        """Start continuous monitoring in background thread."""
        if self.monitoring:
            self.logger.warning("Monitoring already started")
            return
        
        self.monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()
        self.logger.info(f"Started continuous system monitoring (interval: {self.monitor_interval}s)")
    
    def stop_monitoring(self):
        """Stop continuous monitoring."""
        if not self.monitoring:
            return
        
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=5)
        self.logger.info("Stopped system monitoring")
    
    def _monitor_loop(self):
        """Background monitoring loop."""
        while self.monitoring:
            try:
                pressure = self.check_memory_pressure()
                
                if pressure.get('critical'):
                    for msg in pressure['critical']:
                        self.logger.critical(f"CRITICAL MEMORY PRESSURE: {msg}")
                
                if pressure.get('warnings'):
                    for msg in pressure['warnings']:
                        self.logger.warning(f"Memory pressure warning: {msg}")
                
                # Log detailed resources every few iterations
                if hasattr(self, '_monitor_count'):
                    self._monitor_count += 1
                else:
                    self._monitor_count = 1
                
                if self._monitor_count % 6 == 0:  # Every ~1 minute with 10s interval
                    self.log_system_resources("MONITOR: ")
                
            except Exception as e:
                self.logger.error(f"Error in monitoring loop: {e}")
            
            time.sleep(self.monitor_interval)
    
    def force_garbage_collection(self) -> Dict[str, int]:
        """Force garbage collection and return collection stats."""
        try:
            collected = {}
            for generation in range(3):
                count = gc.collect(generation)
                collected[f'gen_{generation}'] = count
            
            total_collected = sum(collected.values())
            object_count = len(gc.get_objects())
                        
            return {
                'collected': collected,
                'total_collected': total_collected,
                'remaining_objects': object_count
            }
        except Exception as e:
            self.logger.error(f"Error during garbage collection: {e}")
            return {'error': str(e)}


def get_ray_worker_info() -> Dict[str, Any]:
    """Get information about Ray workers if Ray is running."""
    try:
        import ray
        if ray.is_initialized():
            return {
                'ray_initialized': True,
                'ray_cluster_resources': ray.cluster_resources(),
                'ray_available_resources': ray.available_resources(),
                'ray_nodes': ray.nodes()
            }
        else:
            return {'ray_initialized': False}
    except ImportError:
        return {'ray_not_installed': True}
    except Exception as e:
        return {'ray_error': str(e)}


def log_environment_info(logger: logging.Logger):
    """Log comprehensive environment information."""
    logger.info("=== ENVIRONMENT INFO ===")
    logger.info(f"Python version: {sys.version}")
    logger.info(f"Platform: {sys.platform}")
    logger.info(f"Architecture: {os.uname() if hasattr(os, 'uname') else 'Unknown'}")
    logger.info(f"Working directory: {os.getcwd()}")
    logger.info(f"Python path: {sys.executable}")
    
    # Key environment variables
    env_vars = ['CUDA_VISIBLE_DEVICES', 'RAY_TMPDIR', 'RAY_LOG_TO_STDERR', 'OMP_NUM_THREADS']
    for var in env_vars:
        value = os.environ.get(var, 'Not set')
        logger.info(f"ENV {var}: {value}")
    
    # Ray info
    ray_info = get_ray_worker_info()
    logger.info(f"Ray status: {ray_info}")


# Convenience functions for integration
def create_system_monitor(logger: logging.Logger, enable_resource_logging: bool = True) -> SystemMonitor:
    """Create and return a SystemMonitor instance."""
    return SystemMonitor(logger, enable_resource_logging=enable_resource_logging)


def log_memory_usage(logger: logging.Logger, prefix: str = "", enable_resource_logging: bool = True):
    """Quick function to log current memory usage."""
    monitor = SystemMonitor(logger, enable_resource_logging=enable_resource_logging)
    monitor.log_system_resources(prefix)


if __name__ == "__main__":
    # Test the monitoring system
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger(__name__)
    
    monitor = SystemMonitor(logger, monitor_interval=5.0)
    log_environment_info(logger)
    monitor.log_system_resources("TEST: ")
    
    pressure = monitor.check_memory_pressure()
    if pressure.get('warnings') or pressure.get('critical'):
        logger.warning(f"Memory pressure detected: {pressure}")
    else:
        logger.info("No memory pressure detected")
    
    # Test garbage collection
    monitor.force_garbage_collection()
