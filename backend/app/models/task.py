"""
Task Status Management
Tracks long-running tasks (like graph building)
Persists to disk so tasks survive server restarts.
"""

import json
import os
import uuid
import logging
import threading
from datetime import datetime, timedelta
from enum import Enum
from typing import Dict, Any, Optional
from dataclasses import dataclass, field

from ..config import Config

logger = logging.getLogger('mirofish.task')


class TaskStatus(str, Enum):
    """Task status enumeration"""
    PENDING = "pending"          # Pending
    PROCESSING = "processing"    # Processing
    COMPLETED = "completed"      # Completed
    FAILED = "failed"            # Failed


@dataclass
class Task:
    """Task data class"""
    task_id: str
    task_type: str
    status: TaskStatus
    created_at: datetime
    updated_at: datetime
    progress: int = 0              # Overall progress percentage 0-100
    message: str = ""              # Status message
    result: Optional[Dict] = None  # Task result
    error: Optional[str] = None    # Error message
    metadata: Dict = field(default_factory=dict)  # Additional metadata
    progress_detail: Dict = field(default_factory=dict)  # Detailed progress information

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "task_id": self.task_id,
            "task_type": self.task_type,
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "progress": self.progress,
            "message": self.message,
            "progress_detail": self.progress_detail,
            "result": self.result,
            "error": self.error,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Task':
        """Reconstruct a Task from a dictionary (inverse of to_dict)."""
        return cls(
            task_id=data['task_id'],
            task_type=data['task_type'],
            status=TaskStatus(data['status']),
            created_at=datetime.fromisoformat(data['created_at']),
            updated_at=datetime.fromisoformat(data['updated_at']),
            progress=data.get('progress', 0),
            message=data.get('message', ''),
            result=data.get('result'),
            error=data.get('error'),
            metadata=data.get('metadata', {}),
            progress_detail=data.get('progress_detail', {}),
        )


class TaskManager:
    """
    Task Manager
    Thread-safe task status management with disk persistence.
    Tasks are saved to uploads/tasks/{task_id}.json after every mutation.
    """

    TASKS_DIR = os.path.join(Config.UPLOAD_FOLDER, 'tasks')

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        """Singleton pattern"""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._tasks: Dict[str, Task] = {}
                    cls._instance._task_lock = threading.Lock()
                    cls._instance._load_all_tasks()
        return cls._instance

    # ------------------------------------------------------------------
    # Disk persistence
    # ------------------------------------------------------------------

    def _task_path(self, task_id: str) -> str:
        return os.path.join(self.TASKS_DIR, f"{task_id}.json")

    def _save_task(self, task: Task) -> None:
        """Atomically write a task to disk (write tmp then rename)."""
        try:
            os.makedirs(self.TASKS_DIR, exist_ok=True)
            path = self._task_path(task.task_id)
            tmp_path = path + '.tmp'
            with open(tmp_path, 'w', encoding='utf-8') as f:
                json.dump(task.to_dict(), f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, path)
        except Exception as e:
            logger.warning("Failed to persist task %s to disk: %s", task.task_id, e)

    def _delete_task_file(self, task_id: str) -> None:
        """Remove a task's JSON file from disk."""
        try:
            path = self._task_path(task_id)
            if os.path.exists(path):
                os.remove(path)
        except Exception as e:
            logger.warning("Failed to delete task file %s: %s", task_id, e)

    def _load_all_tasks(self) -> None:
        """Load all persisted tasks from disk into memory."""
        if not os.path.isdir(self.TASKS_DIR):
            return
        loaded = 0
        for filename in os.listdir(self.TASKS_DIR):
            if not filename.endswith('.json'):
                continue
            path = os.path.join(self.TASKS_DIR, filename)
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                task = Task.from_dict(data)
                self._tasks[task.task_id] = task
                loaded += 1
            except Exception as e:
                logger.warning("Failed to load task from %s: %s", path, e)
        if loaded:
            logger.info("Rehydrated %d tasks from disk", loaded)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def create_task(self, task_type: str, metadata: Optional[Dict] = None) -> str:
        """
        Create new task

        Args:
            task_type: Task type
            metadata: Additional metadata

        Returns:
            Task ID
        """
        task_id = str(uuid.uuid4())
        now = datetime.now()

        task = Task(
            task_id=task_id,
            task_type=task_type,
            status=TaskStatus.PENDING,
            created_at=now,
            updated_at=now,
            metadata=metadata or {}
        )

        with self._task_lock:
            self._tasks[task_id] = task
            self._save_task(task)

        return task_id

    def get_task(self, task_id: str) -> Optional[Task]:
        """Get task"""
        with self._task_lock:
            return self._tasks.get(task_id)

    def update_task(
        self,
        task_id: str,
        status: Optional[TaskStatus] = None,
        progress: Optional[int] = None,
        message: Optional[str] = None,
        result: Optional[Dict] = None,
        error: Optional[str] = None,
        progress_detail: Optional[Dict] = None
    ):
        """
        Update task status

        Args:
            task_id: Task ID
            status: New status
            progress: Progress
            message: Message
            result: Result
            error: Error message
            progress_detail: Detailed progress information
        """
        with self._task_lock:
            task = self._tasks.get(task_id)
            if task:
                task.updated_at = datetime.now()
                if status is not None:
                    task.status = status
                if progress is not None:
                    task.progress = progress
                if message is not None:
                    task.message = message
                if result is not None:
                    task.result = result
                if error is not None:
                    task.error = error
                if progress_detail is not None:
                    task.progress_detail = progress_detail
                self._save_task(task)

    def complete_task(self, task_id: str, result: Dict):
        """Mark task as completed"""
        self.update_task(
            task_id,
            status=TaskStatus.COMPLETED,
            progress=100,
            message="Task completed",
            result=result
        )

    def fail_task(self, task_id: str, error: str):
        """Mark task as failed"""
        self.update_task(
            task_id,
            status=TaskStatus.FAILED,
            message="Task failed",
            error=error
        )

    def list_tasks(self, task_type: Optional[str] = None) -> list:
        """List tasks"""
        with self._task_lock:
            tasks = list(self._tasks.values())
            if task_type:
                tasks = [t for t in tasks if t.task_type == task_type]
            return [t.to_dict() for t in sorted(tasks, key=lambda x: x.created_at, reverse=True)]

    def cleanup_old_tasks(self, max_age_hours: int = 24):
        """Clean up old tasks (from memory and disk)"""
        cutoff = datetime.now() - timedelta(hours=max_age_hours)

        with self._task_lock:
            old_ids = [
                tid for tid, task in self._tasks.items()
                if task.created_at < cutoff and task.status in [TaskStatus.COMPLETED, TaskStatus.FAILED]
            ]
            for tid in old_ids:
                del self._tasks[tid]
                self._delete_task_file(tid)
