import threading
from dataclasses import dataclass, field

from app.tracking.bytetrack import ByteTrackSession


@dataclass
class LiveSession:
    analysis_id: int
    user_id: int
    tracker: ByteTrackSession
    unique_track_ids: set[int] = field(default_factory=set)
    alert_track_ids: set[int] = field(default_factory=set)
    lock: threading.RLock = field(default_factory=threading.RLock)


class CameraSessions:
    def __init__(self) -> None:
        self._sessions: dict[int, LiveSession] = {}
        self._lock = threading.Lock()

    def add(self, session: LiveSession) -> None:
        with self._lock:
            self._sessions[session.analysis_id] = session

    def get(self, session_id: int) -> LiveSession | None:
        with self._lock:
            return self._sessions.get(session_id)

    def pop(self, session_id: int) -> LiveSession | None:
        with self._lock:
            return self._sessions.pop(session_id, None)


camera_sessions = CameraSessions()
