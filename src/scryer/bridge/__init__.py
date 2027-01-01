"""scryer.bridge - AuraRouter integration bridge (Python in-process & IPC/MCP)."""

from scryer.bridge.base import BaseRouterBridge, BridgeResponse
from scryer.bridge.heuristics import RouteAssistanceHeuristics
from scryer.bridge.in_process import InProcessRouterBridge
from scryer.bridge.ipc import IpcRouterBridge
from scryer.bridge.tri_mode import TriModeBridge

__all__ = [
    "BaseRouterBridge",
    "BridgeResponse",
    "RouteAssistanceHeuristics",
    "InProcessRouterBridge",
    "IpcRouterBridge",
    "TriModeBridge",
]
