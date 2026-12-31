"""enricher.py - AuraRouterEnricher implementing MultimodalEnricherProtocol."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from scryer.bridge.in_process import InProcessRouterBridge
from scryer.bridge.ipc import IpcRouterBridge
from scryer.bridge.tri_mode import TriModeBridge
from scryer.contracts import EnrichmentResponse, TriMode
from scryer.protocols import MultimodalEnricherProtocol
from scryer.routing.profiles import get_routing_profile_path


class AuraRouterEnricher(MultimodalEnricherProtocol):
    """Provider-agnostic MultimodalEnricherProtocol adapter backed by AuraRouter.

    Accepts either an external AuraRouter ``config_path``, a packaged Scryer
    ``routing_profile`` name (``local_openweight``, ``free_tier_cloud``,
    ``hybrid_sovereign``), or an external IPC/MCP endpoint.
    """

    def __init__(
        self,
        *,
        routing_profile: Optional[str | Path] = None,
        config_path: Optional[str | Path] = None,
        tri_mode: TriMode = TriMode.PYTHON,
        ipc_pipe_name: Optional[str] = None,
        mcp_command: Optional[List[str]] = None,
        mcp_url: Optional[str] = None,
        enable_privacy: bool = True,
        enable_savings: bool = True,
        timeout_seconds: float = 60.0,
        bridge: Optional[TriModeBridge] = None,
    ) -> None:
        resolved_cfg: Optional[str] = str(config_path) if config_path else None
        if not resolved_cfg and routing_profile:
            resolved_cfg = str(get_routing_profile_path(routing_profile))

        self.routing_profile = str(routing_profile) if routing_profile else None
        self.config_path = resolved_cfg
        self.tri_mode = tri_mode

        if bridge is not None:
            self.bridge = bridge
        else:
            in_proc = InProcessRouterBridge(
                config_path=resolved_cfg,
                enable_privacy=enable_privacy,
                enable_savings=enable_savings,
            )
            ipc = IpcRouterBridge(
                pipe_name=ipc_pipe_name,
                mcp_command=mcp_command,
                mcp_url=mcp_url,
                timeout_seconds=timeout_seconds,
            )
            self.bridge = TriModeBridge(
                in_process=in_proc,
                ipc=ipc,
                default_mode=tri_mode,
            )

    def is_available(self) -> bool:
        return self.bridge.is_available()

    def enrich(
        self,
        task: str,
        images: Sequence[Any],
        response_schema: Optional[Dict[str, Any]] = None,
        context: Optional[str] = None,
        hints: Optional[Dict[str, Any]] = None,
    ) -> EnrichmentResponse:
        h = hints or {}
        mode_val = h.get("tri_mode", self.tri_mode)
        tri_mode = mode_val if isinstance(mode_val, TriMode) else TriMode(str(mode_val))

        resp = self.bridge.execute_multimodal(
            task=task,
            images=images,
            response_schema=response_schema,
            intent=h.get("intent"),
            context=context,
            execution_mode=h.get("execution_mode"),
            route_override=h.get("route_override"),
            prefer_local=h.get("prefer_local"),
            tri_mode=tri_mode,
        )
        return EnrichmentResponse(
            raw_output=resp.raw_output,
            structured_output=resp.structured_output,
            intent=resp.intent,
            complexity=resp.complexity,
            elapsed_seconds=resp.elapsed_seconds,
            model_id=resp.model_id,
            provider=resp.provider,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            sovereignty_verdict=resp.sovereignty_verdict,
            success=resp.success,
            error_message=resp.error_message,
            annotations=list(resp.annotations),
        )
