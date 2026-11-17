# Description: 抓取技能用的最小底盘客户端——站/趴/前进，走底盘原语暴露的 MCP 能力。
#
# 为什么走 MCP 而不是直接发 /MOTION_STATE、/NAV_CMD：
#   - 站立/趴下是原语私有契约（drdds MotionState），技能里不该复制那套协议；
#   - chassis/move 自带"必须在 RL 导航模式"的检查和速度上限，直接发 /NAV_CMD
#     会绕过这些保护。
#
# 端点由 atlas 解析（和 `lynx_quadruped` 里调 `robonix/primitive/arm/home` 同一套做法）：
#   ATLAS.find_unique_capability(contract_id, transport="mcp")
#   skill.connect_capability(view, contract_id, "mcp") -> channel.endpoint
# 端点是一个 streamable-HTTP MCP 端点（`http://host:port/mcp`），工具名就是能力名：
#   robonix/primitive/chassis/posture -> tool "posture"  ({"posture_name": "sit"})
#   robonix/primitive/chassis/move    -> tool "move"     ({"command": {"forward_m": 0.2}})
#
# 2026-11-12 修：这里以前按 gRPC 解析（transport="grpc" + grpc 服务名），而原语注册的是
# mcp —— atlas 恒无匹配，`open_chassis()` 直接打「底盘能力不可用（move=None,
# posture=None）；退避重试关闭」，于是"够不着 → 回 home → 站立 → 前进 → 再趴下抓"
# 这条退避链从来没跑过（现场 21:12 的日志）。改成 MCP 后工具名/入参见上面。
from __future__ import annotations

import json
import logging
import time

from robonix_api import ATLAS

log = logging.getLogger("depth_grasp.chassis")

MOVE_CONTRACT = "robonix/primitive/chassis/move"
POSTURE_CONTRACT = "robonix/primitive/chassis/posture"


def _clean_endpoint(endpoint: str) -> str:
    """Normalize an atlas MCP endpoint for urllib."""
    return (str(endpoint)
            .replace("localhost", "127.0.0.1")
            .rstrip("/"))


def _mcp_call(endpoint: str, tool: str, arguments: dict,
              timeout_s: float) -> dict:
    """最小 streamable-HTTP MCP 调用（initialize -> tools/call）。

    返回工具结果里那段 JSON（`content[0].text`），失败时返回
    `{"success": False, "detail": ...}` —— 调用方只看 dict，不处理异常。
    """
    import urllib.error
    import urllib.parse
    import urllib.request

    base = endpoint if endpoint.startswith("http") else "http://" + endpoint
    if not base.rstrip("/").endswith("/mcp"):
        base = base.rstrip("/") + "/mcp"
    session = {"id": None}

    def post(body: dict, url: str | None = None, depth: int = 0) -> list:
        target = url or base
        payload = json.dumps(body).encode()
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if session["id"]:
            headers["mcp-session-id"] = session["id"]
        req = urllib.request.Request(target, data=payload, method="POST",
                                     headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as response:
                session["id"] = response.headers.get("mcp-session-id",
                                                     session["id"])
                raw = response.read().decode()
        except urllib.error.HTTPError as error:
            # streamable-http 服务常把 /mcp 重定向到 /mcp/；urllib 只对 GET/HEAD
            # 自动跟随，这里自己重放 POST。
            location = error.headers.get("Location") if error.headers else None
            if location and error.code in (301, 302, 303, 307, 308) and depth < 3:
                return post(body, urllib.parse.urljoin(target, location), depth + 1)
            raise
        out = []
        # 有的实现直接回 JSON，有的回 SSE（`data: {...}`）。
        text = raw.strip()
        if text and not text.startswith(("event:", "data:")):
            try:
                return [json.loads(text)]
            except ValueError:
                return []
        for line in raw.splitlines():
            if line.startswith("data: "):
                try:
                    out.append(json.loads(line[6:]))
                except ValueError:
                    continue
        return out

    try:
        post({"jsonrpc": "2.0", "id": 1, "method": "initialize",
              "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                         "clientInfo": {"name": "depth_grasp", "version": "0"}}})
        post({"jsonrpc": "2.0", "method": "notifications/initialized"})
        replies = post({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                        "params": {"name": tool, "arguments": arguments}})
    except Exception as error:                       # noqa: BLE001
        return {"success": False,
                "detail": f"MCP {tool} 调用失败：{type(error).__name__}: {error}"}
    for reply in replies:
        result = (reply or {}).get("result") or {}
        content = result.get("content") or []
        for item in content:
            text = item.get("text")
            if not text:
                continue
            try:
                return json.loads(text)
            except ValueError:
                return {"success": bool(result.get("isError") is False),
                        "detail": text}
        structured = result.get("structuredContent")
        if isinstance(structured, dict):
            inner = structured.get("result", structured)
            if isinstance(inner, dict):
                return inner
    return {"success": False, "detail": f"no tool result: {replies!r}"}


def resolve(skill, contract_id: str, timeout_s: float = 10.0) -> str | None:
    """Resolve one capability's MCP endpoint; None when unavailable."""
    deadline = time.monotonic() + timeout_s
    last_error = None
    while time.monotonic() < deadline:
        try:
            view = ATLAS.find_unique_capability(
                contract_id=contract_id, transport="mcp")
            channel = skill.connect_capability(view, contract_id, "mcp")
            endpoint = getattr(channel, "endpoint", None)
            try:
                channel.close()
            except Exception:                      # noqa: BLE001
                pass
            if endpoint:
                return _clean_endpoint(endpoint)
            last_error = "atlas 给的端点为空"
        except Exception as error:                 # noqa: BLE001 —— 还没注册上就继续等
            last_error = f"{type(error).__name__}: {error}"
        time.sleep(1.0)
    log.warning("解析 %s 失败：%s", contract_id, last_error)
    return None


def _move_status(reply: dict) -> tuple[bool, str]:
    """把 ExecuteMoveCommand 的返回摊平成 (ok, message)。

    返回体通常是 `{"status": "<json 字符串>"}`（proto 里 status 是
    `String(data=json.dumps(obj))`），也见过 MCP 层展平成
    `{"status": {"data": "..."}}` 或直接就 `{"status": "done"}`。
    """
    raw = reply.get("status", reply)
    if isinstance(raw, dict):
        raw = raw.get("data", raw)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError:
            return raw == "done", raw
        if isinstance(parsed, dict):
            raw = parsed
        else:
            return False, str(parsed)
    if isinstance(raw, dict):
        if raw.get("status") == "done":
            return True, "done"
        return False, str(raw.get("error") or raw)
    return False, str(reply)


class ChassisClient:
    """站/趴/前进。方法返回 (ok, message)，不抛异常给调用方。"""

    def __init__(self, move_endpoint: str, posture_endpoint: str):
        self._move_endpoint = _clean_endpoint(move_endpoint)
        self._posture_endpoint = _clean_endpoint(posture_endpoint)

    # ---------- posture ----------

    def set_posture(self, name: str, timeout_s: float = 30.0) -> tuple[bool, str]:
        reply = _mcp_call(self._posture_endpoint, "posture",
                          {"posture_name": str(name)}, timeout_s)
        if "success" in reply:
            return bool(reply.get("success")), str(reply.get("message") or reply)
        # 契约漂了也要把原文带出来，否则日志只有一句 "失败"
        return False, f"posture 返回体异常：{json.dumps(reply, ensure_ascii=False)[:300]}"

    def get_posture(self, timeout_s: float = 8.0) -> str:
        """当前姿态名（idle/sitting/rl_control/…）；查不到回空串，不抛异常。"""
        try:
            reply = _mcp_call(self._posture_endpoint, "get_posture", {}, timeout_s)
        except Exception as error:              # noqa: BLE001
            log.warning("get_posture 失败：%s", error)
            return ""
        if isinstance(reply, dict):
            return str(reply.get("posture") or "")
        return ""

    # ---------- move ----------

    def move_forward(self, meters: float,
                     timeout_s: float = 20.0) -> tuple[bool, str]:
        reply = _mcp_call(self._move_endpoint, "move",
                          {"command": {"forward_m": float(meters)}}, timeout_s)
        return _move_status(reply)


def open_chassis(skill, *, timeout_s: float = 10.0) -> ChassisClient | None:
    """Resolve both endpoints; None when the deployment has no chassis."""
    move = resolve(skill, MOVE_CONTRACT, timeout_s=timeout_s)
    posture = resolve(skill, POSTURE_CONTRACT, timeout_s=timeout_s)
    if not move or not posture:
        log.warning("底盘能力不可用（move=%s, posture=%s）；退避重试关闭",
                    move, posture)
        return None
    log.info("底盘端点：move=%s posture=%s", move, posture)
    return ChassisClient(move, posture)
