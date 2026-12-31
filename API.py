
import ast
import logging
import operator
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import httpx
import httpx2
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import APIKeyHeader
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from openai import AsyncOpenAI
from pydantic import BaseModel, EmailStr, Field

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_FILE, override=True)

PERSONAL_API_KEY = os.getenv("PERSONAL_API_KEY", "").strip()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o").strip()

N8N_MCP_URL = os.getenv("N8N_MCP_URL", "").strip()
N8N_MCP_AUTH_TOKEN = os.getenv("N8N_MCP_AUTH_TOKEN", "").strip()

N8N_EMAIL_WEBHOOK = os.getenv("N8N_EMAIL_WEBHOOK", "").strip()
N8N_WEBHOOK_SECRET = os.getenv("N8N_WEBHOOK_SECRET", "").strip()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("personal-ai-api")


def looks_like_placeholder(value: str) -> bool:
    if not value:
        return True
    lowered = value.lower().strip()
    placeholders = (
        "your_openai_key",
        "your_api_key",
        "replace_me",
        "changeme",
        "paste_your",
        "your-key-here",
    )
    return any(item in lowered for item in placeholders)


if not PERSONAL_API_KEY or looks_like_placeholder(PERSONAL_API_KEY):
    raise RuntimeError(
        f"PERSONAL_API_KEY is missing or is still a placeholder in {ENV_FILE}"
    )

openai_client: Optional[AsyncOpenAI] = None
if OPENAI_API_KEY and not looks_like_placeholder(OPENAI_API_KEY):
    openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY)


# ============================================================
# 2. FASTAPI APPLICATION
# ============================================================

@asynccontextmanager
async def lifespan(_: FastAPI):
    logger.info("Starting Personal AI API")
    logger.info("Environment file: %s", ENV_FILE)
    logger.info("OpenAI configured: %s", openai_client is not None)
    logger.info("MCP URL configured: %s", bool(N8N_MCP_URL))
    logger.info("Email webhook configured: %s", bool(N8N_EMAIL_WEBHOOK))
    yield
    if openai_client is not None:
        await openai_client.close()
    logger.info("Personal AI API stopped")


app = FastAPI(
    title="My Personal AI API",
    description=(
        "Personal AI API using OpenAI GPT-4o, Python utilities, "
        "n8n MCP automation and an n8n email webhook."
    ),
    version="2.1.0",
    lifespan=lifespan,
)


# ============================================================
# 3. API KEY AUTHENTICATION
# ============================================================

api_key_header = APIKeyHeader(name="x-api-key", auto_error=False)


async def verify_api_key(
    x_api_key: Optional[str] = Depends(api_key_header),
) -> bool:
    if not x_api_key:
        raise HTTPException(status_code=401, detail="API key is missing")
    if x_api_key != PERSONAL_API_KEY:
        raise HTTPException(status_code=403, detail="Invalid API key")
    return True


# ============================================================
# 4. REQUEST MODELS
# ============================================================

class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    system_prompt: str = (
        "You are my personal AI assistant. "
        "Provide accurate, clear and practical answers."
    )


class CalculatorRequest(BaseModel):
    expression: str = Field(min_length=1, max_length=200)


class TextRequest(BaseModel):
    text: str
    action: str = "uppercase"


class MCPCallRequest(BaseModel):
    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


class EmailRequest(BaseModel):
    to: EmailStr
    subject: str = Field(min_length=1)
    body: str = Field(min_length=1)
    send_now: bool = False


# ============================================================
# 5. ERROR FORMATTING
# ============================================================

def flatten_exception(exc: BaseException) -> list[str]:
    messages: list[str] = []

    if isinstance(exc, BaseExceptionGroup):
        for nested in exc.exceptions:
            messages.extend(flatten_exception(nested))
    else:
        messages.append(f"{type(exc).__name__}: {exc}")

    return messages


# ============================================================
# 6. HEALTH CHECK
# ============================================================

@app.get("/health")
async def health_check():
    return {
        "status": "running",
        "application": "Personal AI API",
        "version": "2.1.0",
        "environment_file": str(ENV_FILE),
        "environment_file_exists": ENV_FILE.is_file(),
        "openai_configured": openai_client is not None,
        "mcp_configured": bool(N8N_MCP_URL),
        "mcp_auth_configured": bool(N8N_MCP_AUTH_TOKEN),
        "email_webhook_configured": bool(N8N_EMAIL_WEBHOOK),
    }


# ============================================================
# 7. OPENAI GPT INTEGRATION
# ============================================================

@app.post("/v1/ask", dependencies=[Depends(verify_api_key)])
async def ask_ai(request: AskRequest):
    if openai_client is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "OpenAI API key is missing or is a placeholder. "
                f"Check OPENAI_API_KEY in {ENV_FILE}."
            ),
        )

    try:
        response = await openai_client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.question},
            ],
            temperature=0.4,
        )

        answer = response.choices[0].message.content
        return {
            "success": True,
            "provider": "OpenAI",
            "model": OPENAI_MODEL,
            "answer": answer,
            "usage": (
                response.usage.model_dump()
                if response.usage is not None
                else None
            ),
        }

    except Exception as exc:
        logger.exception("OpenAI request failed")
        status_code = getattr(exc, "status_code", None)
        raise HTTPException(
            status_code=502,
            detail={
                "message": "OpenAI request failed",
                "error_type": type(exc).__name__,
                "provider_status_code": status_code,
                "error": str(exc),
            },
        ) from exc


# ============================================================
# 8. SAFE CALCULATOR
# ============================================================

OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def safe_calculate(expression: str) -> int | float:
    if len(expression) > 200:
        raise ValueError("Expression too long")

    tree = ast.parse(expression, mode="eval")

    def evaluate(node: ast.AST) -> int | float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)

        if isinstance(node, ast.Constant):
            if type(node.value) not in (int, float):
                raise ValueError("Only numbers are allowed")
            return node.value

        if isinstance(node, ast.BinOp):
            op_type = type(node.op)
            if op_type not in OPERATORS:
                raise ValueError("Operator not allowed")

            left = evaluate(node.left)
            right = evaluate(node.right)

            if op_type is ast.Pow and abs(right) > 100:
                raise ValueError("Exponent too large")

            result = OPERATORS[op_type](left, right)

            if isinstance(result, (int, float)):
                if abs(result) > 1e100:
                    raise ValueError("Result too large")
            return result

        if isinstance(node, ast.UnaryOp):
            op_type = type(node.op)
            if op_type not in OPERATORS:
                raise ValueError("Unary operator not allowed")
            return OPERATORS[op_type](evaluate(node.operand))

        raise ValueError("Invalid mathematical expression")

    return evaluate(tree)


@app.post("/v1/calculate", dependencies=[Depends(verify_api_key)])
async def calculate(request: CalculatorRequest):
    try:
        result = safe_calculate(request.expression)
        return {
            "success": True,
            "expression": request.expression,
            "result": result,
        }
    except (
        ValueError,
        SyntaxError,
        ZeroDivisionError,
        OverflowError,
    ) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ============================================================
# 9. TEXT PROCESSING
# ============================================================

@app.post("/v1/text", dependencies=[Depends(verify_api_key)])
async def process_text(request: TextRequest):
    text_value = request.text
    action = request.action.lower().strip()

    actions = {
        "uppercase": lambda value: value.upper(),
        "lowercase": lambda value: value.lower(),
        "title": lambda value: value.title(),
        "reverse": lambda value: value[::-1],
        "clean": lambda value: " ".join(value.split()),
        "word_count": lambda value: len(value.split()),
        "character_count": lambda value: len(value),
        "remove_spaces": lambda value: "".join(value.split()),
    }

    if action not in actions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported action. Choose from {list(actions)}",
        )

    return {
        "success": True,
        "action": action,
        "result": actions[action](text_value),
    }


# ============================================================
# 10. n8n MCP CONNECTION
# ============================================================

def get_mcp_headers() -> dict[str, str]:
    headers: dict[str, str] = {}
    if N8N_MCP_AUTH_TOKEN:
        headers["Authorization"] = f"Bearer {N8N_MCP_AUTH_TOKEN}"
    return headers


@asynccontextmanager
async def get_mcp_session():
    if not N8N_MCP_URL:
        raise HTTPException(
            status_code=503,
            detail="N8N_MCP_URL is not configured in the .env file",
        )

    try:
        timeout = httpx2.Timeout(30.0, read=300.0)

        async with httpx2.AsyncClient(
            headers=get_mcp_headers(),
            timeout=timeout,
        ) as http_client:
            async with streamable_http_client(
                url=N8N_MCP_URL,
                http_client=http_client,
            ) as streams:
                read_stream, write_stream, *_ = streams
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    yield session

    except HTTPException:
        raise
    except BaseExceptionGroup as exc:
        details = flatten_exception(exc)
        logger.error("MCP TaskGroup failed: %s", details, exc_info=True)
        raise HTTPException(
            status_code=502,
            detail={
                "message": "MCP connection failed inside a TaskGroup",
                "underlying_errors": details,
                "check": (
                    "Confirm the n8n MCP Server Trigger production URL, "
                    "workflow activation, and authentication configuration."
                ),
            },
        ) from exc
    except Exception as exc:
        logger.exception("MCP connection failed")
        raise HTTPException(
            status_code=502,
            detail={
                "message": "MCP connection failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
            },
        ) from exc


# ============================================================
# 11. DISCOVER n8n MCP TOOLS
# ============================================================

@app.get("/v1/mcp/tools", dependencies=[Depends(verify_api_key)])
async def list_mcp_tools():
    try:
        async with get_mcp_session() as session:
            result = await session.list_tools()
            tools = [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.inputSchema,
                }
                for tool in result.tools
            ]
            return {
                "success": True,
                "total_tools": len(tools),
                "tools": tools,
            }

    except HTTPException:
        raise
    except BaseExceptionGroup as exc:
        details = flatten_exception(exc)
        logger.error("MCP discovery TaskGroup failed: %s", details, exc_info=True)
        raise HTTPException(
            status_code=502,
            detail={
                "message": "MCP tool discovery failed",
                "underlying_errors": details,
            },
        ) from exc
    except Exception as exc:
        logger.exception("MCP discovery failed")
        raise HTTPException(
            status_code=502,
            detail={
                "message": "MCP tool discovery failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
            },
        ) from exc


# ============================================================
# 12. EXECUTE n8n MCP TOOL
# ============================================================

@app.post("/v1/mcp/call", dependencies=[Depends(verify_api_key)])
async def call_mcp_tool(request: MCPCallRequest):
    tool_name = request.tool_name.strip()
    if not tool_name:
        raise HTTPException(status_code=400, detail="Tool name is required")

    try:
        async with get_mcp_session() as session:
            available = await session.list_tools()
            if not any(tool.name == tool_name for tool in available.tools):
                raise HTTPException(
                    status_code=404,
                    detail=f"MCP tool not found: {tool_name}",
                )

            result = await session.call_tool(
                tool_name,
                arguments=request.arguments,
            )

            content = []
            for item in (result.content or []):
                if hasattr(item, "text"):
                    content.append(item.text)
                else:
                    content.append(str(item))

            return {
                "success": not result.isError,
                "tool_name": tool_name,
                "structured_content": getattr(
                    result, "structuredContent", None
                ),
                "content": content,
                "is_error": result.isError,
            }

    except HTTPException:
        raise
    except BaseExceptionGroup as exc:
        details = flatten_exception(exc)
        logger.error("MCP tool call TaskGroup failed: %s", details, exc_info=True)
        raise HTTPException(
            status_code=502,
            detail={
                "message": "MCP tool execution failed",
                "underlying_errors": details,
            },
        ) from exc
    except Exception as exc:
        logger.exception("MCP tool execution failed")
        raise HTTPException(
            status_code=502,
            detail={
                "message": "MCP tool execution failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
            },
        ) from exc


# ============================================================
# 13. EMAIL AUTOMATION THROUGH n8n WEBHOOK
# ============================================================

@app.post("/v1/email/send", dependencies=[Depends(verify_api_key)])
async def send_email(request: EmailRequest):
    if not N8N_EMAIL_WEBHOOK:
        raise HTTPException(
            status_code=503,
            detail="Email webhook is not configured",
        )

    if not request.send_now:
        return {
            "success": False,
            "status": "approval_required",
            "message": "Set send_now=true to authorize sending",
            "email": {
                "to": str(request.to),
                "subject": request.subject,
                "body": request.body,
            },
        }

    payload = {
        "to": str(request.to),
        "subject": request.subject,
        "body": request.body,
    }

    headers: dict[str, str] = {}
    if N8N_WEBHOOK_SECRET:
        headers["X-Webhook-Secret"] = N8N_WEBHOOK_SECRET

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                N8N_EMAIL_WEBHOOK,
                json=payload,
                headers=headers,
            )
            response.raise_for_status()

            try:
                webhook_result: Any = response.json()
            except ValueError:
                webhook_result = response.text

            return {
                "success": True,
                "status": "submitted_to_n8n",
                "message": "Email request submitted to n8n",
                "n8n_response": webhook_result,
            }

    except httpx.HTTPStatusError as exc:
        logger.exception("Email webhook returned an HTTP error")
        raise HTTPException(
            status_code=502,
            detail={
                "message": "n8n email webhook returned an error",
                "webhook_status_code": exc.response.status_code,
                "webhook_response": exc.response.text[:1000],
            },
        ) from exc
    except httpx.HTTPError as exc:
        logger.exception("Email webhook connection failed")
        raise HTTPException(
            status_code=502,
            detail={
                "message": "Email request could not reach n8n",
                "error_type": type(exc).__name__,
                "error": str(exc),
            },
        ) from exc


# ============================================================
# 14. LIST AVAILABLE PERSONAL API TOOLS
# ============================================================

@app.get("/v1/tools", dependencies=[Depends(verify_api_key)])
async def available_tools():
    return {
        "success": True,
        "tools": [
            {"name": "ask_ai", "endpoint": "/v1/ask", "method": "POST"},
            {"name": "calculator", "endpoint": "/v1/calculate", "method": "POST"},
            {"name": "text_processor", "endpoint": "/v1/text", "method": "POST"},
            {"name": "list_mcp_tools", "endpoint": "/v1/mcp/tools", "method": "GET"},
            {"name": "execute_mcp_tool", "endpoint": "/v1/mcp/call", "method": "POST"},
            {"name": "send_email", "endpoint": "/v1/email/send", "method": "POST"},
        ],
    }


# ============================================================
# 15. START APPLICATION
# ============================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "API:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )
