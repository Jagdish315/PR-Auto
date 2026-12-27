
import ast
import logging
import operator
import os
from contextlib import asynccontextmanager, AsyncExitStack
from pathlib import Path
from typing import Any, Optional

import httpx
import httpx2
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.security import APIKeyHeader
from starlette.responses import JSONResponse
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.server.fastmcp import FastMCP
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

# Separate authentication token for external MCP clients
MCP_SERVER_TOKEN = os.getenv("MCP_SERVER_TOKEN", "").strip()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

logger = logging.getLogger("personal-ai-api")


def looks_like_placeholder(value: str) -> bool:
    if not value:
        return True

    lowered = value.lower().strip()

    return any(
        marker in lowered
        for marker in (
            "your_openai_key",
            "your_api_key",
            "replace_me",
            "changeme",
            "paste_your",
            "your-key-here",
        )
    )


if not PERSONAL_API_KEY or looks_like_placeholder(PERSONAL_API_KEY):
    raise RuntimeError(
        f"PERSONAL_API_KEY is missing in {ENV_FILE}"
    )

if not MCP_SERVER_TOKEN or looks_like_placeholder(MCP_SERVER_TOKEN):
    raise RuntimeError(
        "MCP_SERVER_TOKEN is missing. "
        "Add a secure random token to your .env file."
    )


openai_client: Optional[AsyncOpenAI] = None

if OPENAI_API_KEY and not looks_like_placeholder(OPENAI_API_KEY):
    openai_client = AsyncOpenAI(
        api_key=OPENAI_API_KEY
    )


# ============================================================
# 2. SHARED BUSINESS LOGIC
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

            return OPERATORS[op_type](
                evaluate(node.operand)
            )

        raise ValueError("Invalid mathematical expression")

    return evaluate(tree)


def process_text_value(text_value: str, action: str) -> Any:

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

    action = action.lower().strip()

    if action not in actions:
        raise ValueError(
            f"Unsupported action. Choose from {list(actions)}"
        )

    return actions[action](text_value)


async def send_email_via_webhook(
    to: str,
    subject: str,
    body: str,
) -> Any:

    if not N8N_EMAIL_WEBHOOK:
        raise RuntimeError(
            "N8N_EMAIL_WEBHOOK is not configured"
        )

    headers: dict[str, str] = {}

    if N8N_WEBHOOK_SECRET:
        headers["X-Webhook-Secret"] = N8N_WEBHOOK_SECRET

    async with httpx.AsyncClient(timeout=60.0) as client:

        response = await client.post(
            N8N_EMAIL_WEBHOOK,
            json={
                "to": to,
                "subject": subject,
                "body": body,
            },
            headers=headers,
        )

        response.raise_for_status()

        try:
            return response.json()
        except ValueError:
            return response.text


# ============================================================
# 3. MCP SERVER: TOOLS EXPOSED TO EXTERNAL CLIENTS
# ============================================================

personal_mcp = FastMCP("Personal AI API")


@personal_mcp.tool()
async def ask_ai(
    question: str,
    system_prompt: str = (
        "You are my personal AI assistant. "
        "Provide accurate, clear and practical answers."
    ),
) -> str:
    """Ask the configured OpenAI model a question."""

    if openai_client is None:
        raise RuntimeError(
            "OPENAI_API_KEY is not configured"
        )

    response = await openai_client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": question,
            },
        ],
        temperature=0.4,
    )

    return response.choices[0].message.content or ""


@personal_mcp.tool()
def calculate(expression: str) -> str:
    """Safely calculate a mathematical expression."""

    return str(safe_calculate(expression))


@personal_mcp.tool()
def process_text(
    text: str,
    action: str = "uppercase",
) -> str:
    """Process text using uppercase, lowercase, title, reverse, clean, word_count, character_count or remove_spaces."""

    return str(
        process_text_value(text, action)
    )


@personal_mcp.tool()
async def send_email(
    to: str,
    subject: str,
    body: str,
) -> str:
    """Send an email through the configured n8n webhook. This sends a real email."""

    result = await send_email_via_webhook(
        to,
        subject,
        body,
    )

    return str(result)


# ============================================================
# 4. FASTAPI APPLICATION LIFESPAN
# ============================================================

@asynccontextmanager
async def lifespan(_: FastAPI):

    logger.info("Starting Personal AI API")
    logger.info("Environment file: %s", ENV_FILE)

    logger.info(
        "OpenAI configured: %s",
        openai_client is not None,
    )

    logger.info(
        "n8n MCP client configured: %s",
        bool(N8N_MCP_URL),
    )

    logger.info(
        "Email webhook configured: %s",
        bool(N8N_EMAIL_WEBHOOK),
    )

    logger.info(
        "Personal MCP server token configured: %s",
        bool(MCP_SERVER_TOKEN),
    )

    async with AsyncExitStack() as stack:

        await stack.enter_async_context(
            personal_mcp.session_manager.run()
        )

        yield

    if openai_client is not None:
        await openai_client.close()

    logger.info("Personal AI API stopped")


app = FastAPI(
    title="My Personal AI API",
    description=(
        "Personal AI API with REST endpoints, "
        "an MCP server interface, OpenAI and an n8n MCP client."
    ),
    version="3.0.0",
    lifespan=lifespan,
)


# ============================================================
# 5. API AUTHENTICATION
# ============================================================

api_key_header = APIKeyHeader(
    name="x-api-key",
    auto_error=False,
)


async def verify_api_key(
    x_api_key: Optional[str] = Depends(api_key_header),
) -> bool:

    if not x_api_key:
        raise HTTPException(
            status_code=401,
            detail="API key is missing",
        )

    if x_api_key != PERSONAL_API_KEY:
        raise HTTPException(
            status_code=403,
            detail="Invalid API key",
        )

    return True


# Protect the MCP endpoint with a separate Bearer token.
@app.middleware("http")
async def protect_mcp_endpoint(
    request: Request,
    call_next,
):

    if (
        request.url.path == "/mcp"
        or request.url.path.startswith("/mcp/")
    ):

        supplied = request.headers.get(
            "authorization",
            "",
        )

        expected = f"Bearer {MCP_SERVER_TOKEN}"

        if supplied != expected:
            return JSONResponse(
                status_code=401,
                content={
                    "detail": "Missing or invalid MCP bearer token"
                },
            )

    return await call_next(request)


# ============================================================
# 6. MOUNT MCP SERVER
# ============================================================

app.mount(
    "/mcp",
    personal_mcp.streamable_http_app()
)


# ============================================================
# 7. REQUEST MODELS
# ============================================================

class AskRequest(BaseModel):

    question: str = Field(min_length=1)

    system_prompt: str = (
        "You are my personal AI assistant. "
        "Provide accurate, clear and practical answers."
    )


class CalculatorRequest(BaseModel):

    expression: str = Field(
        min_length=1,
        max_length=200,
    )


class TextRequest(BaseModel):

    text: str

    action: str = "uppercase"


class MCPCallRequest(BaseModel):

    tool_name: str = Field(min_length=1)

    arguments: dict[str, Any] = Field(
        default_factory=dict
    )


class EmailRequest(BaseModel):

    to: EmailStr

    subject: str = Field(min_length=1)

    body: str = Field(min_length=1)

    send_now: bool = False


# ============================================================
# 8. ERROR HELPERS
# ============================================================

def flatten_exception(
    exc: BaseException,
) -> list[str]:

    messages: list[str] = []

    if isinstance(exc, BaseExceptionGroup):

        for nested in exc.exceptions:
            messages.extend(
                flatten_exception(nested)
            )

    else:
        messages.append(
            f"{type(exc).__name__}: {exc}"
        )

    return messages


# ============================================================
# 9. HEALTH CHECK
# ============================================================

@app.get("/health")
async def health_check():

    return {
        "status": "running",
        "application": "Personal AI API",
        "version": "3.0.0",
        "environment_file": str(ENV_FILE),
        "environment_file_exists": ENV_FILE.is_file(),
        "openai_configured": openai_client is not None,
        "n8n_mcp_client_configured": bool(N8N_MCP_URL),
        "email_webhook_configured": bool(N8N_EMAIL_WEBHOOK),
        "personal_mcp_server_configured": bool(MCP_SERVER_TOKEN),
        "personal_mcp_endpoint": "/mcp/",
    }


# ============================================================
# 10. REST: OPENAI
# ============================================================

@app.post(
    "/v1/ask",
    dependencies=[Depends(verify_api_key)],
)
async def ask_ai_rest(request: AskRequest):

    if openai_client is None:
        raise HTTPException(
            status_code=503,
            detail="OpenAI API key is not configured",
        )

    try:

        response = await openai_client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": request.system_prompt,
                },
                {
                    "role": "user",
                    "content": request.question,
                },
            ],
            temperature=0.4,
        )

        return {
            "success": True,
            "provider": "OpenAI",
            "model": OPENAI_MODEL,
            "answer": response.choices[0].message.content,
            "usage": (
                response.usage.model_dump()
                if response.usage
                else None
            ),
        }

    except Exception as exc:

        logger.exception("OpenAI request failed")

        raise HTTPException(
            status_code=502,
            detail={
                "message": "OpenAI request failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
            },
        ) from exc


# ============================================================
# 11. REST: CALCULATOR
# ============================================================

@app.post(
    "/v1/calculate",
    dependencies=[Depends(verify_api_key)],
)
async def calculate_rest(request: CalculatorRequest):

    try:

        return {
            "success": True,
            "expression": request.expression,
            "result": safe_calculate(
                request.expression
            ),
        }

    except (
        ValueError,
        SyntaxError,
        ZeroDivisionError,
        OverflowError,
    ) as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


# ============================================================
# 12. REST: TEXT PROCESSING
# ============================================================

@app.post(
    "/v1/text",
    dependencies=[Depends(verify_api_key)],
)
async def process_text_rest(request: TextRequest):

    try:

        return {
            "success": True,
            "action": request.action,
            "result": process_text_value(
                request.text,
                request.action,
            ),
        }

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


# ============================================================
# 13. n8n MCP CLIENT CONNECTION
# ============================================================

def get_mcp_headers() -> dict[str, str]:

    headers: dict[str, str] = {}

    if N8N_MCP_AUTH_TOKEN:

        headers["Authorization"] = (
            f"Bearer {N8N_MCP_AUTH_TOKEN}"
        )

    return headers


@asynccontextmanager
async def get_mcp_session():

    if not N8N_MCP_URL:

        raise HTTPException(
            status_code=503,
            detail="N8N_MCP_URL is not configured",
        )

    try:

        async with httpx2.AsyncClient(
            headers=get_mcp_headers(),
            timeout=httpx2.Timeout(
                30.0,
                read=300.0,
            ),
        ) as http_client:

            async with streamable_http_client(
                url=N8N_MCP_URL,
                http_client=http_client,
            ) as streams:

                read_stream, write_stream, *_ = streams

                async with ClientSession(
                    read_stream,
                    write_stream,
                ) as session:

                    await session.initialize()

                    yield session

    except HTTPException:
        raise

    except BaseExceptionGroup as exc:

        details = flatten_exception(exc)

        logger.error(
            "n8n MCP TaskGroup failed: %s",
            details,
            exc_info=True,
        )

        raise HTTPException(
            status_code=502,
            detail={
                "message": "n8n MCP connection failed",
                "underlying_errors": details,
            },
        ) from exc

    except Exception as exc:

        logger.exception(
            "n8n MCP connection failed"
        )

        raise HTTPException(
            status_code=502,
            detail={
                "message": "n8n MCP connection failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
            },
        ) from exc


# ============================================================
# 14. REST: DISCOVER n8n MCP TOOLS
# ============================================================

@app.get(
    "/v1/mcp/tools",
    dependencies=[Depends(verify_api_key)],
)
async def list_n8n_mcp_tools():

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

    except Exception as exc:

        logger.exception(
            "n8n MCP tool discovery failed"
        )

        raise HTTPException(
            status_code=502,
            detail={
                "message": "Tool discovery failed",
                "error": str(exc),
            },
        ) from exc


# ============================================================
# 15. REST: CALL n8n MCP TOOLS
# ============================================================

@app.post(
    "/v1/mcp/call",
    dependencies=[Depends(verify_api_key)],
)
async def call_n8n_mcp_tool(
    request: MCPCallRequest,
):

    tool_name = request.tool_name.strip()

    try:

        async with get_mcp_session() as session:

            available = await session.list_tools()

            if not any(
                tool.name == tool_name
                for tool in available.tools
            ):

                raise HTTPException(
                    status_code=404,
                    detail=f"MCP tool not found: {tool_name}",
                )

            result = await session.call_tool(
                tool_name,
                arguments=request.arguments,
            )

            content = [
                item.text
                if hasattr(item, "text")
                else str(item)
                for item in (result.content or [])
            ]

            return {
                "success": not result.isError,
                "tool_name": tool_name,
                "structured_content": getattr(
                    result,
                    "structuredContent",
                    None,
                ),
                "content": content,
                "is_error": result.isError,
            }

    except HTTPException:
        raise

    except BaseExceptionGroup as exc:

        details = flatten_exception(exc)

        logger.error(
            "n8n MCP tool execution failed: %s",
            details,
            exc_info=True,
        )

        raise HTTPException(
            status_code=502,
            detail={
                "message": "MCP tool execution failed",
                "underlying_errors": details,
            },
        ) from exc

    except Exception as exc:

        logger.exception(
            "n8n MCP tool execution failed"
        )

        raise HTTPException(
            status_code=502,
            detail={
                "message": "MCP tool execution failed",
                "error": str(exc),
            },
        ) from exc


# ============================================================
# 16. REST: EMAIL VIA n8n WEBHOOK
# ============================================================

@app.post(
    "/v1/email/send",
    dependencies=[Depends(verify_api_key)],
)
async def send_email_rest(request: EmailRequest):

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

    try:

        result = await send_email_via_webhook(
            str(request.to),
            request.subject,
            request.body,
        )

        return {
            "success": True,
            "status": "submitted_to_n8n",
            "message": "Email request submitted to n8n",
            "n8n_response": result,
        }

    except httpx.HTTPStatusError as exc:

        logger.exception(
            "Email webhook returned HTTP error"
        )

        raise HTTPException(
            status_code=502,
            detail={
                "message": "n8n email webhook returned an error",
                "status_code": exc.response.status_code,
                "response": exc.response.text[:1000],
            },
        ) from exc

    except Exception as exc:

        logger.exception(
            "Email webhook request failed"
        )

        raise HTTPException(
            status_code=502,
            detail={
                "message": "Email request failed",
                "error": str(exc),
            },
        ) from exc


# ============================================================
# 17. LIST REST TOOLS
# ============================================================

@app.get(
    "/v1/tools",
    dependencies=[Depends(verify_api_key)],
)
async def available_tools():

    return {
        "success": True,
        "tools": [
            {
                "name": "ask_ai",
                "endpoint": "/v1/ask",
                "method": "POST",
            },
            {
                "name": "calculate",
                "endpoint": "/v1/calculate",
                "method": "POST",
            },
            {
                "name": "process_text",
                "endpoint": "/v1/text",
                "method": "POST",
            },
            {
                "name": "list_n8n_mcp_tools",
                "endpoint": "/v1/mcp/tools",
                "method": "GET",
            },
            {
                "name": "call_n8n_mcp_tool",
                "endpoint": "/v1/mcp/call",
                "method": "POST",
            },
            {
                "name": "send_email_webhook",
                "endpoint": "/v1/email/send",
                "method": "POST",
            },
        ],
    }


# ============================================================
# 18. START APPLICATION
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        reload=False,
    )
