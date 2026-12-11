from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse


class AppError(Exception):
    """Base application exception."""

    def __init__(
        self,
        message: str,
        code: str = "app_error",
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code


class ConfigurationError(AppError):
    """Raised when required environment configuration or API keys are missing."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message=message,
            code="configuration_error",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )


class VectorStoreError(AppError):
    """Raised on Pinecone index or retrieval failures."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message=message,
            code="vectorstore_error",
            status_code=status.HTTP_502_BAD_GATEWAY,
        )


class IngestionError(AppError):
    """Raised when document loading or chunking fails."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message=message,
            code="ingestion_error",
            status_code=status.HTTP_400_BAD_REQUEST,
        )


class AgentExecutionError(AppError):
    """Raised when the LangGraph execution pipeline fails unexpectedly."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message=message,
            code="agent_execution_error",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )


def register_exception_handlers(app: FastAPI) -> None:
    """Register global exception handlers on the FastAPI app."""

    @app.exception_handler(AppError)
    async def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message, "code": exc.code},
        )
