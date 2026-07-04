import logging
import os
import time
import traceback
from datetime import datetime
from typing import Any, Dict

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .model_loader import ModelLoader

logger = logging.getLogger(__name__)

app = FastAPI()

# 从环境变量读取配置
MODEL_NAME = os.getenv('MODEL_NAME', 'facebook/sam3')
MODEL_VERSION = os.getenv('MODEL_VERSION', '3.0')
MODEL_PATH = os.getenv('MODEL_PATH', '/models')
STARTUP_TIME = datetime.now().isoformat()

# os.makedirs(MODEL_PATH, exist_ok=True)

loader = ModelLoader(MODEL_PATH)


class PredictRequest(BaseModel):
    model: str = Field(..., description='Model Name')
    input: Dict[str, Any] = Field(..., description='Input Data')

    class Config:
        json_schema_extra = {
            'single-object-example': {
                'model': 'facebook/sam3',
                'input': {
                    'image': 'base64_encoded_image_string',
                    'prompts': {
                        'points': '[[[130, 100], [250, 300]]]',
                        'labels': '[[1, 1]]'
                    }
                }
            },
            'multi-object-example': {
                'model': 'facebook/sam3',
                'input': {
                    'image': 'base64_encoded_image_string',
                    'prompts': {
                        'points': '[[[130, 100]], [[250, 300]]]',
                        'labels': '[[1], [1]]'
                    }
                }
            }
        }


class PredictResponse(BaseModel):
    model: str
    version: str
    result: Any


# 全局异常处理器
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """处理请求验证错误"""
    logger.warning(f"Validation error for request {request.url}: {exc.errors()}")
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            'detail': 'Invalid request format',
            'errors': exc.errors(),
            'body': exc.body if hasattr(exc, 'body') else None
        }
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    logger.warning(f"HTTP exception for request {request.url}: {exc.detail}")
    return JSONResponse(
        status_code=exc.status_code,
        content={'detail': exc.detail}
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    error_id = f"ERR-{int(time.time())}"
    logger.error(f"Unhandled exception [ID: {error_id}] for request {request.url}: {str(exc)}")
    logger.error(f"Traceback [ID: {error_id}]: {traceback.format_exc()}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            'detail': 'Internal server error',
            'error_id': error_id
        }
    )


@app.middleware('http')
async def log_requests_middleware(request: Request, call_next):
    """记录所有请求的中间件"""
    request_id = f"REQ-{int(time.time() * 1000)}"

    # 记录请求开始
    logger.info(f"[{request_id}] Request started: {request.method} {request.url.path}")
    logger.debug(f"[{request_id}] Request headers: {dict(request.headers)}")

    start_time = time.time()

    try:
        response = await call_next(request)

        # 记录请求完成
        process_time = time.time() - start_time
        logger.info(f"[{request_id}] Request completed: {response.status_code} in {process_time:.4f}s")

        response.headers['X-Process-Time'] = str(process_time)
        response.headers['X-Request-ID'] = request_id

        return response

    except Exception as e:
        process_time = time.time() - start_time
        logger.error(f"[{request_id}] Request failed after {process_time:.4f}s: {str(e)}")
        raise


@app.post('/predict', response_model=PredictResponse)
def predict(request: PredictRequest, fastapi_request: Request = None):
    # 验证模型名称
    if request.model != MODEL_NAME:
        logger.warning(f"Invalid model requested. Expected: {MODEL_NAME}, Got: {request.model}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                'message': f"Model mismatch. Expected: {MODEL_NAME}, Got: {request.model}",
                'error_code': 'INVALID_MODEL'
            }
        )

    # 记录请求详情
    logger.info(f"Processing prediction request with model: {request.model}")
    logger.debug(f"Input data: {request.input}")

    try:
        # 执行预测
        logger.debug('Calling model prediction...')
        result = loader.predict(request.input)

        return PredictResponse(
            model=MODEL_NAME,
            version=MODEL_VERSION,
            result=result
        )

    except ValueError as e:
        logger.error(f"ValueError in predict(): {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                'message': str(e),
                'error_code': 'INVALID_INPUT'
            }
        )
    except KeyError as e:
        logger.error(f"KeyError in predict(): {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                'message': str(e),
                'error_code': 'MISSING_FIELD'
            }
        )
    except RuntimeError as e:
        logger.error(f"RuntimeError in predict(): {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                'message': str(e),
                'error_code': 'SERVICE_UNAVAILABLE'
            }
        )
    except Exception as e:
        logger.error(f"Unexpected error in predict(): {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                'message': 'Internal error occurred',
                'error_code': 'UNEXPECTED_ERROR'
            }
        )


@app.get('/health')
async def health_check():
    """Health check endpoint"""
    try:
        # 检查模型加载器是否正常工作
        if loader is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail='Model loader not initialized'
            )

        return {
            'status': 'ok',
            'model': MODEL_NAME,
            'version': MODEL_VERSION,
            'timestamp': time.time()
        }

    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail='Service unhealthy'
        )
