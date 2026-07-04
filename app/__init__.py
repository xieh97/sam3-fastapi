import logging
import os
import sys
import time

LOG_DIR = os.getenv('LOG_DIR', None)


def setup_logging():
    """根据环境配置日志"""
    handlers = [logging.StreamHandler(sys.stdout)]

    if LOG_DIR:
        # os.makedirs(LOG_DIR, exist_ok=True)
        handlers.append(logging.FileHandler(f"{LOG_DIR}/app.log"))

    logging.basicConfig(
        level=os.getenv('LOG_LEVEL', 'INFO'),
        format='%(asctime)s %(levelname)s %(name)s: %(message)s',
        handlers=handlers,
        encoding='utf-8'
    )
    logging.Formatter.converter = time.gmtime


# 配置日志
setup_logging()
logger = logging.getLogger(__name__)
