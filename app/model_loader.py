import ast
import base64
import binascii
import io
import logging
import time
import traceback
from typing import Dict, Any, Union, List

import numpy
import torch
from PIL import Image, UnidentifiedImageError

logger = logging.getLogger(__name__)


class ModelLoader:

    def __init__(self, model_path):
        self.model_path = model_path
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = None
        self.processor = None

        # 加载模型
        self.load_model()

    def load_model(self):
        try:
            logger.info('Loading model...')
            start_time = time.time()

            from transformers import Sam3TrackerProcessor, Sam3TrackerModel
            self.model = Sam3TrackerModel.from_pretrained('facebook/sam3', cache_dir=self.model_path).to(self.device)
            self.processor = Sam3TrackerProcessor.from_pretrained('facebook/sam3', cache_dir=self.model_path)

            load_time = time.time() - start_time
            logger.info(f"Model loaded successfully on {self.device} in {load_time:.2f}s")

        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise RuntimeError('Model loading failed')

    def validate_input(self, input_data: Dict[str, Any]):
        """验证和清理输入数据"""
        validated = {}

        # 验证图片数据
        if 'image' not in input_data:
            raise KeyError("Missing 'image' field in input data")

        validated['image'] = input_data['image']

        # 验证 prompts
        if 'prompts' not in input_data:
            raise KeyError("Missing 'prompts' field in input data")

        prompts = input_data['prompts']

        if (not isinstance(prompts, dict)
                or 'points' not in prompts
                or 'labels' not in prompts):
            raise ValueError("Invalid 'prompts' field in input data")

        # 验证并解析 points 和 labels
        try:
            points = ast.literal_eval(prompts['points'])
            points = numpy.array(points, dtype=numpy.int16)
            points_shape = points.shape

            if len(points_shape) != 3 or points_shape[-1] != 2:
                raise ValueError("Invalid 'prompts' field in input data")

            labels = ast.literal_eval(prompts['labels'])
            labels = numpy.array(labels, dtype=numpy.int8)
            labels_shape = labels.shape

            if len(labels_shape) != 2:
                raise ValueError("Invalid 'prompts' field in input data")

            if points_shape[0] != labels_shape[0] or points_shape[1] != labels_shape[1]:
                raise ValueError("Invalid 'prompts' field in input data")

            if not numpy.isin(labels, [1, 0, -1]).all():
                raise ValueError("Invalid 'prompts' field in input data")

            validated['points'] = points.tolist()
            validated['labels'] = labels.tolist()

        except ValueError:
            raise
        except Exception as e:
            logger.error(f"Invalid 'prompts' field in input data: {str(e)}")
            raise ValueError("Invalid 'prompts' field in input data")

        return validated

    def decode_image(self, image_data: Union[str, bytes]):
        """解码并预处理图片"""
        try:
            # 解码 base64
            image_bytes = base64.b64decode(image_data)
            image = Image.open(io.BytesIO(image_bytes)).convert('RGB')

            return image

        except UnidentifiedImageError:
            raise ValueError('Invalid or corrupted image data')
        except binascii.Error:
            raise ValueError('Invalid base64 image encoding')
        except Exception as e:
            logger.error(f"Image decoding failed: {str(e)}")
            raise ValueError('Failed to decode image')

    def prepare_inputs(self, image: Image.Image, points: List, labels: List):
        """准备模型输入"""
        try:
            if self.processor is None:
                raise RuntimeError('Model processor not initialized')

            inputs = self.processor(images=image, input_points=[points],
                                    input_labels=[labels], return_tensors='pt').to(self.device)

            return inputs

        except Exception as e:
            logger.error(f"Failed to prepare inputs: {str(e)}")
            raise RuntimeError('Model processor failed to process input data')

    def post_process_masks(self, outputs, inputs: Dict):
        """后处理预测掩码"""
        try:
            # 获取预测掩码
            masks = self.processor.post_process_masks(
                outputs.pred_masks.cpu(),
                inputs['original_sizes']
            )[0]  # object_dim, num_channels, height, width

            # 合并 channels
            masks = torch.any(masks, dim=1, keepdim=True)

            # 转换为 numpy 并确保是布尔类型
            masks_np = masks.cpu().numpy().astype(bool)

            return masks_np

        except Exception as e:
            logger.error(f"Mask post-processing failed: {str(e)}")
            raise RuntimeError('Model processor failed to process output masks')

    def predict(self, input_data: Dict[str, Any]):
        """执行预测"""
        start_time = time.time()
        prediction_id = f"PRED-{int(time.time() * 1000)}"

        logger.info(f"[{prediction_id}] Starting prediction")

        try:
            # 1. 验证输入
            logger.debug(f"[{prediction_id}] Validating input")
            validated_input = self.validate_input(input_data)

            # 2. 解码图片
            logger.debug(f"[{prediction_id}] Decoding image")
            image = self.decode_image(validated_input['image'])
            logger.debug(f"[{prediction_id}] Image size: {image.size}")

            # 3. 加载模型（如果需要）
            if self.model is None:
                logger.debug(f"[{prediction_id}] Loading model")
                self.load_model()

            # 4. 准备输入
            logger.debug(f"[{prediction_id}] Preparing inputs")
            inputs = self.prepare_inputs(
                image,
                validated_input['points'],
                validated_input['labels']
            )

            # 5. 模型推理
            logger.debug(f"[{prediction_id}] Running inference")
            inference_start = time.time()

            self.model.eval()
            with torch.inference_mode():
                outputs = self.model(**inputs, multimask_output=True)

            inference_time = time.time() - inference_start
            logger.info(f"[{prediction_id}] Inference completed in {inference_time:.3f}s")

            # 6. 后处理
            logger.debug(f"[{prediction_id}] Post-processing masks")
            masks = self.post_process_masks(outputs, inputs)

            # 7. 准备响应
            total_time = time.time() - start_time
            logger.info(f"[{prediction_id}] Prediction completed in {total_time:.3f}s")

            response = {
                'masks': masks.tolist(),
                'metadata': {
                    'prediction_id': prediction_id,
                    'image_size': list(image.size),
                    'mask_shape': list(masks.shape),
                    'inference_time': inference_time,
                    'total_time': total_time
                }
            }

            return response

        except ValueError as e:
            logger.error(f"[{prediction_id}] ValueError: {str(e)}")
            raise
        except KeyError as e:
            logger.error(f"[{prediction_id}] KeyError: {str(e)}")
            raise
        except RuntimeError as e:
            logger.error(f"[{prediction_id}] RuntimeError: {str(e)}")
            raise
        except Exception as e:
            logger.error(f"[{prediction_id}] Unexpected error: {str(e)}")
            logger.debug(f"[{prediction_id}] Traceback: {traceback.format_exc()}")
            raise
