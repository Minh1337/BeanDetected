"""OpenCV image segmentation and 16-feature extraction for real bean images."""

from .bean_extractor import BeanImageFeatureExtractor, ExtractedBean, generate_synthetic_demo_image

__all__ = ["BeanImageFeatureExtractor", "ExtractedBean", "generate_synthetic_demo_image"]
