from ultralytics import YOLO
import argparse
import logging
from time import time

logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser()
    
    parser.add_argument("--model", type=str, required=True, help="Trained model path")
    parser.add_argument("--src", type=str, required=True, help="Image source")
    parser.add_argument("--threshold", default=0.25, type=float, help="Confidence threshold")
    
    args = parser.parse_args()

    try:
        model = YOLO(args.model)
        
        start_time = time()
        logger.debug(f"Inference started")
        
        result = model.predict(source=args.src, conf=args.threshold, save=True)

        logger.debug(f"Inference completed in {time() - start_time} sec")
    except Exception as e:
        logger.error(f"Error occurred during inference: {str(e)}")
        raise

if __name__ == "__main__":
    main()