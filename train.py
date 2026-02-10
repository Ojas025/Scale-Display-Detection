from time import time
import logging
import torch
from ultralytics import YOLO
import argparse
from datetime import datetime
from pathlib import Path

from logger_config import configure_logging

configure_logging()

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent

def train_model(model, args):
    try:
        start_time = time()
        logger.debug("Training started")
        RUNS_DIR = PROJECT_ROOT / args.project
        
        results = model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            lr0=args.lr,
            project=RUNS_DIR,
            name=args.name,
            device =args.device,
            workers=args.workers,
            seed=args.seed,
            pretrained=True,
            verbose=True
        )

        logger.debug("Training completed")
        logger.debug(f"Time required: {time() - start_time} sec")
        logger.debug(f"Best model weights saved at: {args.project}/{args.name}/weights/best.pt")
        
        return results
    except Exception as e:
        logger.error(f"Unexpected error occurred during model training: {str(e)}")
        raise

def main():
    parser = argparse.ArgumentParser("YOLOv8 Fine-tuning for Scale Display Detection")
    
    parser.add_argument("--data", type=str, required=True, help="Path to data.yaml")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs for training")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Pretrained model name")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--batch", type=int, default=-1, help="Batch size")
    parser.add_argument("--project", type=str, default="runs/scale_display", help="Runs directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--workers", type=int, default=4, help="Number of workers")
    
    try:
        args = parser.parse_args()
    
        device = "cuda" if torch.cuda.is_available() else "cpu"
        args.device = device
        args.name = datetime.now().strftime("train_%Y%m%d_%H%M%S")
        
        model = YOLO(args.model)
        
        results = train_model(model, args)
    except Exception as e:
        logger.error(f"Error: {str(e)}")
        raise

if __name__ == "__main__":
    main()