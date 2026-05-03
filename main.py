from ultralytics import YOLO

# Load the nano model
model = YOLO("yolo26n.pt") 

# Start training
# Point 'data' to wherever you saved your dataset.yaml file
model.train(
    data=r"C:\Users\onlin\Desktop\yolotrainign\data.yaml", 
    imgsz=640,
    plots=True,
    epochs=15,
    device='cpu'
)