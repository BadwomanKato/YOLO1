from ultralytics import YOLO
import matplotlib.pyplot as plt
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
# yolo = YOLO(r"./ultralytics-main/yolov8n.pt", task = "detect")

# result = yolo(source = r"./ultralytics-main/ultralytics/assets/bus.jpg")
# yolo detect predict model=./yolov8n.pt source=./ultralytics-main/ultralytics/assets/bus.jpg
# yolo detect predict model=./yolov8n.pt source=D:\desktop\yolocode\pics\test
# yolo detect predict model=../runs/deteect/train5/weights/best.pt source=D:\desktop\yolocode\pics

if __name__ == "__main__":
    # print(result[0])
    # print(result[0].boxes)
    # plt.imshow(result[0].plot()[:,:,::-1])


    model = YOLO('yolov8n.pt')

    model.train(data = 'yolo-bvn.yaml', workers = 0, epochs = 10, batch = 16)