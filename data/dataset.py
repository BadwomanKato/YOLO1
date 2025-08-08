import os
import numpy as np
import torch
import pandas as pd
import xmltodict

from PIL import Image
from torch.utils import data
from torchvision import transforms as tf

class VOCData(data.Dataset):
    def __init__(self, img_root, label_root, transform = None, train = True, test = False):

        self.test = test
        self.img_root = img_root
        self.label_root = label_root
        self.transform = transform

        self.images = [os.path.join(img_root, img) for img in os.listdir(img_root)]
        self.labels = [os.path.join(label_root, label) for label in os.listdir(label_root)]
        self.class_list = ["cat", "dog"]
        # print(self.images)

    
    def __getitem__(self, index):
        image_path = self.images[index]
        image = Image.open(image_path)

        # label_path = os.path.join(self.label_root, self.labels[index])
        label_name = (image_path.split("\\")[-1]).split(".")[0] + ".xml"
        label_path = os.path.join(self.label_root, label_name)
        with open(label_path, "r", encoding = "utf-8") as f:
            label_content = f.read()
        label_dict = xmltodict.parse(label_content)
        objects = []
        objects = label_dict["annotation"]["object"]
        
        if self.transform is not None:
            image = self.transform(image)

        label = []

        # if objects.len() <= 1:
        #     obj_name = objects["name"]
        #     obj_id = self.class_list.index(obj_name)
        #     obj_xmin = float(objects["bndbox"]["xmin"])
        #     obj_ymin = float(objects["bndbox"]["ymin"])
        #     obj_xmax = float(objects["bndbox"]["xmax"])
        #     obj_ymax = float(objects["bndbox"]["ymax"])
        #     label.extend([obj_name, obj_id, obj_xmin, obj_ymin, obj_xmax, obj_ymax])
        # else:
        for object in objects:
            obj_name = object["name"]
            obj_id = self.class_list.index(obj_name)
            obj_xmin = float(object["bndbox"]["xmin"])
            obj_ymin = float(object["bndbox"]["ymin"])
            obj_xmax = float(object["bndbox"]["xmax"])
            obj_ymax = float(object["bndbox"]["ymax"])
            label.extend([obj_name, obj_id, obj_xmin, obj_ymin, obj_xmax, obj_ymax])

        # obj_name = objects["name"]
        # obj_id = self.class_list.index(obj_name)
        # obj_xmin = float(objects["bndbox"]["xmin"])
        # obj_ymin = float(objects["bndbox"]["ymin"])
        # obj_xmax = float(objects["bndbox"]["xmax"])
        # obj_ymax = float(objects["bndbox"]["ymax"])
        # label.extend([obj_name, obj_id, obj_xmin, obj_ymin, obj_xmax, obj_ymax])

        return image, label

    def __len__(self):
        return len(self.images)
    

if __name__ == '__main__':
    train_dataset = VOCData(img_root = "D://desktop//yolocode//pics//test",
                            label_root = "D://desktop//yolocode//pics//test_label_VOC",
                            # transform = tf.ToTensor()
                            )
    print(len(train_dataset))
    image, label = train_dataset.__getitem__(31)
    print(image) # <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=1600x2133 at 0x1CC1D931010>
    print(label) # {'name': 'cat', 'pose': 'Unspecified', 'truncated': '1', 'difficult': '0', 'bndbox': {'xmin': '210', 'ymin': '181', 'xmax': '1457', 'ymax': '2133'}}

        