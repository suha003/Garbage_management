from PIL import Image

image_path = "/Users/rahulvishal/Documents/GitHub/CV_Portfolio_I/GarbageDataset/images/biodegradable1_jpg.rf.4c70316c07a30a7aafbe72b6ba1bb21a.jpg"

with Image.open(image_path) as image:
    print(image.size)
