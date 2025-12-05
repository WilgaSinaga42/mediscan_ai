from roboflow import Roboflow
rf = Roboflow(api_key="g8ldLHcZ3UooWc8WUKT2")
project = rf.workspace("training-yolov5").project("medicine-package-ul2dj")
version = project.version(4)
dataset = version.download("yolov8")
                
                