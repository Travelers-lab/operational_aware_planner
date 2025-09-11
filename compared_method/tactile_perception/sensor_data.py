import pybullet as p
import numpy as np

def approaching_sensing(sensor_transform_matrix):
    sensorPosition = []
    rayEndPosition = []
    rayRange = 0.05
    armRadius = 0.05
    sideOffset = 0.05
    approaching_datas = []

    for key in sensor_transform_matrix:
        if "m9" in key or "link11sensor_num6" in key:
            sensorPosition.append(sensor_transform_matrix[key].dot([0, 0, sideOffset, 1])[:3])
            rayEndPosition.append(sensor_transform_matrix[key].dot([0, 0, sideOffset + rayRange, 1])[:3])
        else:
            sensorPosition.append(sensor_transform_matrix[key].dot([armRadius, 0, 0, 1])[:3])
            rayEndPosition.append(sensor_transform_matrix[key].dot([armRadius + rayRange, 0, 0, 1])[:3])

    approaching_data = p.rayTestBatch(sensorPosition, rayEndPosition)
    for i in range(len(approaching_data)):
        if approaching_data[i][0] == -1 or approaching_data[i][0] == 0 or approaching_data[i][0] == 1 or approaching_data[i][0] == 2:
            pass
        else:
            approaching_datas.append(list(approaching_data[i][3][:2]))
    return approaching_datas