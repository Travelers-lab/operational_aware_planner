

def approaching_perception(approaching_data, point_cloud_sets):
    for i in range(len(approaching_data)):
        if approaching_data[i][0] == -1 or approaching_data[i][0] == 0 or approaching_data[i][0] == 1 or approaching_data[i][0] == 2:
            pass
        else:
            point_cloud_sets.append(approaching_data[i])
    return point_cloud_sets