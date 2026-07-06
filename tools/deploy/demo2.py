import os
import numpy as np

def data_load(input_path):
    return np.load(input_path).reshape(-1)

if __name__ == '__main__':
    input_dir1 = r'E:\data\202502_signboard\data_annotation\id_data\select_data\reid_data\366_feature'
    input_dir2 = r'E:\data\202502_signboard\data_annotation\id_data\select_data\reid_data\366_feature2'
    file_list = os.listdir(input_dir1)
    for f in file_list:
        input_path1 = os.path.join(input_dir1, f)
        input_path2 = os.path.join(input_dir2, f)
        if os.path.exists(input_path1) and os.path.exists(input_path2):
            data1 = data_load(input_path1)
            data2 = data_load(input_path2)
            print(np.sum(data1==data2))
