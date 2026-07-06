import glob
import os
import re
import warnings
from collections import Counter
from .bases import ImageDataset
from ..datasets import DATASET_REGISTRY

__all__ = ['Signboard', ]


@DATASET_REGISTRY.register()
class Signboard(ImageDataset):
    dataset_dir = "signboard"

    def __init__(self, root=r"datasets", **kwargs):
        root = os.path.abspath(root)  # 确保使用你指定的路径
        self.dataset_dir = r"E:\data\202502_signboard\data_annotation\id_data\select_data\reid_data"
        self.data_dir = self.dataset_dir

        train_dir = os.path.join(self.dataset_dir, 'bounding_box_train')
        query_dir = os.path.join(self.dataset_dir, 'query')
        gallery_dir = os.path.join(self.dataset_dir, 'bounding_box_test')

        required_files = [train_dir, query_dir, gallery_dir]
        self.check_before_run(required_files)

        train = self.process_dir(train_dir, relabel=True)
        query = self.process_dir(query_dir, relabel=False)
        gallery = self.process_dir(gallery_dir, relabel=False)

        pids = [pid for _, pid, _ in train]
        cnt = Counter(pids)
        print("训练集ID数量:", len(set(pids)))
        print("训练集图片数量:", len(pids))
        print("每个id的图片数量分布:", cnt)


        super().__init__(train, query, gallery, **kwargs)

    def _parse_cam_from_parts(self, parts, folder_str, folder2cam):
        """
        解析 camid 的策略：
        1. 在 parts（从第二段开始）中查找 cam\d+ 或 c\d+（忽略大小写）
        2. 若找不到，则把 folder_str 当作 camera 名称，映射到一个编号（folder2cam）
        """
        cam_regexes = [re.compile(r'cam[_\-]?(\d+)', re.I),
                       re.compile(r'^c(\d+)$', re.I),
                       re.compile(r'camera[_\-]?(\d+)', re.I)]
        for token in parts[1:]:
            for cre in cam_regexes:
                m = cre.search(token)
                if m:
                    try:
                        return int(m.group(1)) - 1  # 转成0-based
                    except:
                        pass
        # fallback: use folder_str mapping to generate camid
        if folder_str not in folder2cam:
            folder2cam[folder_str] = len(folder2cam)
        return folder2cam[folder_str]

    def process_dir(self, dir_path, relabel=False):
        """
        处理目录，返回 list of (img_path, pid, camid)
        支持文件名例如：
          0001_camA_cam1_1590000000.jpg
          0002_folderX_cam2_1590001000.jpg
          0003_folderX_0001.jpg
        规则：第一段为 pid (int)，第二段为原始文件夹名，之后为原始文件名分段
        """
        img_paths = sorted(glob.glob(os.path.join(dir_path, "*.jpg")))
        if len(img_paths) == 0:
            return []

        pid_container = set()
        folder2cam = {}
        parsed = []

        for img_path in img_paths:
            # fname = os.path.basename(img_path)
            # name, _ = os.path.splitext(fname)
            # parts = name.split("_")
            # if len(parts) < 2:
            #     print(f"[WARN] filename has <2 parts, skipped: {fname}")
            #     continue
            # # first token -> pid
            # try:
            #     pid = int(parts[0])
            # except:
            #     print(f"[WARN] cannot parse pid from filename, skipped: {fname}")
            #     continue
            # # second token -> folder string (original folder)
            # folder_str = parts[1] if len(parts) >= 2 else "unknown"
            # # parse camid from tokens (try to find cam\d in any token) or use folder mapping
            # camid = self._parse_cam_from_parts(parts, folder_str, folder2cam)
            #
            # if pid == -1:
            #     # commonly used to mark junk in some datasets
            #     continue
            pid = int(os.path.basename(img_path).split('_')[0])
            camid = 1
            pid_container.add(pid)
            parsed.append((img_path, pid, camid))

        # relabel ids to 0..N-1 for training set
        if relabel:
            pid_list = sorted(pid_container)
            pid2label = {pid: idx for idx, pid in enumerate(pid_list)}
            parsed = [(p, pid2label[pid], camid) for (p, pid, camid) in parsed]

        return parsed