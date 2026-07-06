import os
import numpy as np
import pandas as pd

def load_features(folder):
    """加载文件夹内所有 .npy 文件，返回 (names, features)"""
    names, feats = [], []
    for f in os.listdir(folder):
        if f.endswith(".npy"):
            names.append(f.split('_')[0])  # 取 split('_')[0] 作为名字
            feat = np.load(os.path.join(folder, f)).reshape(-1)
            feats.append(feat / (np.linalg.norm(feat) + 1e-12))  # 归一化
    return names, np.stack(feats)

def cosine_similarity_matrix(A, B):
    """计算 A (n×d) 和 B (m×d) 的余弦相似度矩阵"""
    return np.dot(A, B.T)

# 两个特征文件夹
# folder1 = r"E:\data\202502_signboard\data_annotation\id_data\select_data\reid_data\query_feature"
# folder2 = r"E:\data\202502_signboard\data_annotation\id_data\select_data\reid_data\demo_feature"
folder1 = r'E:\data\202502_signboard\data_annotation\id_data\select_data\reid_data\366_feature'
folder2 = folder1
# 加载特征
names1, feats1 = load_features(folder1)  # (n1, d)
names2, feats2 = load_features(folder2)  # (n2, d)

# 计算余弦相似度矩阵 (n1×n2)
sim_matrix = cosine_similarity_matrix(feats1, feats2)

# 保存完整矩阵
df_matrix = pd.DataFrame(sim_matrix, index=names1, columns=names2)
df_matrix.to_csv("cosine_similarity_matrix.csv", float_format="%.6f")

print(f"✅ 相似度矩阵已保存: cosine_similarity_matrix.csv, 形状: {df_matrix.shape}")

# ------------------ 生成 Top10 结果 ------------------
top_k = 10
rows = []
for i, name in enumerate(names1):
    sims = sim_matrix[i]  # 当前 query 与所有 gallery 的相似度
    top_idx = np.argsort(sims)[::-1][:top_k]  # 从大到小取前10
    top_gallery = [(names2[j], sims[j]) for j in top_idx]
    for rank, (g_name, score) in enumerate(top_gallery, start=1):
        rows.append([name, rank, g_name, score])

# 保存 Top10 CSV
df_topk = pd.DataFrame(rows, columns=["query", "rank", "gallery", "cosine_sim"])
df_topk.to_csv("cosine_similarity_top10.csv", index=False, float_format="%.6f")

print(f"✅ Top{top_k} 匹配结果已保存: cosine_similarity_top10.csv")
